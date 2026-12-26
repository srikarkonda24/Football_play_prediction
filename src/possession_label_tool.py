import argparse
import hashlib
import json

from pathlib import Path

import cv2


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)

    parser.add_argument(
        "--cache",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    cache = json.loads(
        args.cache.read_text()
    )

    source_hash = hashlib.sha256(
        args.video.read_bytes()
    ).hexdigest()

    if cache["signature"]["video_sha256"] != source_hash:

        raise ValueError(
            "Cache and video do not match"
        )

    detections = cache["frames"]
    count = len(detections)

    if not count:
        raise ValueError("Empty tracking cache")

    cap = cv2.VideoCapture(
        str(args.video)
    )

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    width, height = 1280, 720

    n = 1
    start = None

    evidence = "inferred"

    labels = [None] * count

    undo = []

    dirty = False

    if args.out.exists():

        old = json.loads(
            args.out.read_text()
        )

        if (
            old["source_sha256"] != source_hash
            or old["cache_signature"] != cache["signature"]
            or len(old["labels"]) != count
        ):

            raise ValueError(
                "Existing labels belong to a different source or cache"
            )

        labels = old["labels"]

    def save():

        args.out.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = dict(

            source_sha256=source_hash,

            cache_signature=cache["signature"],

            source=str(args.video),

            fps=cap.get(cv2.CAP_PROP_FPS),

            labels=labels,

            note=(
                "Null=unlabeled. Human reference labels, "
                "never inference inputs."
            )
        )

        args.out.write_text(
            json.dumps(
                data,
                indent=2
            )
        )

    def commit(state, identity=None):

        nonlocal start, dirty

        lo, hi = sorted(
            (
                start if start is not None else n,
                n
            )
        )

        undo.append(
            (
                lo,
                hi,
                labels[lo - 1:hi]
            )
        )

        for k in range(lo, hi + 1):

            if state == "carrier":

                visible = any(
                    int(d["track_id"]) == identity
                    for d in detections[k - 1]
                )

            else:

                visible = None

            labels[k - 1] = dict(

                frame=k,

                state=state,

                track_id=identity,

                evidence=(
                    evidence
                    if state == "carrier"
                    else None
                ),

                track_visible=visible
            )

        start = None

        dirty = True

        save()

        print(
            f"Labeled frames {lo}-{hi}: "
            f"{state} "
            f"{identity if identity is not None else ''}"
        )

    def click(event, x, y, flags, param):

        if (
            event != cv2.EVENT_LBUTTONDOWN
            or y >= height
        ):

            return

        candidates = []

        for identity, a, b in display_boxes:

            if (
                a[0] <= x <= b[0]
                and a[1] <= y <= b[1]
            ):

                area = (
                    (b[0] - a[0])
                    * (b[1] - a[1])
                )

                candidates.append(
                    (area, identity)
                )

        if candidates:

            commit(
                "carrier",
                min(candidates)[1]
            )

    window = "Possession labeling"

    cv2.namedWindow(
        window,
        cv2.WINDOW_AUTOSIZE
    )

    display_boxes = []

    cv2.setMouseCallback(
        window,
        click
    )

    try:

        while True:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                n - 1
            )

            ok, frame = cap.read()

            if not ok:

                raise RuntimeError(
                    f"Cannot read frame {n}"
                )

            h, w = frame.shape[:2]

            img = cv2.resize(
                frame,
                (width, height)
            )

            selected = labels[n - 1]

            display_boxes = []

            for d in detections[n - 1]:

                identity = int(
                    d["track_id"]
                )

                x1, y1, x2, y2 = d["bbox"]

                a = (
                    round(x1 * width / w),
                    round(y1 * height / h)
                )

                b = (
                    round(x2 * width / w),
                    round(y2 * height / h)
                )

                display_boxes.append(
                    (identity, a, b)
                )

                color = (

                    (0, 210, 255)

                    if selected
                    and selected["track_id"] == identity

                    else (100, 220, 100)
                )

                cv2.rectangle(
                    img,
                    a,
                    b,
                    color,
                    2
                )

                cv2.putText(

                    img,

                    str(identity),

                    (
                        a[0],
                        max(18, a[1] - 4)
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    .55,

                    color,

                    2,

                    cv2.LINE_AA

                )

            canvas = cv2.copyMakeBorder(

                img,

                0,

                130,

                0,

                0,

                cv2.BORDER_CONSTANT,

                value=(30, 30, 30)
            )

            current = (
                selected["state"]
                if selected
                else "unlabeled"
            )

            if (
                selected
                and selected["track_id"] is not None
            ):

                current += (
                    f" ID {selected['track_id']} "
                    f"({selected['evidence']})"
                )

            lines = [

                f"Frame {n}/{count} | Label: {current} "
                f"| interval start: {start} "
                f"| evidence: {evidence}",

                "A/D: +/-1  J/L: +/-10  "
                "S: interval start  Click/T: carrier",

                "I: inferred/observed  U: unknown  "
                "B: ball free  P: inactive",

                "Z: undo  C: cancel interval  "
                "Q: save and quit"
            ]

            for i, line in enumerate(lines):

                cv2.putText(

                    canvas,

                    line,

                    (15, height + 25 + i * 29),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    .57,

                    (245, 245, 245),

                    1,

                    cv2.LINE_AA
                )

            dirty = False

            cv2.imshow(
                window,
                canvas
            )

            while True:

                key = cv2.waitKey(30)

                if key != -1 or dirty:
                    break

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE
                ) < 1:

                    key = ord("q")
                    break

            key &= 0xff

            if key == ord("q") or key == 27:

                break

            if key == ord("a"):

                n = max(1, n - 1)

            elif key == ord("d"):

                n = min(count, n + 1)

            elif key == ord("j"):

                n = max(1, n - 10)

            elif key == ord("l"):

                n = min(count, n + 10)

            elif key == ord("s"):

                start = n

            elif key == ord("c"):

                start = None

            elif key == ord("i"):

                evidence = (
                    "observed"
                    if evidence == "inferred"
                    else "inferred"
                )

            elif key == ord("t"):

                value = input(
                    "Type a visible track ID "
                    "(or Enter to cancel): "
                ).strip()

                if (
                    value.isdigit()
                    and any(
                        int(d["track_id"]) == int(value)
                        for d in detections[n - 1]
                    )
                ):

                    commit(
                        "carrier",
                        int(value)
                    )

                else:

                    print(
                        "No visible track with that ID; "
                        "no label changed."
                    )

            elif key == ord("u"):

                commit("unknown")

            elif key == ord("b"):

                commit("ball_free")

            elif key == ord("p"):

                commit("inactive")

            elif key == ord("z") and undo:

                lo, hi, previous = undo.pop()

                labels[lo - 1:hi] = previous

                save()

        save()

        print(
            f"Saved "
            f"{sum(v is not None for v in labels)}"
            f"/{count} labeled frames: "
            f"{args.out}"
        )

    finally:

        cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    main()