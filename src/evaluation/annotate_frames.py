# Purpose: Generate human-verified player segmentation annotations
#
# Features:
# - MobileSAM interactive segmentation
# - Automatic pixel exclusion
# - Individual player editing and deletion
# - Automatic saving and session recovery
# - Cursor-centered zoom
# - Individual player colors
# - Automatic bounding box generation
# - JSON and segmentation mask export

import cv2
import json
import numpy as np

from pathlib import Path
from ultralytics.models.sam import Predictor as SAMPredictor


class AnnotationTool:

    def __init__(self, predictor, image, draft_path):

        self.predictor = predictor
        self.image = image
        self.draft_path = draft_path

        self.height, self.width = image.shape[:2]

        self.points = []
        self.labels = []

        self.raw_mask = None
        self.current_mask = None
        self.confirmed_masks = []

        self.editing_index = None

        self.occupied_mask = np.zeros(
            (self.height, self.width),
            dtype=np.uint8
        )

        self.display_width = 1280

        self.display_height = round(
            self.height * self.display_width / self.width
        )

        self.zoom = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.colors = [
            (255, 100, 0),
            (255, 0, 200),
            (0, 165, 255),
            (255, 255, 0),
            (180, 0, 255),
            (0, 100, 255),
            (255, 150, 150),
            (150, 100, 255),
            (255, 0, 100),
            (100, 200, 255),
            (200, 150, 0),
            (255, 80, 80),
            (100, 100, 255),
            (255, 200, 100),
            (200, 0, 150),
            (0, 200, 255),
            (100, 50, 200),
            (255, 150, 0),
            (200, 100, 200),
            (100, 180, 255),
            (255, 50, 150),
            (150, 200, 255)
        ]

        self.confirmed_overlay = image.copy()

        # Cache image embeddings
        self.predictor.set_image(image)

        # Restore previously confirmed players
        self.load_progress()

    # --------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------

    def predict_mask(self):

        if not self.points:
            self.current_mask = None
            self.raw_mask = None
            return

        results = self.predictor(
            points=[self.points],
            labels=[self.labels]
        )

        if results[0].masks is None or len(results[0].masks) == 0:
            self.current_mask = None
            self.raw_mask = None
            return

        mask = results[0].masks.data[0].cpu().numpy()

        self.raw_mask = cv2.resize(
            (mask > 0.5).astype(np.uint8),
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST
        )

        self.exclude_occupied_pixels()

    def exclude_occupied_pixels(self):

        if self.raw_mask is None:
            self.current_mask = None
            return

        self.current_mask = self.raw_mask.copy()

        self.current_mask[self.occupied_mask > 0] = 0

    def reset_selection(self):

        self.points.clear()
        self.labels.clear()

        self.current_mask = None
        self.raw_mask = None

    # --------------------------------------------------
    # PLAYER MANAGEMENT
    # --------------------------------------------------

    def rebuild_overlay(self):

        self.occupied_mask.fill(0)
        self.confirmed_overlay = self.image.copy()

        for index, mask in enumerate(self.confirmed_masks):

            if index == self.editing_index:
                continue

            color = self.colors[index % len(self.colors)]

            self.occupied_mask[mask > 0] = 1

            self.confirmed_overlay[mask > 0] = color

    def confirm_player(self):

        if self.current_mask is None:
            print("No player selected.")
            return

        if not np.any(self.current_mask):
            print("Empty mask. Try selecting again.")
            return

        mask = self.current_mask.copy()

        if self.editing_index is not None:

            index = self.editing_index

            self.confirmed_masks[index] = mask

            print(f"Updated player {index + 1}")

            self.editing_index = None

        else:

            self.confirmed_masks.append(mask)

            index = len(self.confirmed_masks) - 1

            print(f"Confirmed player {index + 1}")

        # Incrementally update occupied pixels
        self.occupied_mask[mask > 0] = 1

        color = self.colors[index % len(self.colors)]

        self.confirmed_overlay[mask > 0] = color

        self.reset_selection()

        self.autosave()

    def select_player(self, x, y):

        if self.editing_index is not None:
            print("Finish or cancel the current edit first.")
            return

        for index, mask in enumerate(self.confirmed_masks):

            if mask[y, x] > 0:

                self.reset_selection()

                self.editing_index = index

                self.rebuild_overlay()

                print(f"Editing player {index + 1}")

                return

        print("No confirmed player selected.")

    def cancel_edit(self):

        if self.editing_index is not None:

            self.editing_index = None

            self.rebuild_overlay()

            print("Original player restored.")

        self.reset_selection()

    def delete_player(self):

        if self.editing_index is None:
            print("Shift-click a player before deleting.")
            return

        deleted_index = self.editing_index

        self.confirmed_masks.pop(deleted_index)

        self.editing_index = None

        self.reset_selection()

        self.rebuild_overlay()

        self.autosave()

        print(f"Deleted player {deleted_index + 1}")

    def undo(self):

        if self.points:

            self.points.pop()
            self.labels.pop()

            self.predict_mask()

    # --------------------------------------------------
    # AUTOSAVE AND SESSION RECOVERY
    # --------------------------------------------------

    def autosave(self):

        if self.confirmed_masks:

            masks = np.stack(self.confirmed_masks)

        else:

            masks = np.empty(
                (0, self.height, self.width),
                dtype=np.uint8
            )

        temporary_path = self.draft_path.with_suffix(".tmp")

        with open(temporary_path, "wb") as file:

            np.savez_compressed(
                file,
                masks=masks
            )

        temporary_path.replace(self.draft_path)

        print(
            f"Autosaved {len(self.confirmed_masks)} players"
        )

    def load_progress(self):

        if not self.draft_path.exists():
            return

        with np.load(
            self.draft_path,
            allow_pickle=False
        ) as data:

            masks = data["masks"]

        if masks.shape[1:] != (self.height, self.width):

            raise ValueError(
                "Saved mask dimensions do not match image."
            )

        self.confirmed_masks = [
            mask.copy() for mask in masks
        ]

        self.rebuild_overlay()

        print(
            f"Restored {len(self.confirmed_masks)} players"
        )

    # --------------------------------------------------
    # ZOOM AND COORDINATE TRANSFORMATION
    # --------------------------------------------------

    def get_view(self):

        view_width = int(self.width / self.zoom)
        view_height = int(self.height / self.zoom)

        x = int(self.offset_x)
        y = int(self.offset_y)

        return x, y, view_width, view_height

    def mouse_callback(self, event, x, y, flags, param):

        ox, oy, vw, vh = self.get_view()

        original_x = int(
            ox + x * vw / self.display_width
        )

        original_y = int(
            oy + y * vh / self.display_height
        )

        original_x = min(
            max(original_x, 0),
            self.width - 1
        )

        original_y = min(
            max(original_y, 0),
            self.height - 1
        )

        # Select previously confirmed player
        if (
            event == cv2.EVENT_LBUTTONDOWN
            and flags & cv2.EVENT_FLAG_SHIFTKEY
        ):

            self.select_player(original_x, original_y)

            return

        # Positive segmentation prompt
        if event == cv2.EVENT_LBUTTONDOWN:

            if self.occupied_mask[original_y, original_x] > 0:

                print(
                    "Pixel already belongs to a confirmed player."
                )

                return

            self.points.append(
                [original_x, original_y]
            )

            self.labels.append(1)

            self.predict_mask()

        # Negative segmentation prompt
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:

            self.points.append(
                [original_x, original_y]
            )

            self.labels.append(0)

            self.predict_mask()

        # Mouse wheel zoom
        elif event == cv2.EVENT_MOUSEWHEEL:

            if flags > 0:

                self.zoom = min(
                    self.zoom * 1.25,
                    6.0
                )

            else:

                self.zoom = max(
                    self.zoom / 1.25,
                    1.0
                )

            new_width = int(self.width / self.zoom)
            new_height = int(self.height / self.zoom)

            self.offset_x = np.clip(
                original_x - x * new_width / self.display_width,
                0,
                self.width - new_width
            )

            self.offset_y = np.clip(
                original_y - y * new_height / self.display_height,
                0,
                self.height - new_height
            )

    # --------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------

    def render(self, index, total):

        preview = cv2.addWeighted(
            self.image,
            0.60,
            self.confirmed_overlay,
            0.40,
            0
        )

        if self.current_mask is not None:

            overlay = preview.copy()

            overlay[self.current_mask > 0] = (0, 255, 0)

            preview = cv2.addWeighted(
                preview,
                0.60,
                overlay,
                0.40,
                0
            )

            contours, _ = cv2.findContours(
                self.current_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                preview,
                contours,
                -1,
                (0, 255, 255),
                1
            )

        x, y, w, h = self.get_view()

        cropped = preview[y:y+h, x:x+w]

        display = cv2.resize(
            cropped,
            (self.display_width, self.display_height)
        )

        text = (
            f"Frame: {index}/{total} | "
            f"Players: {len(self.confirmed_masks)} | "
            f"Zoom: {self.zoom:.1f}x"
        )

        cv2.putText(
            display,
            text,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2
        )

        if self.editing_index is not None:

            cv2.putText(
                display,
                f"EDITING PLAYER {self.editing_index + 1}",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2
            )

        return display

    # --------------------------------------------------
    # FINAL ANNOTATION EXPORT
    # --------------------------------------------------

    def save(self, image_path, output_dir):

        mask_dir = output_dir / "masks" / image_path.stem

        mask_dir.mkdir(parents=True, exist_ok=True)

        players = []
        boxes = []

        for player_id, mask in enumerate(
            self.confirmed_masks,
            start=1
        ):

            x, y, w, h = cv2.boundingRect(mask)

            bbox = [x, y, x + w, y + h]

            mask_path = mask_dir / f"player_{player_id:02d}.png"

            if not cv2.imwrite(
                str(mask_path),
                mask * 255
            ):

                raise RuntimeError(
                    f"Failed to save {mask_path}"
                )

            players.append({
                "id": player_id,
                "bbox": bbox,
                "mask": mask_path.relative_to(output_dir).as_posix(),
                "pixel_area": int(np.count_nonzero(mask))
            })

            boxes.append(bbox)

        annotation = {
            "image": image_path.name,
            "width": self.width,
            "height": self.height,
            "player_count": len(players),
            "boxes": boxes,
            "players": players
        }

        output_path = output_dir / f"{image_path.stem}.json"

        temporary_path = output_path.with_suffix(".tmp")

        with open(temporary_path, "w") as file:

            json.dump(
                annotation,
                file,
                indent=4
            )

        temporary_path.replace(output_path)

        print(f"Saved {output_path}")


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    image_dir = Path(
        "data/processed/evaluation_frames"
    )

    output_dir = Path(
        "data/processed/segmentation_ground_truth"
    )

    draft_dir = output_dir / "drafts"

    output_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(image_dir.glob("*.png"))

    if not images:

        raise FileNotFoundError(
            "No evaluation frames found."
        )

    print("Loading MobileSAM...")

    predictor = SAMPredictor(
        overrides={
            "model": "mobile_sam.pt",
            "task": "segment",
            "mode": "predict",
            "imgsz": 1024,
            "device": "cpu",
            "verbose": False
        }
    )

    window = "Football AI - Annotation Tool"

    cv2.namedWindow(window)

    print("\n--- Controls ---")
    print("Left Click: Include region")
    print("Right Click: Exclude region")
    print("Shift + Left Click: Edit confirmed player")
    print("Enter: Confirm and autosave")
    print("Esc: Cancel edit")
    print("U: Undo last click")
    print("R: Reset current selection")
    print("D: Delete selected player")
    print("Mouse Wheel: Zoom")
    print("S: Complete frame")
    print("Q: Save progress and quit")

    try:

        for index, image_path in enumerate(images, start=1):

            output_path = output_dir / f"{image_path.stem}.json"

            draft_path = draft_dir / f"{image_path.stem}.npz"

            # Skip completed frames
            if output_path.exists():
                continue

            image = cv2.imread(str(image_path))

            if image is None:

                raise ValueError(
                    f"Cannot read {image_path}"
                )

            print(f"\nLoading {image_path.name}")

            tool = AnnotationTool(
                predictor,
                image,
                draft_path
            )

            cv2.setMouseCallback(
                window,
                tool.mouse_callback
            )

            while True:

                display = tool.render(index, len(images))

                cv2.imshow(window, display)

                key = cv2.waitKey(20) & 0xFF

                if key in (10, 13):

                    tool.confirm_player()

                elif key == 27:

                    tool.cancel_edit()

                elif key == ord("u"):

                    tool.undo()

                elif key == ord("r"):

                    tool.reset_selection()

                elif key == ord("d"):

                    tool.delete_player()

                elif key == ord("s"):

                    if tool.editing_index is not None:

                        print(
                            "Finish or cancel current edit."
                        )

                        continue

                    if tool.points:

                        print(
                            "Confirm or reset current selection."
                        )

                        continue

                    if not tool.confirmed_masks:

                        print("No players confirmed.")

                        continue

                    tool.save(image_path, output_dir)

                    draft_path.unlink(missing_ok=True)

                    print("Frame completed successfully.")

                    break

                elif key == ord("q"):

                    tool.autosave()

                    print("Progress saved. Exiting.")

                    return

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE
                ) < 1:

                    return

            predictor.reset_image()

        print("\nAll frames annotated successfully.")

    finally:

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()