"""Interactive OpenCV utility for picking normalized polygon zone coordinates.

Usage:
    python zone_picker.py --video data/test_cctv.mp4 --config zone_config.json

Controls:
    Left Click : Add polygon vertex
    u          : Undo last vertex
    r          : Reset all vertices
    s          : Save normalized ZONE_FRACTIONS to zone_config.json
    q / Esc    : Quit without saving
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from config import DEFAULT_VIDEO_PATH, ZONE_CONFIG_PATH, load_zone_config, save_zone_config


class ZonePicker:
    """Mouse-callback OpenCV tool for editing normalized ZONE_FRACTIONS polygons."""

    def __init__(self, frame: np.ndarray, config_path: Path, zone_name: str | None = None) -> None:
        self.base_frame = frame
        self.config_path = config_path
        self.zone_name = zone_name
        self.points: list[tuple[int, int]] = []
        self.window_name = "CCTV Zone Picker  |  Click 4+ points  |  s=Save  u=Undo  r=Reset  q=Quit"

        h, w = frame.shape[:2]
        max_w = 1280
        self.scale = min(1.0, max_w / w) if w > max_w else 1.0
        self.display_frame = (
            cv2.resize(frame, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA)
            if self.scale < 1.0
            else frame.copy()
        )
        self.dh, self.dw = self.display_frame.shape[:2]
        self.status_message = "Left-click at least 4 points to outline the restricted zone."

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clamped_x = max(0, min(self.dw - 1, x))
            clamped_y = max(0, min(self.dh - 1, y))
            self.points.append((clamped_x, clamped_y))
            self.status_message = f"Added point #{len(self.points)} at ({clamped_x / self.dw:.3f}, {clamped_y / self.dh:.3f})"

    def _render(self) -> np.ndarray:
        canvas = self.display_frame.copy()

        if len(self.points) >= 3:
            pts = np.array(self.points, dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], (129, 185, 16))
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)
            cv2.polylines(canvas, [pts], isClosed=True, color=(129, 185, 16), thickness=2, lineType=cv2.LINE_AA)
        elif len(self.points) == 2:
            cv2.line(canvas, self.points[0], self.points[1], (129, 185, 16), 2, cv2.LINE_AA)

        for idx, (px, py) in enumerate(self.points, start=1):
            cv2.circle(canvas, (px, py), 6, (25, 15, 11), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 4, (129, 185, 16), -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(idx),
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (248, 250, 252),
                2,
                cv2.LINE_AA,
            )

        # Bottom instruction bar
        bar_h = 54
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, self.dh - bar_h), (self.dw, self.dh), (25, 15, 11), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.putText(
            canvas,
            "[Click] Add point   [u] Undo   [r] Reset   [s] Save JSON   [q/Esc] Quit",
            (12, self.dh - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            self.status_message,
            (12, self.dh - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (129, 185, 16) if len(self.points) >= 4 else (11, 158, 245),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _save(self) -> bool:
        if len(self.points) < 3:
            self.status_message = "Need at least 3 points (4+ recommended) before saving."
            return False

        normalized = [
            [round(px / max(1, self.dw - 1), 4), round(py / max(1, self.dh - 1), 4)]
            for px, py in self.points
        ]
        cfg = load_zone_config(self.config_path)
        cfg["ZONE_FRACTIONS"] = normalized
        if self.zone_name:
            cfg["zone_name"] = self.zone_name.strip()

        saved_path = save_zone_config(cfg, self.config_path)
        print(f"Saved {len(normalized)} normalized points to {saved_path}:")
        print(f"  ZONE_FRACTIONS = {normalized}")
        self.status_message = f"Saved {len(normalized)} points to {saved_path.name}!"
        return True

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        try:
            while True:
                cv2.imshow(self.window_name, self._render())
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    self.points.clear()
                    self.status_message = "Cleared all points. Click to define a new polygon."
                elif key == ord("u"):
                    if self.points:
                        removed = self.points.pop()
                        self.status_message = f"Removed point ({removed[0] / self.dw:.3f}, {removed[1] / self.dh:.3f})."
                elif key == ord("s"):
                    if self._save():
                        cv2.imshow(self.window_name, self._render())
                        cv2.waitKey(600)
                        break
        finally:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive polygon picker for zone_config.json")
    parser.add_argument(
        "--video",
        type=str,
        default=str(DEFAULT_VIDEO_PATH),
        help="Path to video file or camera index (default: data/test_cctv.mp4).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ZONE_CONFIG_PATH,
        help="Output zone_config.json path.",
    )
    parser.add_argument(
        "--zone-name",
        type=str,
        default=None,
        help="Optional zone label to save alongside ZONE_FRACTIONS.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Error: Could not open video source: {args.video}")

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise SystemExit(f"Error: Could not read the first frame from: {args.video}")

    picker = ZonePicker(frame=frame, config_path=args.config, zone_name=args.zone_name)
    picker.run()


if __name__ == "__main__":
    main()
