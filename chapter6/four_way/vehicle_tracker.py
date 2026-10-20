# =========================================
# FOUR-WAY VEHICLE TRACKER  (v2 - improved)
# =========================================
# Uses YOLO tracking (.track()) to maintain
# unique vehicle IDs per direction.
#
# KEY IMPROVEMENTS:
#   - Frame skipping: YOLO runs every N frames
#   - Resize before inference for speed
#   - CPU-optimised settings (half=False)
#   - Smoothed per-frame counts fed to analyzer
#   - Independent tracker state per direction
# =========================================

import cv2
import numpy as np


# -----------------------------------------
# VEHICLE CLASS IDs  (COCO)
# -----------------------------------------
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

VEHICLE_CLASSES      = [1, 2, 3, 5, 7]
CONFIDENCE_THRESHOLD = 0.15   # slightly higher to reduce noise on CPU

# -----------------------------------------
# PERFORMANCE SETTINGS  (configurable)
# -----------------------------------------
PROCESS_EVERY_N_FRAMES = 3     # run YOLO every 3rd frame
INFERENCE_SIZE         = 512   # resize shorter side to this before inference
                               # (keeps aspect ratio; use 640 for more accuracy)
IOU_THRESHOLD          = 0.45  # NMS IoU


class DirectionTracker:
    """
    Maintains cumulative + per-frame vehicle counts for ONE road direction.

    Frame skipping strategy
    -----------------------
    * YOLO tracking runs only every PROCESS_EVERY_N_FRAMES frames.
    * On skipped frames the LAST known bounding boxes are re-drawn
      so the video feed looks smooth and continuous.
    * The frame_counts dict is updated on every call so the dashboard
      always has a valid (possibly cached) count.
    """

    def __init__(self, direction: str,
                 process_every_n: int = PROCESS_EVERY_N_FRAMES,
                 inference_size:  int = INFERENCE_SIZE):
        self.direction       = direction.upper()
        self._process_every  = max(1, process_every_n)
        self._inference_size = inference_size
        self._frame_count    = 0          # total frames seen

        # Set of tracking IDs already counted (unique vehicles)
        self._seen_ids: set = set()

        # Cumulative counts (unique vehicles seen since stream start)
        self.car_count        = 0
        self.motorcycle_count = 0
        self.bicycle_count    = 0
        self.bus_count        = 0
        self.truck_count      = 0
        self.total            = 0

        # Per-frame counts (vehicles visible in the MOST RECENT processed frame)
        self.frame_car_count        = 0
        self.frame_motorcycle_count = 0
        self.frame_bicycle_count    = 0
        self.frame_bus_count        = 0
        self.frame_truck_count      = 0
        self.frame_total            = 0

        # Cache of last known boxes for smooth re-draw on skipped frames
        # Each entry: (x1,y1,x2,y2, class_name, track_id, confidence)
        self._last_boxes: list = []

    # ------------------------------------------------------------------

    def reset_frame_counts(self):
        """Reset per-frame counters (called at start of each YOLO frame)."""
        self.frame_car_count        = 0
        self.frame_motorcycle_count = 0
        self.frame_bicycle_count    = 0
        self.frame_bus_count        = 0
        self.frame_truck_count      = 0
        self.frame_total            = 0

    def _resize_for_inference(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize frame so the SHORTER side equals self._inference_size
        while keeping the original aspect ratio.
        """
        h, w = frame.shape[:2]
        if min(h, w) <= self._inference_size:
            return frame   # already small enough

        scale = self._inference_size / min(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def _run_yolo(self, model, frame: np.ndarray):
        """Run YOLO tracking on a (possibly resized) frame and return result[0]."""
        small = self._resize_for_inference(frame)
        try:
            results = model.track(
                small,
                conf=CONFIDENCE_THRESHOLD,
                classes=VEHICLE_CLASSES,
                iou=IOU_THRESHOLD,
                persist=True,
                verbose=False,
                half=False,    # CPU does not support FP16
            )
            return results[0]
        except Exception:
            # Fall back to plain detection if tracking fails
            results = model(
                small,
                conf=CONFIDENCE_THRESHOLD,
                classes=VEHICLE_CLASSES,
                verbose=False,
            )
            return results[0]

    def _scale_box(self, box_xyxy, orig_frame: np.ndarray,
                   inf_frame: np.ndarray) -> tuple:
        """
        Scale a bounding box from inference resolution back to
        original frame resolution.
        """
        oh, ow = orig_frame.shape[:2]
        ih, iw = inf_frame.shape[:2]
        sx = ow / iw
        sy = oh / ih
        x1, y1, x2, y2 = box_xyxy
        return int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)

    # ------------------------------------------------------------------

    def process_frame(self, model, frame: np.ndarray):
        """
        Run YOLO tracking (or use cached boxes) on one frame.

        Parameters
        ----------
        model : ultralytics.YOLO  (shared instance)
        frame : np.ndarray  BGR frame from cv2

        Returns
        -------
        annotated_frame  : np.ndarray
        frame_counts     : dict  (vehicles visible in this frame)
        cumulative_counts: dict  (unique vehicles since stream start)
        """
        self._frame_count += 1
        should_run_yolo = (self._frame_count % self._process_every) == 1

        if should_run_yolo:
            self.reset_frame_counts()
            small  = self._resize_for_inference(frame)
            result = self._run_yolo(model, frame)
            new_boxes = []

            if result.boxes is not None:
                for box in result.boxes:
                    class_id   = int(box.cls[0])
                    confidence = float(box.conf[0])

                    if class_id not in VEHICLE_CLASSES:
                        continue

                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0])

                    # -- Per-frame counts --
                    if class_id == 1:
                        self.frame_bicycle_count    += 1
                    elif class_id == 2:
                        self.frame_car_count        += 1
                    elif class_id == 3:
                        self.frame_motorcycle_count += 1
                    elif class_id == 5:
                        self.frame_bus_count        += 1
                    elif class_id == 7:
                        self.frame_truck_count      += 1

                    # -- Cumulative unique-vehicle counts --
                    if track_id is not None and track_id not in self._seen_ids:
                        self._seen_ids.add(track_id)
                        if class_id == 1:
                            self.bicycle_count    += 1
                        elif class_id == 2:
                            self.car_count        += 1
                        elif class_id == 3:
                            self.motorcycle_count += 1
                        elif class_id == 5:
                            self.bus_count        += 1
                        elif class_id == 7:
                            self.truck_count      += 1
                        self.total += 1

                    # -- Scale box back to original resolution --
                    x1r, y1r, x2r, y2r = map(int, box.xyxy[0])
                    h_orig, w_orig = frame.shape[:2]
                    h_small, w_small = small.shape[:2]
                    sx = w_orig / w_small
                    sy = h_orig / h_small
                    x1 = int(x1r * sx)
                    y1 = int(y1r * sy)
                    x2 = int(x2r * sx)
                    y2 = int(y2r * sy)

                    class_name = result.names[class_id]
                    new_boxes.append((x1, y1, x2, y2, class_name, track_id, confidence))

            self._last_boxes = new_boxes
            self.frame_total = (
                self.frame_bicycle_count
                + self.frame_car_count
                + self.frame_motorcycle_count
                + self.frame_bus_count
                + self.frame_truck_count
            )

        # -- Draw boxes (either fresh or cached) on the original frame --
        for (x1, y1, x2, y2, class_name, track_id, confidence) in self._last_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name}"
            if track_id is not None:
                label += f" ID:{track_id}"
            label += f" {confidence:.2f}"
            cv2.putText(
                frame, label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
            )

        # Overlay stats on frame
        self._draw_stats(frame)

        frame_counts = {
            "bicycle":    self.frame_bicycle_count,
            "car":        self.frame_car_count,
            "motorcycle": self.frame_motorcycle_count,
            "bus":        self.frame_bus_count,
            "truck":      self.frame_truck_count,
            "total":      self.frame_total,
        }

        cumulative_counts = {
            "bicycle":    self.bicycle_count,
            "car":        self.car_count,
            "motorcycle": self.motorcycle_count,
            "bus":        self.bus_count,
            "truck":      self.truck_count,
            "total":      self.total,
        }

        return frame, frame_counts, cumulative_counts

    # ------------------------------------------------------------------

    def _draw_stats(self, frame: np.ndarray):
        """Overlay direction name + per-frame counts on the frame."""
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        y      = 20
        line_h = 22

        cv2.putText(
            frame, f"{self.direction} ROAD",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2
        )
        y += line_h

        cv2.putText(
            frame,
            f"Cars:{self.frame_car_count}  Moto:{self.frame_motorcycle_count}  "
            f"Bus:{self.frame_bus_count}  Truck:{self.frame_truck_count}  "
            f"Bike:{self.frame_bicycle_count}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 200), 1
        )
        y += line_h

        cv2.putText(
            frame,
            f"Frame:{self.frame_total}  Unique:{self.total}",
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 200, 255), 1
        )

    def get_current_counts(self) -> dict:
        """Return the latest per-frame counts dict."""
        return {
            "bicycle":    self.frame_bicycle_count,
            "car":        self.frame_car_count,
            "motorcycle": self.frame_motorcycle_count,
            "bus":        self.frame_bus_count,
            "truck":      self.frame_truck_count,
            "total":      self.frame_total,
        }
