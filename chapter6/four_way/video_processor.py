# =========================================
# FOUR-WAY VIDEO PROCESSOR  (v4 - HTML5 native video)
# =========================================
#
# Architecture (per direction):
#
#   HTML5 <video> tag
#       - native browser playback (continuous, smooth)
#       - NEVER blocked by YOLO
#       - plays at native FPS
#
#   Thread 1 - READER
#       cap.read() at source FPS
#       stores latest raw frame in _latest_raw
#       (used ONLY for YOLO inference, not display)
#
#   Thread 2 - INFERENCE
#       grabs _latest_raw (always newest, drops old)
#       runs YOLO every N iterations
#       updates _latest_counts and _latest_annotated_mini
#
#   Streamlit display loop (~2-3 fps)
#       Reads latest counts + signals from background threads
#       Updates dashboard metrics (NOT the video player)
#       The video player is a native HTML5 <video> tag
#       and runs continuously at full browser FPS.
#
# WHY THIS WORKS:
#   The fundamental problem with st.image() in a while loop
#   is that Streamlit renders individual snapshots through
#   its websocket/DOM update pipeline, causing visible
#   frame-by-frame flickering. By using st.video() (which
#   renders a proper HTML5 <video> element) or embedding
#   base64 video, the browser handles playback natively
#   at full FPS without any Python involvement.
#
#   YOLO analysis runs in background threads completely
#   independent of video display. Dashboard stats update
#   at ~2-5 fps which is fast enough for traffic analysis.
# =========================================

import cv2
import threading
import time
import os
import tempfile
import numpy as np

# ------------------------------------------
# PERFORMANCE CONSTANTS  (configurable)
# ------------------------------------------
VEHICLE_CLASSES        = [1, 2, 3, 5, 7]   # bicycle, car, motorcycle, bus, truck
CONFIDENCE_THRESHOLD   = 0.15
IOU_THRESHOLD          = 0.45
PROCESS_EVERY_N_FRAMES = 2    # run YOLO every Nth inference-loop iteration
INFERENCE_SIZE         = 320  # shorter-side resize before YOLO (smaller = faster)


# ------------------------------------------
# PER-DIRECTION IoU TRACKER
# ------------------------------------------
# We use our own IoU tracker (NOT YOLO persist=True)
# because multiple threads sharing one model with
# persist=True would mix up tracking IDs.

class _SimpleIoUTracker:
    """
    Lightweight frame-to-frame IoU tracker.
    Completely independent per direction – no shared YOLO state.
    """

    def __init__(self, max_age: int = 8, iou_threshold: float = 0.25):
        self._tracks: dict = {}
        self._next_id      = 1
        self._max_age      = max_age
        self._iou_th       = iou_threshold

    def update(self, detections: list) -> list:
        """
        Parameters
        ----------
        detections : list of (x1, y1, x2, y2, class_id, confidence)

        Returns
        -------
        list of (x1, y1, x2, y2, class_id, confidence, track_id)
        """
        # Age out stale tracks
        for tid in list(self._tracks.keys()):
            self._tracks[tid]["age"] += 1
            if self._tracks[tid]["age"] > self._max_age:
                del self._tracks[tid]

        if not detections:
            return []

        t_ids   = list(self._tracks.keys())
        t_boxes = [self._tracks[t]["box"] for t in t_ids]
        used    = set()
        results = []

        for (x1, y1, x2, y2, cid, conf) in detections:
            best_iou = self._iou_th
            best_i   = None

            for i, tb in enumerate(t_boxes):
                if i in used:
                    continue
                iou = _iou((x1, y1, x2, y2), tb)
                if iou > best_iou:
                    best_iou = iou
                    best_i   = i

            if best_i is not None:
                tid = t_ids[best_i]
                self._tracks[tid] = {"box": (x1, y1, x2, y2), "cid": cid, "age": 0}
                used.add(best_i)
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {"box": (x1, y1, x2, y2), "cid": cid, "age": 0}

            results.append((x1, y1, x2, y2, cid, conf, tid))

        return results

    def active_count(self) -> int:
        """Return number of currently active (non-aged-out) tracks."""
        return len(self._tracks)


def _iou(b1: tuple, b2: tuple) -> float:
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1    = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2    = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


# ------------------------------------------
# VIDEO WORKER
# ------------------------------------------

class VideoWorker:
    """
    Two-thread video worker for ONE direction.

    DISPLAY ARCHITECTURE (v4):
    --------------------------
    Video playback is handled by the browser's native HTML5 <video>
    player (via st.video()). This means video is ALWAYS smooth and
    NEVER blocked by YOLO. Python only handles analysis.

    Thread 1 (reader)   : cap.read() at source FPS, updates _latest_raw
                          (used ONLY for YOLO analysis, not display)
    Thread 2 (inference): grabs _latest_raw, runs YOLO every N iters,
                          updates _latest_counts (frame-level counts)

    The Streamlit display loop reads counts + produces a small
    annotated thumbnail for the overlay display (optional).
    The main video plays in the browser via HTML5.

    tmpfile_path is exposed so dashboard can pass it to st.video().
    """

    def __init__(
        self,
        direction:       str,
        uploaded_file,
        model,                          # shared YOLO model
        model_lock:      threading.Lock,
        process_every_n: int = PROCESS_EVERY_N_FRAMES,
        inference_size:  int = INFERENCE_SIZE,
    ):
        self.direction       = direction.upper()
        self.finished        = False
        self._model          = model
        self._model_lock     = model_lock
        self._process_every  = max(1, process_every_n)
        self._inference_size = inference_size

        # Per-direction IoU tracker (independent state per direction)
        self._tracker   = _SimpleIoUTracker()
        self._seen_ids: set = set()

        # Cumulative unique counts (vehicles seen since session start)
        self.car_count        = 0
        self.motorcycle_count = 0
        self.bicycle_count    = 0
        self.bus_count        = 0
        self.truck_count      = 0
        self.unique_total     = 0

        # Per-frame counts (active vehicles in most recent YOLO frame)
        self._frame_counts = {
            "bicycle": 0, "car": 0, "motorcycle": 0,
            "bus": 0, "truck": 0, "total": 0,
        }

        # Cached tracked boxes for thumbnail rendering
        # Each: (x1, y1, x2, y2, class_name, track_id, confidence)
        self._last_tracked: list = []

        # Latest annotated thumbnail (small, for optional overlay display)
        self._latest_thumbnail: np.ndarray = None
        self._thumb_lock = threading.Lock()

        # ---- Shared state between threads ----
        # Reader -> Inference
        self._latest_raw   = None
        self._raw_lock     = threading.Lock()
        self._raw_frame_no = 0   # monotonically increasing

        # Inference -> Display
        self._latest_counts    = dict(self._frame_counts)
        self._counts_lock      = threading.Lock()

        # FPS monitoring
        self._read_cnt     = 0
        self._infer_cnt    = 0
        self._fps_t0       = time.time()
        self.source_fps    = 25.0
        self.display_fps   = 0.0   # reader thread rate (proxy for video rate)
        self.detection_fps = 0.0   # YOLO inference rate

        # Current frame number (for debug panel)
        self.current_frame = 0

        # Thread control
        self._stop           = threading.Event()
        self._reader_thread  = None
        self._infer_thread   = None

        # Write uploaded file to a local project directory for cv2 + st.video().
        # We avoid the system %TEMP% folder on Windows because Streamlit's media
        # file manager can fail to open files whose paths contain 8.3 short names
        # (e.g. ASHWAN~1) produced by NamedTemporaryFile on some Windows installs.
        self._tmpfile = None
        suffix = os.path.splitext(uploaded_file.name)[-1]
        if not suffix:
            suffix = ".mp4"

        # Use a stable local directory next to this file's package root.
        _local_tmp_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "tmp_videos"
        )
        os.makedirs(_local_tmp_dir, exist_ok=True)

        import uuid as _uuid
        _local_path = os.path.join(
            _local_tmp_dir,
            f"{direction.lower()}_{_uuid.uuid4().hex}{suffix}",
        )
        with open(_local_path, "wb") as _f:
            _f.write(uploaded_file.read())

        self._tmpfile = _local_path
        # EXPOSE so dashboard can pass to st.video()
        self.tmpfile_path = self._tmpfile

        self._cap = cv2.VideoCapture(self._tmpfile)
        if not self._cap.isOpened():
            self.finished = True
            return

        raw_fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = raw_fps if (raw_fps and raw_fps > 0) else 25.0
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ---------------------------------------------------------------
    def start(self):
        """Launch background reader + inference threads."""
        if self.finished:
            return
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True,
            name=f"reader-{self.direction}",
        )
        self._infer_thread = threading.Thread(
            target=self._infer_loop, daemon=True,
            name=f"infer-{self.direction}",
        )
        self._reader_thread.start()
        self._infer_thread.start()

    def stop(self):
        """Signal both threads to stop."""
        self._stop.set()

    def release(self):
        """Stop threads and free resources. Does NOT delete tmpfile (needed for st.video)."""
        self.stop()
        for t in (self._reader_thread, self._infer_thread):
            if t and t.is_alive():
                t.join(timeout=3.0)
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass

    def release_tmpfile(self):
        """Delete the temporary video file. Call AFTER st.video() is done."""
        if self._tmpfile and os.path.exists(self._tmpfile):
            try:
                os.remove(self._tmpfile)
            except OSError:
                pass

    def get_latest_counts(self):
        """
        Non-blocking read of the latest vehicle counts.

        Returns
        -------
        counts          : dict
        display_fps     : float
        detection_fps   : float
        current_frame   : int
        """
        with self._counts_lock:
            return (
                dict(self._latest_counts),
                self.display_fps,
                self.detection_fps,
                self.current_frame,
            )

    def get_latest_thumbnail(self):
        """
        Non-blocking read of the latest annotated thumbnail frame.
        Used for optional inline detection preview (small image).

        Returns None if not ready yet.
        """
        with self._thumb_lock:
            if self._latest_thumbnail is None:
                return None
            return self._latest_thumbnail.copy()

    # Legacy compatibility (used by old dashboard references)
    def get_latest_frame(self):
        """
        Legacy interface. Returns (frame, counts, display_fps, detection_fps).
        frame is the annotated thumbnail (may be None).
        """
        counts, dfps, ifps, _ = self.get_latest_counts()
        thumb = self.get_latest_thumbnail()
        return thumb, counts, dfps, ifps

    # ---------------------------------------------------------------
    def _reader_loop(self):
        """
        Thread 1: reads frames at source FPS.
        Always stores the NEWEST frame; old frames are discarded.
        This is ONLY for YOLO analysis, not for display.
        """
        interval = 1.0 / self.source_fps

        while not self._stop.is_set():
            t0 = time.time()

            ret, frame = self._cap.read()
            if not ret:
                self.finished = True
                break

            self._raw_frame_no += 1
            self.current_frame = self._raw_frame_no

            # Store newest raw frame (inference thread always picks this up)
            with self._raw_lock:
                self._latest_raw = frame

            self._read_cnt += 1

            # Update FPS counters every second
            elapsed = time.time() - self._fps_t0
            if elapsed >= 1.0:
                self.display_fps   = self._read_cnt  / elapsed
                self.detection_fps = self._infer_cnt / elapsed
                self._read_cnt  = 0
                self._infer_cnt = 0
                self._fps_t0    = time.time()

            # Sleep to pace at source FPS
            sleep_t = max(0.0, interval - (time.time() - t0))
            if sleep_t > 0:
                time.sleep(sleep_t)

        self.finished = True

    def _infer_loop(self):
        """
        Thread 2: grabs the latest raw frame and runs YOLO every N iters.
        Always uses the NEWEST available frame – never queues old frames.
        """
        iter_idx   = 0
        _first_raw = True  # flag to show placeholder before first YOLO result

        while not self._stop.is_set() and not self.finished:

            # Grab latest raw frame (non-blocking)
            with self._raw_lock:
                raw = self._latest_raw

            if raw is None:
                time.sleep(0.01)
                continue

            # On the very first frame, immediately publish a "waiting" thumbnail
            # so the detection panel renders instantly instead of staying blank.
            if _first_raw:
                _first_raw = False
                self._publish_waiting_thumbnail(raw)

            iter_idx += 1
            run_yolo = (iter_idx % self._process_every) == 1

            if run_yolo:
                self._run_inference(raw)
                self._infer_cnt += 1

        self.finished = True

    # ---------------------------------------------------------------
    def _resize_for_inference(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        min_dim = min(h, w)
        if min_dim <= self._inference_size:
            return frame
        scale = self._inference_size / min_dim
        return cv2.resize(
            frame, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_LINEAR,
        )

    def _run_inference(self, raw: np.ndarray):
        """Run YOLO predict, update IoU tracker, update counts, produce thumbnail."""
        small  = self._resize_for_inference(raw)
        h0, w0 = raw.shape[:2]
        hs, ws  = small.shape[:2]
        sx = w0 / max(ws, 1)
        sy = h0 / max(hs, 1)

        try:
            with self._model_lock:
                results = self._model.predict(
                    small,
                    conf    = CONFIDENCE_THRESHOLD,
                    classes = VEHICLE_CLASSES,
                    iou     = IOU_THRESHOLD,
                    verbose = False,
                )
            result = results[0]
        except Exception:
            return

        # Parse detections
        raw_dets = []
        cnames   = {}
        if result.boxes is not None:
            for box in result.boxes:
                cid  = int(box.cls[0])
                conf = float(box.conf[0])
                if cid not in VEHICLE_CLASSES:
                    continue
                x1r, y1r, x2r, y2r = map(int, box.xyxy[0])
                # Scale back to original resolution
                x1 = int(x1r * sx); y1 = int(y1r * sy)
                x2 = int(x2r * sx); y2 = int(y2r * sy)
                raw_dets.append((x1, y1, x2, y2, cid, conf))
                cnames[cid] = result.names.get(cid, str(cid))

        # Update IoU tracker
        tracked = self._tracker.update(raw_dets)

        # Reset per-frame counts (active vehicles in this frame)
        fc = {"bicycle": 0, "car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
        new_boxes = []

        for (x1, y1, x2, y2, cid, conf, tid) in tracked:
            if   cid == 1: fc["bicycle"]    += 1
            elif cid == 2: fc["car"]         += 1
            elif cid == 3: fc["motorcycle"]  += 1
            elif cid == 5: fc["bus"]         += 1
            elif cid == 7: fc["truck"]       += 1

            # Count each unique tracked vehicle exactly once (cumulative)
            if tid not in self._seen_ids:
                self._seen_ids.add(tid)
                if   cid == 1: self.bicycle_count    += 1
                elif cid == 2: self.car_count         += 1
                elif cid == 3: self.motorcycle_count  += 1
                elif cid == 5: self.bus_count         += 1
                elif cid == 7: self.truck_count       += 1
                self.unique_total += 1

            cn = cnames.get(cid, str(cid))
            new_boxes.append((x1, y1, x2, y2, cn, tid, conf))

        fc["total"] = fc["bicycle"] + fc["car"] + fc["motorcycle"] + fc["bus"] + fc["truck"]
        self._last_tracked = new_boxes

        # Publish counts (thread-safe)
        with self._counts_lock:
            self._latest_counts = fc

        # Build annotated thumbnail (small, for optional preview panel)
        thumb = self._build_thumbnail(raw, new_boxes, fc)
        with self._thumb_lock:
            self._latest_thumbnail = thumb

    def _publish_waiting_thumbnail(self, raw: np.ndarray):
        """
        Immediately publish a raw-frame thumbnail (no boxes) on the very first
        frame so the detection panel appears instantly before YOLO has run.
        """
        thumb = self._scale_to_thumb(raw)
        h, w  = thumb.shape[:2]
        # Dark overlay bar
        overlay = thumb.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, thumb, 0.35, 0, thumb)
        cv2.putText(thumb, f"{self.direction} — Waiting for first detection...",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 200, 0), 1)
        with self._thumb_lock:
            self._latest_thumbnail = thumb

    @staticmethod
    def _scale_to_thumb(raw: np.ndarray, th_w: int = 400) -> np.ndarray:
        """Resize raw frame to thumbnail width, preserving aspect ratio."""
        h, w  = raw.shape[:2]
        scale = th_w / max(w, 1)
        th_h  = int(h * scale)
        return cv2.resize(raw, (th_w, th_h), interpolation=cv2.INTER_LINEAR)

    def _build_thumbnail(self, raw: np.ndarray, boxes: list, fc: dict) -> np.ndarray:
        """
        Build a small annotated preview frame with bounding boxes + stats overlay.
        This is displayed as a small thumbnail alongside the HTML5 video, or can be
        shown in a separate 'Detection View' panel.
        Target size: ~400px wide for fast rendering.
        """
        thumb = self._scale_to_thumb(raw)
        th_w  = thumb.shape[1]
        scale = th_w / max(raw.shape[1], 1)

        # Scale bounding boxes to thumbnail coordinates
        for (x1, y1, x2, y2, cn, tid, conf) in boxes:
            tx1 = int(x1 * scale); ty1 = int(y1 * scale)
            tx2 = int(x2 * scale); ty2 = int(y2 * scale)
            cv2.rectangle(thumb, (tx1, ty1), (tx2, ty2), (0, 255, 80), 2)
            label = f"{cn} #{tid}"
            cv2.putText(
                thumb, label,
                (tx1, max(ty1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 80), 1,
            )

        # Stats overlay bar
        overlay = thumb.copy()
        cv2.rectangle(overlay, (0, 0), (th_w, 72), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, thumb, 0.4, 0, thumb)

        y, lh = 16, 20
        cv2.putText(thumb, f"{self.direction} — DETECTION VIEW",
                    (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)
        y += lh
        cv2.putText(
            thumb,
            f"Car:{fc.get('car',0)} Moto:{fc.get('motorcycle',0)} "
            f"Bus:{fc.get('bus',0)} Truck:{fc.get('truck',0)} Bike:{fc.get('bicycle',0)}",
            (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 255, 180), 1,
        )
        y += lh
        cv2.putText(
            thumb,
            f"Active:{fc.get('total',0)}  Unique:{self.unique_total}  "
            f"Det FPS:{self.detection_fps:.1f}",
            (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 200, 255), 1,
        )
        return thumb


# ------------------------------------------
# LEGACY VideoStream  (kept for backward compat)
# ------------------------------------------

class VideoStream:
    """Kept so old imports do not break. Not used by four-way mode."""

    def __init__(self, direction: str, uploaded_file):
        self.direction = direction.upper()
        self.finished  = False
        self._cap      = None
        self._tmpfile  = None

        suffix = os.path.splitext(uploaded_file.name)[-1]
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tf.write(uploaded_file.read())
        tf.flush()
        tf.close()
        self._tmpfile = tf.name
        self._cap     = cv2.VideoCapture(self._tmpfile)
        if not self._cap.isOpened():
            self.finished = True

    def read_frame(self):
        if self.finished or self._cap is None:
            return False, None
        success, frame = self._cap.read()
        if not success:
            self.finished = True
            return False, None
        return True, frame

    def fps(self) -> float:
        if self._cap:
            return self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        return 25.0

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        if self._tmpfile and os.path.exists(self._tmpfile):
            try:
                os.remove(self._tmpfile)
            except OSError:
                pass
