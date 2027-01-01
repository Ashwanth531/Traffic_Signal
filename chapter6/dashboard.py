import streamlit as st
import cv2
from ultralytics import YOLO
import os
import sys
import time

# =========================================
# IMPORT FOUR-WAY MODULES
# =========================================

_chapter6_path = os.path.dirname(os.path.abspath(__file__))
if _chapter6_path not in sys.path:
    sys.path.insert(0, _chapter6_path)

from four_way.video_processor    import VideoWorker, PROCESS_EVERY_N_FRAMES, INFERENCE_SIZE
from four_way.traffic_analyzer   import analyze_intersection, reset_smoothers
from four_way.signal_controller  import FourWaySignalController
from four_way.signal_visualization import (
    render_intersection_visualization,
    render_phase_panel,
    render_direction_stats,
    render_intersection_summary,
    render_signal_decision,
    render_performance_debug,
)

# =========================================
# IMPORT SIGNAL TIMING FROM CHAPTER 5
# =========================================

chapter5_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "chapter5"
)

sys.path.append(
    os.path.abspath(chapter5_path)
)

from signal_timing import calculate_signal_timing


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Intelligent Traffic Management",
    page_icon="🚦",
    layout="wide"
)


# =========================================
# LOAD YOLO MODEL
# =========================================

@st.cache_resource
def load_model():

    current_folder = os.path.dirname(
        os.path.abspath(__file__)
    )

    model_path = os.path.join(
        current_folder,
        "..",
        "chapter3",
        "yolo11n.pt"
    )

    model_path = os.path.abspath(model_path)
    if not os.path.exists(model_path):
        model_path = "yolo11n.pt"
    m = YOLO(model_path)

    # Pre-warm: run a dummy inference so the first real frame is instant
    import numpy as _np
    _dummy = _np.zeros((320, 320, 3), dtype=_np.uint8)
    m.predict(_dummy, verbose=False)

    return m


model = load_model()


# =========================================
# TITLE
# =========================================

st.title(
    "🚦 Intelligent Traffic Management System"
)

st.subheader(
    "Computer Vision Based Adaptive Traffic Signal Control"
)


# =========================================
# SIDEBAR
# =========================================

st.sidebar.header("Traffic Input")

input_source = st.sidebar.selectbox(
    "Select Input Source",
    [
        "Laptop Camera",
        "Traffic Video",
        "Four-Way Traffic Video",
    ]
)


# =========================================
# CONFIDENCE THRESHOLD
# =========================================

confidence_threshold = 0.10


# =========================================
# VEHICLE CLASSES
# =========================================

# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

vehicle_classes = [1, 2, 3, 5, 7]


# =========================================
# VIDEO DISPLAY
# =========================================

video_placeholder = st.empty()


# =========================================
# METRIC PLACEHOLDERS
# =========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    car_metric = st.empty()

with col2:
    motorcycle_metric = st.empty()

with col3:
    bus_metric = st.empty()

with col4:
    truck_metric = st.empty()


# =========================================
# TOTAL AND DENSITY
# =========================================

col5, col6 = st.columns(2)

with col5:
    total_metric = st.empty()

with col6:
    density_metric = st.empty()


# =========================================
# SIGNAL TIMING
# =========================================

st.write("### 🚦 Adaptive Signal Control")

signal_placeholder = st.empty()


# =========================================================
# LAPTOP CAMERA
# =========================================================

if input_source == "Laptop Camera":

    st.info("📷 Laptop Camera selected")

    start_camera = st.button(
        "▶ Start Camera"
    )

    if start_camera:

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            st.error(
                "Unable to open laptop camera."
            )

        else:

            st.success(
                "Camera started successfully."
            )

            while True:

                success, frame = cap.read()

                if not success:

                    st.error(
                        "Unable to read camera frame."
                    )

                    break


                # =====================================
                # YOLO DETECTION
                # =====================================

                results = model(
                    frame,
                    conf=confidence_threshold,
                    classes=vehicle_classes,
                    verbose=False
                )

                result = results[0]


                # =====================================
                # RESET COUNTERS
                # =====================================

                bicycle_count = 0
                car_count = 0
                motorcycle_count = 0
                bus_count = 0
                truck_count = 0


                # =====================================
                # PROCESS DETECTIONS
                # =====================================

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0]
                        )

                        confidence = float(
                            box.conf[0]
                        )

                        if class_id not in vehicle_classes:
                            continue


                        # COUNT VEHICLE TYPE

                        if class_id == 1:
                            bicycle_count += 1

                        elif class_id == 2:
                            car_count += 1

                        elif class_id == 3:
                            motorcycle_count += 1

                        elif class_id == 5:
                            bus_count += 1

                        elif class_id == 7:
                            truck_count += 1


                        # BOUNDING BOX

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0]
                        )

                        class_name = result.names[
                            class_id
                        ]


                        # DRAW BOX

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )


                        # DISPLAY LABEL

                        label = (
                            f"{class_name} "
                            f"{confidence:.2f}"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (
                                x1,
                                max(y1 - 10, 20)
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2
                        )


                # =====================================
                # TOTAL VEHICLES
                # =====================================

                total_vehicles = (
                    bicycle_count
                    + car_count
                    + motorcycle_count
                    + bus_count
                    + truck_count
                )


                # =====================================
                # SIGNAL TIMING
                # =====================================

                traffic_density, green_time = (
                    calculate_signal_timing(
                        total_vehicles
                    )
                )


                # =====================================
                # UPDATE DASHBOARD
                # =====================================

                car_metric.metric(
                    "🚗 Cars",
                    car_count
                )

                motorcycle_metric.metric(
                    "🏍 Motorcycles",
                    motorcycle_count
                )

                bus_metric.metric(
                    "🚌 Buses",
                    bus_count
                )

                truck_metric.metric(
                    "🚚 Trucks",
                    truck_count
                )

                total_metric.metric(
                    "🚘 Total Vehicles",
                    total_vehicles
                )

                density_metric.metric(
                    "📊 Traffic Density",
                    traffic_density
                )


                # =====================================
                # SIGNAL TIME
                # =====================================

                _color = (
                    "🟢" if traffic_density == "LOW"
                    else "🟡" if traffic_density == "MEDIUM"
                    else "🔴"
                )
                signal_placeholder.markdown(
                    f"""
                    #### 🚦 Adaptive Signal Recommendation
                    | Metric | Value |
                    |--------|-------|
                    | Vehicles Detected | **{total_vehicles}** |
                    | Traffic Density   | {_color} **{traffic_density}** |
                    | Recommended Green Time | 🟩 **{green_time} seconds** |
                    """
                )


                # =====================================
                # DISPLAY CAMERA
                # =====================================

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                video_placeholder.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )


                time.sleep(0.01)


            cap.release()


# =========================================================
# TRAFFIC VIDEO
# =========================================================

elif input_source == "Traffic Video":

    st.info("🎥 Traffic Video selected")

    # =====================================
    # VIDEO PATH
    # =====================================

    current_folder = os.path.dirname(
        os.path.abspath(__file__)
    )

    video_path = os.path.join(
        current_folder,
        "..",
        "chapter2",
        "traffic.mp4"
    )

    video_path = os.path.abspath(
        video_path
    )


    # =====================================
    # CHECK VIDEO
    # =====================================

    if not os.path.exists(video_path):

        st.error(
            f"Video not found:\n{video_path}"
        )

    else:

        st.success(
            "Traffic video found successfully."
        )

        start_video = st.button(
            "▶ Start Traffic Video"
        )


        # =================================
        # START VIDEO
        # =================================

        if start_video:

            cap = cv2.VideoCapture(
                video_path
            )

            if not cap.isOpened():

                st.error(
                    "Unable to open traffic video."
                )

            else:

                st.success(
                    "Traffic video started."
                )


                while True:

                    success, frame = cap.read()


                    # =============================
                    # VIDEO FINISHED
                    # =============================

                    if not success:

                        st.info(
                            "Traffic video finished."
                        )

                        break


                    # =============================
                    # YOLO DETECTION
                    # =============================

                    results = model(
                        frame,
                        conf=confidence_threshold,
                        classes=vehicle_classes,
                        verbose=False
                    )

                    result = results[0]


                    # =============================
                    # RESET COUNTERS
                    # =============================

                    bicycle_count = 0
                    car_count = 0
                    motorcycle_count = 0
                    bus_count = 0
                    truck_count = 0


                    # =============================
                    # PROCESS DETECTIONS
                    # =============================

                    if result.boxes is not None:

                        for box in result.boxes:

                            class_id = int(
                                box.cls[0]
                            )

                            confidence = float(
                                box.conf[0]
                            )


                            if class_id not in vehicle_classes:
                                continue


                            # COUNT VEHICLES

                            if class_id == 1:
                                bicycle_count += 1

                            elif class_id == 2:
                                car_count += 1

                            elif class_id == 3:
                                motorcycle_count += 1

                            elif class_id == 5:
                                bus_count += 1

                            elif class_id == 7:
                                truck_count += 1


                            # BOUNDING BOX

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0]
                            )


                            class_name = result.names[
                                class_id
                            ]


                            # DRAW BOX

                            cv2.rectangle(
                                frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2
                            )


                            # DISPLAY LABEL

                            label = (
                                f"{class_name} "
                                f"{confidence:.2f}"
                            )

                            cv2.putText(
                                frame,
                                label,
                                (
                                    x1,
                                    max(y1 - 10, 20)
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 0),
                                2
                            )


                    # =============================
                    # TOTAL VEHICLES
                    # =============================

                    total_vehicles = (
                        bicycle_count
                        + car_count
                        + motorcycle_count
                        + bus_count
                        + truck_count
                    )


                    # =============================
                    # SIGNAL TIMING
                    # =============================

                    traffic_density, green_time = (
                        calculate_signal_timing(
                            total_vehicles
                        )
                    )


                    # =============================
                    # UPDATE METRICS
                    # =============================

                    car_metric.metric(
                        "🚗 Cars",
                        car_count
                    )

                    motorcycle_metric.metric(
                        "🏍 Motorcycles",
                        motorcycle_count
                    )

                    bus_metric.metric(
                        "🚌 Buses",
                        bus_count
                    )

                    truck_metric.metric(
                        "🚚 Trucks",
                        truck_count
                    )


                    total_metric.metric(
                        "🚘 Total Vehicles",
                        total_vehicles
                    )


                    density_metric.metric(
                        "📊 Traffic Density",
                        traffic_density
                    )


                    # =============================
                    # SIGNAL TIME
                    # =============================

                    _color = (
                        "🟢" if traffic_density == "LOW"
                        else "🟡" if traffic_density == "MEDIUM"
                        else "🔴"
                    )
                    signal_placeholder.markdown(
                        f"""
                        #### 🚦 Adaptive Signal Recommendation
                        | Metric | Value |
                        |--------|-------|
                        | Vehicles Detected | **{total_vehicles}** |
                        | Traffic Density   | {_color} **{traffic_density}** |
                        | Recommended Green Time | 🟩 **{green_time} seconds** |
                        """
                    )


                    # =============================
                    # DISPLAY VIDEO
                    # =============================

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    video_placeholder.image(
                        frame_rgb,
                        channels="RGB",
                        use_container_width=True
                    )


                    time.sleep(0.01)


                cap.release()


# =========================================================
# FOUR-WAY TRAFFIC VIDEO
# =========================================================

else:  # Four-Way Traffic Video

    st.info("🚦 Four-Way Traffic Video mode selected")

    # =====================================================
    # FOUR UPLOADERS
    # =====================================================

    st.markdown("### 📂 Upload Four Direction Videos")

    ACCEPTED_TYPES = ["mp4", "avi", "mov", "mkv"]

    uc1, uc2 = st.columns(2)
    uc3, uc4 = st.columns(2)

    with uc1:
        north_file = st.file_uploader(
            "🔼 NORTH ROAD VIDEO",
            type=ACCEPTED_TYPES,
            key="four_way_north",
        )

    with uc2:
        south_file = st.file_uploader(
            "🔽 SOUTH ROAD VIDEO",
            type=ACCEPTED_TYPES,
            key="four_way_south",
        )

    with uc3:
        east_file = st.file_uploader(
            "▶ EAST ROAD VIDEO",
            type=ACCEPTED_TYPES,
            key="four_way_east",
        )

    with uc4:
        west_file = st.file_uploader(
            "◀ WEST ROAD VIDEO",
            type=ACCEPTED_TYPES,
            key="four_way_west",
        )


    # =====================================================
    # UPLOAD STATUS
    # =====================================================

    all_uploaded = all([
        north_file is not None,
        south_file is not None,
        east_file  is not None,
        west_file  is not None,
    ])

    if not all_uploaded:
        st.warning(
            "⚠️  Please upload all four direction videos to begin analysis.  "
            "\n\nStatus:"
        )
        status_cols = st.columns(4)
        for col, name, f in zip(
            status_cols,
            ["North", "South", "East", "West"],
            [north_file, south_file, east_file, west_file],
        ):
            with col:
                if f:
                    st.success(f"{name}: {f.name}")
                else:
                    st.error(f"{name}: Not uploaded")

    else:
        # =================================================
        # AUTO-START: detect new upload session by hashing
        # file names+sizes. If the set of files changed,
        # tear down old workers and create fresh ones.
        # =================================================
        import threading as _threading

        DIRECTIONS = ["north", "south", "east", "west"]

        _upload_key = "|".join([
            f"{north_file.name}:{north_file.size}",
            f"{south_file.name}:{south_file.size}",
            f"{east_file.name}:{east_file.size}",
            f"{west_file.name}:{west_file.size}",
        ])

        if st.session_state.get("_upload_key") != _upload_key:
            # Tear down old workers
            old_workers = st.session_state.get("four_way_workers")
            if old_workers:
                for _ow in old_workers.values():
                    try:
                        _ow.release()
                    except Exception:
                        pass
            reset_smoothers()

            _model_lock = _threading.Lock()

            try:
                import torch
                _cuda_available = torch.cuda.is_available()
                _device_label   = "CUDA" if _cuda_available else "CPU"
                _device_name    = torch.cuda.get_device_name(0) if _cuda_available else "CPU"
            except Exception:
                _device_label = "CPU"
                _device_name  = "CPU"

            workers = {
                "north": VideoWorker("north", north_file, model, _model_lock),
                "south": VideoWorker("south", south_file, model, _model_lock),
                "east":  VideoWorker("east",  east_file,  model, _model_lock),
                "west":  VideoWorker("west",  west_file,  model, _model_lock),
            }
            for _w in workers.values():
                _w.start()

            st.session_state["four_way_workers"]    = workers
            st.session_state["four_way_controller"] = FourWaySignalController()
            st.session_state["four_way_device"]     = (_device_label, _device_name)
            st.session_state["_upload_key"]         = _upload_key

        else:
            workers       = st.session_state["four_way_workers"]
            _device_label, _device_name = st.session_state.get("four_way_device", ("CPU", "CPU"))

        st.success(f"✅ All four videos uploaded — 🖥️ YOLO running on **{_device_label}** ({_device_name})")

        # =====================================================
        # PART A — VIDEO PLAYERS (rendered ONCE, play forever)
        # =====================================================
        # These sit OUTSIDE the fragment so they are never
        # re-created on fragment reruns. The browser HTML5
        # player keeps playing uninterrupted while signals update.
        # =====================================================
        st.markdown("---")
        st.markdown("### 🎬 Live Video Feeds — Auto Playing")

        v_r1c1, v_r1c2 = st.columns(2)
        v_r2c1, v_r2c2 = st.columns(2)

        with v_r1c1:
            st.caption("🔼 **NORTH**")
            st.video(workers["north"].tmpfile_path, autoplay=True, loop=True, muted=True)
        with v_r1c2:
            st.caption("🔽 **SOUTH**")
            st.video(workers["south"].tmpfile_path, autoplay=True, loop=True, muted=True)
        with v_r2c1:
            st.caption("▶ **EAST**")
            st.video(workers["east"].tmpfile_path, autoplay=True, loop=True, muted=True)
        with v_r2c2:
            st.caption("◀ **WEST**")
            st.video(workers["west"].tmpfile_path, autoplay=True, loop=True, muted=True)

        # =====================================================
        # PART B — LIVE DASHBOARD FRAGMENT
        # =====================================================
        # @st.fragment(run_every=0.5) reruns ONLY this block
        # every 0.5 s — completely independent of the video
        # players above. No while-loop, no blocking. Streamlit
        # schedules the rerun automatically in the background.
        # =====================================================

        @st.fragment(run_every=0.5)
        def _live_dashboard():
            _workers    = st.session_state.get("four_way_workers", {})
            _controller = st.session_state.get("four_way_controller")
            _dev, _     = st.session_state.get("four_way_device", ("CPU", "CPU"))

            if not _workers or _controller is None:
                st.warning("⏳ Waiting for workers to initialise...")
                return

            _dirs = ["north", "south", "east", "west"]

            # ---- Read latest counts from background threads ----
            _counts  = {}
            _unique  = {}
            for _d in _dirs:
                _w = _workers[_d]
                _c, _, _, _ = _w.get_latest_counts()
                _counts[_d] = _c
                _unique[_d] = getattr(_w, "unique_total", 0)

            _analysis     = analyze_intersection(_counts, _unique)
            _signal_state = _controller.update(_analysis)

            # ---- YOLO Detection thumbnails ----
            st.markdown("---")
            st.markdown("### 🔍 YOLO Detection View")
            _dt1, _dt2 = st.columns(2)
            _dt3, _dt4 = st.columns(2)
            _dcols = {
                "north": _dt1, "south": _dt2,
                "east":  _dt3, "west":  _dt4,
            }
            import cv2 as _cv2
            for _d in _dirs:
                _w = _workers[_d]
                _thumb = _w.get_latest_thumbnail()
                with _dcols[_d]:
                    if _thumb is not None:
                        _rgb = _cv2.cvtColor(_thumb, _cv2.COLOR_BGR2RGB)
                        st.image(_rgb, channels="RGB", use_container_width=True)
                    elif _w.finished:
                        st.info(f"📹 {_d.upper()} — Video Ended")
                    else:
                        st.caption(f"⏳ {_d.upper()} — Waiting for first frame...")

            # ---- Signal Control ----
            st.markdown("---")
            st.markdown("### 🚦 Signal Control")
            _pc, _vc = st.columns([1, 2])
            with _pc:
                render_phase_panel(_signal_state)
            with _vc:
                render_intersection_visualization(_signal_state)

            st.markdown("---")
            render_signal_decision(_signal_state, _analysis)

            st.markdown("---")
            render_intersection_summary(_counts, _analysis, _signal_state)

            # ---- Per-Direction Stats ----
            st.markdown("### 📊 Per-Direction Statistics")
            _sc = st.columns(4)
            for _i, _d in enumerate(_dirs):
                with _sc[_i]:
                    render_direction_stats(
                        _d,
                        _counts.get(_d, {}),
                        _analysis.get(_d, {}),
                    )

            # ---- Performance Debug ----
            render_performance_debug(
                device          = _dev,
                inference_size  = INFERENCE_SIZE,
                process_every_n = PROCESS_EVERY_N_FRAMES,
                workers         = _workers,
                signal_state    = _signal_state,
            )

            if all(_workers[_d].finished for _d in _dirs):
                st.success("✅ All four videos have finished processing.")

        _live_dashboard()