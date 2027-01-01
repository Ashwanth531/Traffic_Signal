# 🚦 Intelligent Traffic Management System

**Real-time Computer Vision & Adaptive 4-Way Traffic Signal Control** built with **YOLO11**, **OpenCV**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e)

---

## Overview

Fixed-timer traffic signals waste green time on empty lanes while congested roads keep backing up. This project replaces static timers with a **computer-vision pipeline** that detects and tracks vehicles (`bicycle`, `car`, `motorcycle`, `bus`, `truck`) in real time and dynamically allocates green signal durations based on measured traffic demand.

The repository progresses step-by-step from foundational computer vision scripts (`chapter2`–`chapter5`) to a full **multi-threaded four-way adaptive signal controller and interactive dashboard** (`chapter6`).

### Detection & Adaptive Timing Preview

![YOLO11n Vehicle Detection Demo](assets/detection_demo.jpg)

> Sample output generated with `chapter3/yolo11n.pt` on [`chapter2/traffic.jpg`](chapter2/traffic.jpg) (`conf=0.35`, `iou=0.45`) and evaluated with [`chapter5/signal_timing.py`](chapter5/signal_timing.py).

---

## Key Features

- **Real-Time Multi-Class Vehicle Detection** — Detects bicycles, cars, motorcycles, buses, and trucks using YOLO11 (`yolo11n.pt`).
- **Four-Way Adaptive Intersection Control** — Independently monitors **North, East, South, and West** feeds and dynamically adjusts green phase durations.
- **12-Phase Safety-Validated State Machine** — Cycles strictly through `GREEN → YELLOW → ALL RED` clearance intervals for each direction with a hard runtime safety check ensuring **at most one direction is ever `GREEN`**.
- **Thread-Safe Per-Direction Tracking** — Custom lightweight IoU tracker (`_SimpleIoUTracker`) keeps vehicle IDs isolated per road direction without shared tracker state corruption.
- **Smooth Non-Blocking Dashboard** — Native HTML5 `<video>` playback runs uninterrupted in the browser while background threads run YOLO11 inference and `@st.fragment(run_every=0.5)` refreshes only live metrics and signal visuals.
- **Three Operating Modes** — Supports **Four-Way Traffic Video** (multi-file upload), **Traffic Video** (single local feed), and **Laptop Camera** (live webcam).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Feeds["4-Way Video Feeds"]
        N["North Video"]
        E["East Video"]
        S["South Video"]
        W["West Video"]
    end

    subgraph Worker["VideoWorker (per direction)"]
        R["Reader Thread\n(latest raw frame)"]
        I["Inference Thread\n(mutex-locked YOLO11n)"]
        T["_SimpleIoUTracker\n(isolated track IDs)"]
        R --> I --> T
    end

    subgraph Core["Adaptive Control Core"]
        A["traffic_analyzer.py\nSmoothed Density &\nCumulative Unique Demand"]
        C["signal_controller.py\n12-Phase FSM +\nSafety Validator"]
        A --> C
    end

    subgraph UI["Streamlit Dashboard"]
        V["HTML5 Video Players\n(native browser FPS)"]
        F["@st.fragment (0.5s)\nSignals, Stats & Debug"]
    end

    Feeds --> R
    Feeds --> V
    T --> A
    C --> F
```

---

## Engineering & Design Highlights

| Challenge | Engineering Solution | Where to Look |
| --- | --- | --- |
| **Shared YOLO model across 4 threads corrupts tracker IDs** (`persist=True`) | Replaced with a custom per-direction `_SimpleIoUTracker` (IoU matching + track aging) guarded by a `threading.Lock` only during inference | [`chapter6/four_way/video_processor.py`](chapter6/four_way/video_processor.py) |
| **Streamlit `st.image()` loop causes flickering & freezes video** | Decoupled playback (`st.video()` HTML5 players outside the rerun scope) from analysis using `@st.fragment(run_every=0.5)` and frame-dropping reader/inference threads | [`chapter6/dashboard.py`](chapter6/dashboard.py) |
| **Noisy per-frame counts cause unstable green durations** | Used cumulative unique-vehicle demand for timing ratios (`ratio = dir_unique / sum_unique`) and **locked** each green duration once at phase entry so countdowns never jump mid-phase | [`chapter6/four_way/traffic_analyzer.py`](chapter6/four_way/traffic_analyzer.py) |
| **Preventing conflicting green signals** | Built a 12-phase finite state machine (`GREEN → 4s YELLOW → 2s ALL RED`) plus `_validate_signals()`, which fails safe to **all `RED`** if >1 `GREEN` is ever detected | [`chapter6/four_way/signal_controller.py`](chapter6/four_way/signal_controller.py) |

### Signal Phase Cycle (12 Phases)

```mermaid
flowchart LR
    NG["1. NORTH GREEN\n(10–60s adaptive)"] --> NY["2. NORTH YELLOW\n(4s)"] --> AR1["3. ALL RED\n(2s safety)"]
    AR1 --> EG["4. EAST GREEN\n(10–60s adaptive)"] --> EY["5. EAST YELLOW\n(4s)"] --> AR2["6. ALL RED\n(2s safety)"]
    AR2 --> SG["7. SOUTH GREEN\n(10–60s adaptive)"] --> SY["8. SOUTH YELLOW\n(4s)"] --> AR3["9. ALL RED\n(2s safety)"]
    AR3 --> WG["10. WEST GREEN\n(10–60s adaptive)"] --> WY["11. WEST YELLOW\n(4s)"] --> AR4["12. ALL RED\n(2s safety)"]
    AR4 --> NG
```

---

## Adaptive Timing Logic

### Single-Road Mode ([`chapter5/signal_timing.py`](chapter5/signal_timing.py))
Scales green time linearly with vehicle count (`MIN = 10s`, `MAX = 90s`, `MAX_VEHICLES = 50`):

```python
ratio = min(vehicles / MAX_VEHICLES, 1.0)
green_time = int(round(MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)))
```

| Vehicle Count | Density Label | Recommended Green Time |
| :---: | :---: | :---: |
| 0 – 10 | `LOW` | 10s – 26s |
| 11 – 25 | `MEDIUM` | 28s – 50s |
| 26 – 50+ | `HIGH` | 52s – 90s |

### Four-Way Mode ([`chapter6/four_way/traffic_analyzer.py`](chapter6/four_way/traffic_analyzer.py))
Allocates green time proportionally from each direction's share of total cumulative unique vehicles (`MIN = 10s`, `MAX = 60s`, `YELLOW = 4s`, `ALL_RED = 2s`):

```python
ratio = direction_unique_total / sum_all_unique_totals
green_time = int(round(MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)))
```

---

## Project Structure

```text
Traffic_Signal/
├── assets/
│   └── detection_demo.jpg     # Annotated YOLO11n detection preview
├── .streamlit/
│   └── config.toml            # Dark theme & upload configuration
├── chapter2/                  # OpenCV image & camera fundamentals
├── chapter3/                  # YOLO11 vehicle detection scripts
├── chapter4/                  # Vehicle tracking & counting
├── chapter5/                  # Density classification & linear timing model
├── chapter6/
│   ├── dashboard.py           # Main Streamlit application (3 modes)
│   ├── traffic_engine.py      # Single-frame detection & counting utility
│   ├── requirements.txt       # Dashboard Python dependencies
│   └── four_way/
│       ├── video_processor.py       # 2-thread VideoWorker + _SimpleIoUTracker
│       ├── vehicle_tracker.py       # Standalone direction tracker module
│       ├── traffic_analyzer.py      # Rolling smoother & demand-ratio calculator
│       ├── signal_controller.py     # 12-phase FSM & safety validator
│       └── signal_visualization.py  # Signal UI, stats & debug panels
├── requirements.txt           # Root dependency pointer (-r chapter6/requirements.txt)
├── packages.txt               # Linux system libs for Streamlit Cloud
├── LICENSE                    # MIT License
└── README.md
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Ashwanth531/Traffic_Signal.git
cd Traffic_Signal
```

### 2. Set up environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Note:** For the standalone OpenCV window scripts (`cv2.imshow`) in `chapter2/`–`chapter5/`, install `opencv-python` instead of `opencv-python-headless`.

### 3. Launch the Streamlit dashboard
```bash
streamlit run chapter6/dashboard.py
```

Open **http://localhost:8501** in your browser. Model weights (`*.pt`) and sample videos (`*.mp4`) are excluded from git; on first launch, `dashboard.py` automatically downloads `yolo11n.pt` via Ultralytics (or uses `chapter3/yolo11n.pt` if present locally).

---

## Deploying a Live Demo (Streamlit Community Cloud)

1. Visit https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**.
3. Choose repository **`Ashwanth531/Traffic_Signal`**, branch **`main`**, main file **`chapter6/dashboard.py`**.
4. Click **Deploy** and add the live URL to GitHub **About → Website**.

> In a cloud deployment, **Four-Way Traffic Video** works directly via browser uploads. **Laptop Camera** and local `chapter2/traffic.mp4` modes require local hardware/files.

---

## Roadmap & Future Improvements

- **Emergency Vehicle Priority** — Detect ambulances/fire trucks and trigger immediate safe phase preemption.
- **Line-Crossing Count & Queue Length** — Measure true lane throughput and stopped-vehicle queue depth instead of bounding-box totals alone.
- **Batch / TensorRT Inference** — Batch frames across all four directions into a single forward pass for lower latency on GPU.
- **Automated Tests & CI** — Add unit tests for `_SimpleIoUTracker`, `calculate_signal_timing()`, and the 12-phase safety validator invariants.

---

## Author

**Ashwanth531** — [GitHub Profile](https://github.com/Ashwanth531)

Licensed under the [MIT License](LICENSE).
