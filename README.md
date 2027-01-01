# Intelligent Traffic Management System

A computer vision-based adaptive traffic signal control system powered by **YOLO11**, **OpenCV**, and **Streamlit**. It detects and tracks vehicles across single-road or four-way intersections and dynamically calculates green signal durations based on traffic density.

## Features

- **Vehicle Detection & Classification** — Detects bicycles, cars, motorcycles, buses, and trucks using YOLO11 (`yolo11n.pt`).
- **Adaptive Signal Timing** — Dynamically computes green signal durations based on vehicle count and traffic density (`chapter5/signal_timing.py`).
- **Four-Way Intersection Controller** — 12-phase state machine (`NORTH / EAST / SOUTH / WEST` green, yellow, and all-red safety intervals) with per-direction tracking and locked countdowns (`chapter6/four_way/`).
- **Interactive Streamlit Dashboard** (`chapter6/dashboard.py`) with three modes:
  - **Four-Way Traffic Video** — Upload North, South, East, and West road videos for real-time adaptive signal simulation.
  - **Traffic Video** — Run detection and timing on a local video file (`chapter2/traffic.mp4`).
  - **Laptop Camera** — Run live detection from a local webcam.

## Project Structure

```text
Traffic_Signal/
├── chapter2/                  # Camera & image basics (sample image: traffic.jpg)
├── chapter3/                  # YOLO11 vehicle detection scripts
├── chapter4/                  # Vehicle tracking & counting
├── chapter5/                  # Traffic density & adaptive signal timing formula
├── chapter6/
│   ├── dashboard.py           # Main Streamlit dashboard
│   ├── traffic_engine.py      # Single-frame detection & counting helper
│   ├── requirements.txt       # Python dependencies for the dashboard
│   └── four_way/              # Four-way intersection modules
│       ├── video_processor.py
│       ├── vehicle_tracker.py
│       ├── traffic_analyzer.py
│       ├── signal_controller.py
│       └── signal_visualization.py
├── requirements.txt           # Root dependency pointer (for deployment)
└── packages.txt               # System libs for Linux / Streamlit Cloud
```

## Quick Start (Run Locally)

### 1. Clone the repository

```bash
git clone https://github.com/Ashwanth531/Traffic_Signal.git
cd Traffic_Signal
```

### 2. Create a virtual environment & install dependencies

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

> **Note:** If you want to run the standalone OpenCV window scripts (`cv2.imshow`) in `chapter2/`–`chapter5/`, install `opencv-python` instead of `opencv-python-headless`.

### 3. Run the dashboard

```bash
streamlit run chapter6/dashboard.py
```

Open http://localhost:8501 in your browser.

> **YOLO Weights:** Model weights (`*.pt`) and sample videos (`*.mp4`) are excluded from git to keep the repository lightweight. On first run, `dashboard.py` automatically downloads `yolo11n.pt` via Ultralytics (or loads `chapter3/yolo11n.pt` if present locally).

## Hosting a Live Link for GitHub Viewers

You can deploy this dashboard for free on **Streamlit Community Cloud** so anyone viewing this repository can open and use it right in their browser:

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**.
3. Select repository: `Ashwanth531/Traffic_Signal`, branch: `main`.
4. Set **Main file path** to `chapter6/dashboard.py`.
5. Click **Deploy**.

Once deployed, add your live Streamlit URL to the top of this README and to the repository's **About → Website** field on GitHub.

> **Cloud note:** In a hosted deployment, **Four-Way Traffic Video** works directly via browser file uploads. **Laptop Camera** and **Traffic Video** require local hardware / a local `chapter2/traffic.mp4` file.
