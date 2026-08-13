# Experience-Aware Drift Recovery for Autonomous Robots

**Research-lab quality desktop simulator** for autonomous mobile robots with localization drift, experience-based landmark learning, and intelligent recovery.

![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)
![Pygame](https://img.shields.io/badge/pygame-2.5+-green.svg)
![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)
![Status](https://img.shields.io/badge/status-v1.0.0-brightgreen.svg)

---

## Overview

This application simulates a differential-drive indoor robot navigating a 2D environment. When localization drifts (wheel slip, encoder bias, IMU drift, sensor noise), confidence drops and an **experience-aware recovery planner** selects the best landmark using historical reliability — then learns from every recovery attempt.

Designed for demos, hackathons, research presentations, and teaching autonomous navigation concepts.

---

## Features

| Area | Capabilities |
|------|----------------|
| **Map & Robot** | Indoor map engine, differential-drive kinematics, path planning, navigation |
| **Localization** | True vs estimated pose, odometry, sensor models, uncertainty |
| **Drift** | Wheel slip, encoder error, IMU drift, noise models, artificial injection |
| **Confidence** | Multi-factor score, trends, automatic recovery triggers |
| **Memory** | SQLite landmark bank, persistent reliability across runs |
| **Recovery** | Ranked landmark selection, hybrid strategy, state machine, paths |
| **Learning** | Reward model, trust updates, experience buffer, improving over time |
| **XAI** | Decision explanations, candidate ranking, rejection reasons |
| **UI** | Professional dashboard, trust panel, live telemetry |
| **Analytics** | Live graphs, statistics, trend analysis, CSV/image export |
| **Presentation** | Automated demo timeline with captions and replay |
| **Reporting** | PDF / CSV report generation |

---

## Screenshots

Run the app and use:

- **S** — start simulation  
- **P** — presentation mode (full automated demo)  
- **D** — inject random drift  
- **Space** — pause / resume  
- **R** — reset  
- **E** — export report  
- **Esc** — quit  

---

## Project structure

```
ExperienceAwareDriftRecovery/
├── main.py                 # Entry point
├── config.py               # Central configuration
├── requirements.txt
├── README.md
├── LICENSE
├── core/                   # Map, robot, localization, drift, recovery, viz
├── learning/               # Landmark memory, reliability learning
├── database/               # SQLite schema & access
├── ui/                     # Dashboard, panels, trust panel
├── analytics/              # Metrics, graphs, trends
├── presentation/           # Automated demo mode
├── reporting/              # PDF / CSV reports
├── utils/                  # Geometry, helpers, constants
├── assets/                 # Icons, fonts, textures
├── reports/                # Generated report output
└── logs/                   # Application logs
```

---

## Requirements

- **Python 3.12+** (3.10+ may work)
- Windows / Linux / macOS

### Dependencies

```
pygame>=2.5.2
opencv-python>=4.8.0
numpy>=1.26.0
pandas>=2.1.0
matplotlib>=3.8.0
reportlab>=4.0.0
```

---

## Installation

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/ExperienceAwareDriftRecovery.git
cd ExperienceAwareDriftRecovery

# Virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# Install
pip install -r requirements.txt
```

---

## Run

```bash
python main.py
```

### Keyboard controls

| Key | Action |
|-----|--------|
| **S** | Start simulation |
| **P** | Start presentation mode |
| **D** | Inject random drift |
| **Space** | Pause / resume |
| **R** | Reset simulation |
| **E** | Export report |
| **F11** | Toggle fullscreen |
| **Esc** | Quit |

---

## How the intelligence pipeline works

1. Robot navigates the indoor map  
2. Drift is injected (or accumulates from noise models)  
3. Estimated pose diverges from true pose  
4. Confidence monitor detects degradation  
5. Recovery planner ranks landmarks (reliability, success rate, distance, time)  
6. Decision engine explains the choice (XAI)  
7. Robot navigates to the landmark and re-localizes  
8. Learning engine updates landmark reliability in SQLite  
9. Next recovery prefers trusted landmarks → **visible improvement over runs**

---

## GitHub publish checklist

1. Create a new repository on GitHub (e.g. `ExperienceAwareDriftRecovery`)  
2. Do **not** commit `venv/`, `__pycache__/`, `*.db`, or large `logs/`  
3. Push:

```bash
git init
git add .
git commit -m "Initial release: Experience-Aware Drift Recovery v1.0.0"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ExperienceAwareDriftRecovery.git
git push -u origin main
```

4. On GitHub: add topics (`robotics`, `pygame`, `slam`, `localization`, `xai`) and a short description  
5. Optional: create a Release tagged `v1.0.0` and attach a zip of the source  

---

## Configuration

Edit `config.py` for window size, FPS, robot speeds, recovery thresholds, paths, and logging.

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Citation

If you use this project in research or coursework, please credit:

> Experience-Aware Drift Recovery for Autonomous Robots — research simulation platform (2026).

---

## Disclaimer

This is a **simulation** for research and education. It is not a production navigation stack for real robots.
