"""
Application configuration for Experience-Aware Drift Recovery.
All tunable parameters are centralized here.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"
TEXTURES_DIR = ASSETS_DIR / "textures"
REPORTS_DIR = ASSETS_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
DATABASE_PATH = BASE_DIR / "database" / "robot_memory.db"

# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------
WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 900
WINDOW_TITLE = "Experience-Aware Drift Recovery"
WINDOW_MIN_WIDTH = 1280
WINDOW_MIN_HEIGHT = 720
ALLOW_RESIZE = True
START_FULLSCREEN = False

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
TARGET_FPS = 60
VSYNC = True

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
THEME_NAME = "dark_robotics"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_TO_CONSOLE = True
LOG_TO_FILE = True
LOG_FILE_NAME = "application.log"
LOG_MAX_BYTES = 5_000_000
LOG_BACKUP_COUNT = 3

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_NAME = "ExperienceAwareDriftRecovery"
APP_VERSION = "1.0.0"
APP_AUTHOR = "Robotics Research Lab"

# ---------------------------------------------------------------------------
# Reserved sections (populated in later phases)
# ---------------------------------------------------------------------------
ROBOT = {
    "radius": 18.0,
    "max_linear_speed": 120.0,
    "max_angular_speed": 2.5,
}

MAP = {
    "grid_size": 40,
    "wall_thickness": 8,
}

SIMULATION = {
    "dt": 1.0 / 60.0,
    "noise_std": 0.02,
}

RECOVERY = {
    "confidence_threshold": 0.65,
    "max_recovery_attempts": 5,
}

# ---------------------------------------------------------------------------
# Asset defaults
# ---------------------------------------------------------------------------
DEFAULT_FONT_NAME = "Segoe UI"
DEFAULT_FONT_SIZE = 16
TITLE_FONT_SIZE = 28
HEADER_FONT_SIZE = 20
