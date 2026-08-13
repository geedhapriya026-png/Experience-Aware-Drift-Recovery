"""
Utility package for Experience-Aware Drift Recovery.
"""

from .constants import *
from .helpers import *

__all__ = [
    # constants
    "PANEL_PADDING",
    "PANEL_MARGIN",
    "PANEL_SPACING",
    "PANEL_BORDER_RADIUS",
    "PANEL_BORDER_WIDTH",
    "SIDEBAR_WIDTH",
    "INFO_PANEL_WIDTH",
    "TITLE_BAR_HEIGHT",
    "STATUS_BAR_HEIGHT",
    "DEFAULT_FONT_SIZE",
    "SMALL_FONT_SIZE",
    "MEDIUM_FONT_SIZE",
    "LARGE_FONT_SIZE",
    "TITLE_FONT_SIZE",
    "HEADER_FONT_SIZE",
    "BUTTON_HEIGHT",
    "BUTTON_MIN_WIDTH",
    "BUTTON_PADDING_X",
    "BUTTON_BORDER_RADIUS",
    "GRID_SPACING",
    "GRID_LINE_WIDTH",
    "ANIMATION_DURATION_MS",
    "HOVER_TRANSITION_MS",
    "STATUS_ITEM_SPACING",
    # helpers
    "clamp",
    "lerp",
    "inverse_lerp",
    "distance",
    "distance_squared",
    "angle_between",
    "normalize_angle",
    "angle_difference",
    "degrees_to_radians",
    "radians_to_degrees",
    "world_to_screen",
    "screen_to_world",
    "color_lerp",
    "now_ms",
    "elapsed_ms",
    "format_fps",
    "safe_div",
    "point_in_rect",
]
