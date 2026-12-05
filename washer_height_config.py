"""Editable height limits for three stations, each holding three washers.

Measurements are bounding-box heights in pixels in the original camera frame.
Set min/max for each position. Leave either value as None to disable that side
of the check; both None disables height-based rejection for that position.
"""

STATIONS = ("left", "center", "right")
WASHER_POSITIONS = ("top", "middle", "bottom")

# Overlay appearance. Text has no filled background; a dark text outline keeps
# it readable on both bright and dark parts of the image.
SHOW_HEIGHT_PX = True
SHOW_CONFIDENCE = False
BOUNDING_BOX_STYLE = "corners"  # "corners" or "full"
CORNER_LENGTH_RATIO = 0.22  # Fraction of the shorter box side, capped below.
LABEL_BACKGROUND_ALPHA = 0.72  # White tint opacity; 0 is clear, 1 is solid white.

# The only image split is horizontal, separating the left/center/right
# stations. Washer positions inside each station are assigned by sorting the
# detected boxes from bottom to top; there is no fixed y-split.
X_SPLIT_FRACTIONS = (1.0 / 3.0, 2.0 / 3.0)

# Set independent min/max box-height limits (pixels in the original frame) for
# every washer position at every holder station. Example: min=80, max=140.
# None disables that side of a range. Fill these after measuring your camera.
WASHER_HEIGHT_LIMITS_PX = {
    "left": {
        "top": {"min": 86, "max": 100},
        "middle": {"min": 85, "max": 95},
        "bottom": {"min": 59, "max": 70},
    },
    "center": {
        "top": {"min": 86, "max": 100},
        "middle": {"min": 85, "max": 95},
        "bottom": {"min": 59, "max": 70},
    },
    "right": {
        "top": {"min": 80, "max": 98},
        "middle": {"min": 80, "max": 98},
        "bottom": {"min": 55, "max": 75},
    },
}
