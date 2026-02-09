# Color State Detection System Configuration

# Camera Settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_RATE = 30

# Color Detection Ranges (HSV format: [Hue, Saturation, Value])
# Hue: 0-180, Saturation: 0-255, Value: 0-255

# Red (requires two ranges due to hue wrapping)
RED_LOWER_1 = [0, 120, 70]
RED_UPPER_1 = [10, 255, 255]
RED_LOWER_2 = [170, 120, 70]
RED_UPPER_2 = [180, 255, 255]

# Green
GREEN_LOWER = [40, 40, 40]
GREEN_UPPER = [80, 255, 255]

# Blue (example for adding new colors)
BLUE_LOWER = [100, 150, 0]
BLUE_UPPER = [140, 255, 255]

# Yellow (example)
YELLOW_LOWER = [20, 100, 100]
YELLOW_UPPER = [30, 255, 255]

# Detection Parameters
MIN_CONTOUR_AREA = 500  # Minimum pixel area to consider a detection valid
MORPHOLOGY_KERNEL_SIZE = 5  # Size of kernel for noise reduction (odd number)

# State Detection Parameters
BLINK_THRESHOLD = 0.5  # Maximum duration (seconds) for a state to be considered a blink
BLINK_PATTERN_LENGTH = 10  # Number of recent states to keep for blink detection

# Prediction Parameters
PREDICTION_WINDOW_SIZE = 10  # Number of past states to use for ML predictions
MIN_SAMPLES_FOR_ML = 20  # Minimum historical samples needed before training ML models

# Data Storage
MAX_HISTORY_LENGTH = 1000  # Maximum number of state changes to keep in memory
AUTO_SAVE_INTERVAL = 300  # Auto-save data every N seconds (0 to disable)
DATA_FILENAME = 'color_state_data.json'

# Display Settings
SHOW_MASKS_BY_DEFAULT = False
INFO_PANEL_HEIGHT = 250
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Advanced Settings
ENABLE_ML_PREDICTIONS = True  # Enable machine learning-based predictions
ML_MODEL_TYPE = 'random_forest'  # Options: 'random_forest', 'linear', 'ensemble'
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence score to show predictions

# Feature Engineering
FEATURES_TO_EXTRACT = [
    'mean_duration',
    'std_duration',
    'max_duration',
    'min_duration',
    'mean_state',
    'recent_duration_1',
    'recent_duration_2',
    'blink_count',
    'total_time',
    'median_duration'
]

# Logging
VERBOSE = True  # Print debug information
LOG_STATE_CHANGES = True  # Print each state change to console
