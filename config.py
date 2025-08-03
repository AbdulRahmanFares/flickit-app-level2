"""
Configuration file for ball tracking and analysis application.

This module contains all configurable parameters for the application,
making it easy to adjust settings without modifying the core code.
"""

from typing import Tuple

# Video Processing Configuration
VIDEO_CONFIG = {
    'frame_interval': 1,           # Process every Nth frame (1 = every frame)
    'conf_threshold': 0.5,         # Confidence threshold for detections
    'clip_limit': 2.0,            # CLAHE contrast limiting threshold
    'tile_grid_size': (8, 8),     # CLAHE grid size
}

# Ball Detection Configuration
BALL_DETECTION_CONFIG = {
    'model_name': 'yolo11n.pt',   # YOLO model name or path
    'ball_classes': [              # Ball-related class names to detect
        'sports ball', 
        'soccer ball', 
        'football', 
        'ball'
    ],
}

# Pose Detection Configuration
POSE_DETECTION_CONFIG = {
    'static_image_mode': False,
    'model_complexity': 1,         # 0, 1, or 2
    'smooth_landmarks': True,
    'min_detection_confidence': 0.5,
    'min_tracking_confidence': 0.5,
}

# Ball Tracking Configuration
BALL_TRACKING_CONFIG = {
    'movement_threshold': 5.0,     # Minimum distance to consider ball as moving
    'foot_proximity_threshold': 100.0,  # Distance threshold for foot-ball interaction
    'max_track_distance': 100.0,   # Maximum distance for track association
    'max_history_length': 30,      # Maximum number of positions to keep per track
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'colors': {
        'active_ball_dot': (0, 0, 0),        # Black
        'stationary_ball_box': (0, 0, 0),    # Black
        'label_text': (0, 0, 0),             # Black
        'prediction_dot': (0, 0, 0),         # Black
        'pose_landmarks': (255, 0, 0),       # Blue
        'pose_connections': (0, 255, 255),   # Yellow
        'foot_marker': (0, 0, 255)           # Red
    },
    'landmark_radius': 3,
    'connection_thickness': 2,
    'foot_marker_radius': 8,
    'foot_marker_thickness': 2,
}

# File Paths Configuration
FILE_PATHS = {
    'input_video': '../test.mp4',
    'output_video': 'output.mp4',
    'models_dir': './models',
    'logs_dir': './logs',
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    'enable_gpu': True,            # Enable GPU acceleration if available
    'batch_size': 1,              # Batch size for processing
    'num_workers': 0,             # Number of worker processes
}
