# Ball Tracking and Analysis System

A comprehensive computer vision system for ball tracking and analysis in sports videos, implementing advanced object tracking techniques with ID consistency across frames.

## 🎯 Features

- **Real-time Ball Detection**: Using YOLOv11n for accurate ball detection
- **Image Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization) for improved detection in varying lighting conditions
- **Pose Detection**: MediaPipe integration for human pose estimation
- **Advanced Tracking**: Kalman filter-based tracking with ID consistency
- **Foot-Ball Interaction**: Detection of active balls near player feet
- **Velocity Analysis**: Real-time ball velocity calculation
- **Status Classification**: Distinguishes between stationary and active balls
- **Enhanced Visualization**: Color-coded tracking with trajectory visualization

## 🏗️ Project Structure

```
flickit-app-level2/
├── ball_tracker/
│   ├── __init__.py              # Package initialization
│   ├── core/                    # Core tracking components
│   │   ├── __init__.py
│   │   ├── kalman_filter.py     # Kalman filter implementation
│   │   └── ball_tracker.py      # Ball tracking with ID consistency
│   ├── detection/               # Detection components
│   │   ├── __init__.py
│   │   ├── ball_detector.py     # YOLO-based ball detection
│   │   └── pose_detector.py     # MediaPipe pose detection
│   ├── visualization/           # Visualization components
│   │   ├── __init__.py
│   │   └── visualizer.py        # Drawing and rendering utilities
│   └── processing/              # Processing pipeline
│       ├── __init__.py
│       └── video_processor.py   # Main video processing pipeline
├── main.py                      # Application entry point
├── config.py                    # Configuration parameters
├── test_refactored.py           # Test script for modular components
├── requirements.txt             # Python dependencies
├── requirements.in              # Core dependencies
├── README.md                    # This file
└── test.mp4                     # Test video file
```

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd flickit-app-level2
   ```

2. **Create virtual environment with uv**:
   ```bash
   uv venv --python 3.12 flickit-app-level2-venv
   source flickit-app-level2-venv/bin/activate  # On Windows: flickit-app-level2-venv\Scripts\activate
   ```

3. **Compile and install dependencies**:
   ```bash
   uv pip compile requirements.in -o requirements.txt
   uv pip install -r requirements.txt
   ```

## 📖 Usage

### Basic Usage

```bash
python main.py
```

This will process the `test.mp4` file and generate `output.mp4` with tracking visualizations.

### Testing

Run the test script to verify the modular components:

```bash
python test_refactored.py
```

This will test all the refactored components (Kalman Filter, Ball Tracker, Ball Detector, Pose Detector, Visualizer) to ensure they work correctly.

### Configuration

Modify `config.py` to adjust parameters:

```python
# Adjust detection confidence
VIDEO_CONFIG['conf_threshold'] = 0.6

# Change tracking sensitivity
BALL_TRACKING_CONFIG['movement_threshold'] = 3.0

# Modify visualization colors
VISUALIZATION_CONFIG['colors']['active_ball_dot'] = (255, 0, 0)
```

## 🔧 Technical Architecture

### SOLID Principles Implementation

1. **Single Responsibility Principle (SRP)**:
   - `KalmanFilter`: Handles only state prediction and estimation
   - `BallDetector`: Manages only ball detection logic
   - `PoseDetector`: Handles only pose detection
   - `Visualizer`: Manages only visualization aspects

2. **Open/Closed Principle (OCP)**:
   - Components are extensible without modification
   - New detection models can be added by implementing interfaces
   - Visualization styles can be extended through inheritance

3. **Liskov Substitution Principle (LSP)**:
   - All detector classes follow common interfaces
   - Tracking components can be swapped without breaking functionality

4. **Interface Segregation Principle (ISP)**:
   - Clean, focused interfaces for each component
   - No forced dependencies on unused methods

5. **Dependency Inversion Principle (DIP)**:
   - High-level modules depend on abstractions
   - Configuration-driven component initialization

### Object Tracking Techniques

#### 1. Kalman Filter Implementation
- **State Model**: 4-state system [x, y, vx, vy]
- **Prediction**: Linear motion model with velocity
- **Update**: Measurement fusion with optimal gain
- **Benefits**: Smooth tracking, noise reduction, prediction capability

#### 2. ID Consistency Management
- **Distance-based Association**: Euclidean distance between detections and tracks
- **Prediction-aided Matching**: Uses Kalman filter predictions for better association
- **Track History**: Maintains position history for each track
- **Unique ID Assignment**: Sequential ID assignment with color coding

#### 3. Track Association Algorithm
```python
def _find_best_track(self, center_x, center_y):
    min_distance = float('inf')
    best_track_id = None
    
    for track_id, positions in self.track_history.items():
        if positions:
            # Calculate distance to last position
            last_pos = positions[-1]
            distance = sqrt((center_x - last_pos[0])² + (center_y - last_pos[1])²)
            
            # Use Kalman prediction for better association
            predicted_pos = self.kalman_filters[track_id].predict()
            predicted_distance = sqrt((center_x - predicted_pos[0])² + (center_y - predicted_pos[1])²)
            
            # Use minimum of actual and predicted distance
            distance = min(distance, predicted_distance)
            
            if distance < min_distance and distance < self.max_track_distance:
                min_distance = distance
                best_track_id = track_id
    
    return best_track_id
```

#### 4. Ball Status Classification
- **Movement Analysis**: Calculates total displacement over recent frames
- **Stationary Detection**: Requires 3 consecutive frames below threshold
- **Velocity Calculation**: Real-time velocity using displacement/time
- **Status Labels**: "ACTION", "STATIONARY", or "UNKNOWN"

## 🎨 Visualization Features

- **Color-coded Tracking**: Unique colors for each track ID
- **Status Indicators**: Different visual styles for active vs stationary balls
- **Velocity Display**: Real-time velocity values
- **Pose Visualization**: Human pose landmarks and connections
- **Foot Position**: Highlighted foot position for interaction analysis
- **Prediction Markers**: Future position predictions
- **Statistics Overlay**: Real-time tracking statistics

## 📊 Performance Metrics

The system tracks and reports:
- Total frames processed
- Number of detections per frame
- Track count and consistency
- Processing time and FPS
- Detection confidence scores

## 🔍 Models and Techniques Used

### 1. YOLOv11n (You Only Look Once)
- **Purpose**: Real-time object detection
- **Classes**: Sports balls, soccer balls, footballs
- **Advantages**: Fast inference, good accuracy
- **Enhancement**: CLAHE preprocessing for better contrast

### 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Purpose**: Image enhancement for improved detection accuracy
- **Implementation**: Applied to luminance channel in LAB color space
- **Benefits**: 
  - Improves local contrast in varying lighting conditions
  - Limits noise amplification through contrast clipping
  - Preserves original color information
  - Adapts to local image characteristics
- **Configuration**: Adjustable clip limit and tile grid size

### 3. MediaPipe Pose
- **Purpose**: Human pose estimation
- **Landmarks**: 33 body landmarks
- **Features**: Real-time, robust to occlusion
- **Application**: Foot position detection for ball interaction

### 4. Kalman Filter
- **Purpose**: State estimation and prediction
- **Model**: Linear motion with constant velocity
- **States**: Position (x, y) and velocity (vx, vy)
- **Benefits**: Noise reduction, prediction capability

## 🛠️ Dependencies

- **OpenCV**: Computer vision operations
- **NumPy**: Numerical computations
- **Ultralytics**: YOLO model inference
- **MediaPipe**: Pose detection
- **Pathlib**: File path handling

## 📝 Configuration Options

Key configurable parameters in `config.py`:

- **Detection**: Confidence thresholds, model selection
- **Image Enhancement**: CLAHE clip limit and tile grid size
- **Tracking**: Distance thresholds, history length
- **Visualization**: Colors, marker sizes, text styles
- **Performance**: Frame intervals, processing options

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Follow SOLID principles in your code
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- YOLO team for the detection model
- MediaPipe team for pose estimation
- OpenCV community for computer vision tools
