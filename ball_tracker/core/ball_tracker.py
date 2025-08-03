"""
Ball tracking implementation with Kalman filter and MediaPipe integration.

This module implements ball tracking with ID consistency across frames,
using Kalman filters for prediction and MediaPipe for pose detection.
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import defaultdict
from typing import List, Dict, Optional, Tuple, Any
from .kalman_filter import KalmanFilter


class BallTracker:
    """
    Ball tracking with Kalman filter and MediaPipe foot detection.
    
    Implements object tracking with ID consistency across frames using:
    - Kalman filters for position prediction
    - Distance-based association for track continuity
    - MediaPipe pose detection for foot-ball interaction
    """
    
    def __init__(self, 
                 movement_threshold: float = 5.0,
                 foot_proximity_threshold: float = 100.0,
                 max_track_distance: float = 100.0,
                 max_history_length: int = 30):
        """
        Initialize the ball tracker.
        
        Args:
            movement_threshold: Minimum distance to consider ball as moving
            foot_proximity_threshold: Distance threshold for foot-ball interaction
            max_track_distance: Maximum distance for track association
            max_history_length: Maximum number of positions to keep per track
        """
        self.track_history = defaultdict(list)  # track_id -> list of positions
        self.kalman_filters = defaultdict(KalmanFilter)  # track_id -> KalmanFilter
        self.track_colors = {}  # track_id -> color
        self.next_track_id = 1  # Start track IDs from 1
        self.movement_threshold = movement_threshold
        self.stationary_frames = defaultdict(int)  # track_id -> consecutive stationary frames
        self.foot_proximity_threshold = foot_proximity_threshold
        self.active_ball_id = None  # Currently active ball near foot
        self.foot_history = []  # Track foot position history
        self.max_track_distance = max_track_distance
        self.max_history_length = max_history_length
    
    def get_color(self, track_id: int) -> Tuple[int, int, int]:
        """
        Get unique color for track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Tuple[int, int, int]: BGR color tuple
        """
        if track_id not in self.track_colors:
            # Generate unique color using golden angle approximation
            hue = (track_id * 137.508) % 360
            color = tuple(int(x * 255) for x in cv2.cvtColor(
                np.array([[[hue, 100, 100]]], dtype=np.uint8), 
                cv2.COLOR_HSV2BGR)[0, 0])
            self.track_colors[track_id] = color
        return self.track_colors[track_id]
    
    def update_tracks(self, detections: List[Dict], frame_number: int) -> List[Dict]:
        """
        Update tracks with new detections using Hungarian algorithm approach.
        
        Args:
            detections: List of detection dictionaries
            frame_number: Current frame number
            
        Returns:
            List[Dict]: Updated tracks with IDs
        """
        updated_tracks = []
        
        for detection in detections:
            bbox = detection['bbox']
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            
            # Find closest existing track or create new one
            best_track_id = self._find_best_track(center_x, center_y)
            
            if best_track_id is None:
                # Create new track
                best_track_id = self.next_track_id
                self.next_track_id += 1
                self.kalman_filters[best_track_id] = KalmanFilter()
            
            # Update Kalman filter
            self.kalman_filters[best_track_id].update(np.array([center_x, center_y]))
            
            # Update track history
            self.track_history[best_track_id].append([center_x, center_y, frame_number])
            
            # Keep only last N positions for each track
            if len(self.track_history[best_track_id]) > self.max_history_length:
                self.track_history[best_track_id] = self.track_history[best_track_id][-self.max_history_length:]
            
            updated_tracks.append({
                'track_id': best_track_id,
                'bbox': bbox,
                'confidence': detection['confidence'],
                'center': [center_x, center_y]
            })
        
        return updated_tracks
    
    def _find_best_track(self, center_x: float, center_y: float) -> Optional[int]:
        """
        Find the best existing track for a detection.
        
        Args:
            center_x: Detection center x coordinate
            center_y: Detection center y coordinate
            
        Returns:
            Optional[int]: Best track ID or None if no suitable track found
        """
        min_distance = float('inf')
        best_track_id = None
        
        for track_id, positions in self.track_history.items():
            if positions:  # If track has history
                last_pos = positions[-1]
                distance = np.sqrt((center_x - last_pos[0])**2 + (center_y - last_pos[1])**2)
                
                # Predict next position using Kalman filter
                predicted_pos = self.kalman_filters[track_id].predict()
                predicted_distance = np.sqrt((center_x - predicted_pos[0])**2 + (center_y - predicted_pos[1])**2)
                
                # Use the better of actual and predicted distance
                distance = min(distance, predicted_distance)
                
                if distance < min_distance and distance < self.max_track_distance:
                    min_distance = distance
                    best_track_id = track_id
        
        return best_track_id
    
    def predict_next_positions(self) -> Dict[int, np.ndarray]:
        """
        Predict next positions for all active tracks.
        
        Returns:
            Dict[int, np.ndarray]: Track ID to predicted position mapping
        """
        predictions = {}
        for track_id, kalman in self.kalman_filters.items():
            if self.track_history[track_id]:  # Only predict for tracks with history
                predicted_pos = kalman.predict()
                predictions[track_id] = predicted_pos
        return predictions
    
    def get_ball_status(self, track_id: int) -> str:
        """
        Determine if ball is stationary or in action.
        
        Args:
            track_id: Track identifier
            
        Returns:
            str: Ball status ("STATIONARY", "ACTION", or "UNKNOWN")
        """
        if track_id not in self.track_history or len(self.track_history[track_id]) < 2:
            return "UNKNOWN"
        
        positions = self.track_history[track_id]
        
        # Calculate total distance moved in last few positions
        total_distance = 0
        for i in range(1, min(len(positions), 5)):  # Check last 5 positions
            prev_pos = positions[i-1]
            curr_pos = positions[i]
            distance = np.sqrt((curr_pos[0] - prev_pos[0])**2 + (curr_pos[1] - prev_pos[1])**2)
            total_distance += distance
        
        # If total distance is below threshold, consider stationary
        if total_distance < self.movement_threshold:
            self.stationary_frames[track_id] += 1
            if self.stationary_frames[track_id] >= 3:  # Need 3 consecutive frames to confirm stationary
                return "STATIONARY"
            else:
                return "UNKNOWN"
        else:
            self.stationary_frames[track_id] = 0
            return "ACTION"
    
    def detect_foot_position(self, pose_results, frame_width: int, frame_height: int) -> Optional[Tuple[int, int]]:
        """
        Detect foot position using MediaPipe pose landmarks.
        
        Args:
            pose_results: MediaPipe pose detection results
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Optional[Tuple[int, int]]: Foot position (x, y) or None
        """
        if pose_results.pose_landmarks is None:
            return None
        
        # Get right foot position (more commonly used for kicking)
        right_foot = pose_results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.RIGHT_FOOT_INDEX]
        foot_x = int(right_foot.x * frame_width)
        foot_y = int(right_foot.y * frame_height)
        
        # Also get left foot as backup
        left_foot = pose_results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.LEFT_FOOT_INDEX]
        left_foot_x = int(left_foot.x * frame_width)
        left_foot_y = int(left_foot.y * frame_height)
        
        # Use the foot that's lower in the frame (closer to ground)
        if foot_y > left_foot_y:
            return (foot_x, foot_y)
        else:
            return (left_foot_x, left_foot_y)
    
    def find_active_ball(self, ball_detections: List[Dict], foot_position: Optional[Tuple[int, int]]) -> Optional[Dict]:
        """
        Find the ball closest to the foot (active ball).
        
        Args:
            ball_detections: List of ball detections
            foot_position: Detected foot position
            
        Returns:
            Optional[Dict]: Active ball detection or None
        """
        if foot_position is None or not ball_detections:
            return None
        
        foot_x, foot_y = foot_position
        min_distance = float('inf')
        active_ball = None
        
        for detection in ball_detections:
            bbox = detection['bbox']
            ball_center_x = (bbox[0] + bbox[2]) / 2
            ball_center_y = (bbox[1] + bbox[3]) / 2
            
            # Calculate distance between foot and ball
            distance = np.sqrt((ball_center_x - foot_x)**2 + (ball_center_y - foot_y)**2)
            
            if distance < min_distance and distance < self.foot_proximity_threshold:
                min_distance = distance
                active_ball = detection
        
        return active_ball
    
    def get_ball_velocity(self, track_id: int, fps: float = 30.0) -> float:
        """
        Calculate ball velocity using proper formula: √((x₂−x₁)² + (y₂−y₁)²) / Δt.
        
        Args:
            track_id: Track identifier
            fps: Frames per second
            
        Returns:
            float: Ball velocity in pixels per second
        """
        if track_id not in self.track_history or len(self.track_history[track_id]) < 2:
            return 0.0
        
        positions = self.track_history[track_id]
        
        # Calculate velocity from last two positions
        if len(positions) >= 2:
            prev_pos = positions[-2]  # [x, y, frame_number]
            curr_pos = positions[-1]  # [x, y, frame_number]
            
            # Calculate displacement in pixels
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            displacement = np.sqrt(dx**2 + dy**2)  # in pixels
            
            # Calculate time delta (assuming 1 frame = 1/fps seconds)
            delta_t = 1.0 / fps  # in seconds
            
            # Calculate velocity: displacement / time
            velocity = displacement / delta_t  # in pixels/second
            return velocity
        else:
            return 0.0
    
    def reset(self):
        """Reset all tracking data."""
        self.track_history.clear()
        self.kalman_filters.clear()
        self.track_colors.clear()
        self.next_track_id = 1
        self.stationary_frames.clear()
        self.active_ball_id = None
        self.foot_history.clear()
