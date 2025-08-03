"""
Visualization implementation for ball tracking and pose detection.

This module handles all visualization aspects including drawing bounding boxes,
tracking information, pose landmarks, and status labels.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import sys
import os

# Add the parent directory to the path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import VISUALIZATION_CONFIG


class Visualizer:
    """
    Visualization handler for ball tracking and pose detection.
    
    Implements visualization with:
    - Ball tracking visualization with IDs and status
    - Pose landmark drawing
    - Velocity and status information display
    - Color-coded tracking elements
    """
    
    def __init__(self):
        """Initialize the visualizer."""
        # Use colors from config
        self.colors = VISUALIZATION_CONFIG['colors']
    
    def draw_active_ball(self, frame: np.ndarray, track: Dict, 
                        velocity: float, predictions: Dict[int, np.ndarray]) -> np.ndarray:
        """
        Draw active ball with tracking information.
        
        Args:
            frame: Input frame
            track: Track information
            velocity: Ball velocity
            predictions: Predicted positions
            
        Returns:
            np.ndarray: Frame with active ball visualization
        """
        track_id = track['track_id']
        center = track['center']
        center_x, center_y = int(center[0]), int(center[1])
        
        # Draw red dot at center of ball
        cv2.circle(frame, (center_x, center_y), 5, self.colors['active_ball_dot'], -1)
        
        # Draw label
        label = f"ID {track_id} | ACTION | v = {velocity:.1f}"
        cv2.putText(frame, label, (center_x + 10, center_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['label_text'], 2)
        
        # Draw predicted position
        if track_id in predictions:
            pred_x, pred_y = predictions[track_id]
            cv2.circle(frame, (int(pred_x), int(pred_y)), 5, 
                      self.colors['prediction_dot'], -1)
        
        return frame
    
    def draw_stationary_ball(self, frame: np.ndarray, track: Dict, 
                           velocity: float) -> np.ndarray:
        """
        Draw stationary ball with tracking information.
        
        Args:
            frame: Input frame
            track: Track information
            velocity: Ball velocity
            
        Returns:
            np.ndarray: Frame with stationary ball visualization
        """
        track_id = track['track_id']
        bbox = track['bbox']
        center = track['center']
        center_x, center_y = int(center[0]), int(center[1])
        
        # Draw bounding box (green for stationary)
        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), 
                     (int(bbox[2]), int(bbox[3])), 
                     self.colors['stationary_ball_box'], 2)
        
        # Draw red dot at center of ball
        cv2.circle(frame, (center_x, center_y), 5, self.colors['active_ball_dot'], -1)
        
        # Draw label
        label = f"ID {track_id} | STATIONARY | v = {velocity:.1f}"
        cv2.putText(frame, label, (int(bbox[0]), int(bbox[1]) - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['label_text'], 2)
        
        return frame
    
    def draw_pose(self, frame: np.ndarray, pose_results, 
                  foot_position: Optional[Tuple[int, int]]) -> np.ndarray:
        """
        Draw pose landmarks and foot position.
        
        Args:
            frame: Input frame
            pose_results: MediaPipe pose detection results
            foot_position: Detected foot position
            
        Returns:
            np.ndarray: Frame with pose visualization
        """
        if pose_results.pose_landmarks is None:
            return frame
        
        height, width = frame.shape[:2]
        
        # Custom connections
        custom_connections = [
            (pose_results.pose_landmarks.landmark[0], pose_results.pose_landmarks.landmark[11]),  # Nose to left shoulder
            (pose_results.pose_landmarks.landmark[0], pose_results.pose_landmarks.landmark[12]),  # Nose to right shoulder
            (pose_results.pose_landmarks.landmark[11], pose_results.pose_landmarks.landmark[13]), # Left shoulder to left wrist
            (pose_results.pose_landmarks.landmark[12], pose_results.pose_landmarks.landmark[14]), # Right shoulder to right wrist
            (pose_results.pose_landmarks.landmark[11], pose_results.pose_landmarks.landmark[23]), # Left shoulder to left knee
            (pose_results.pose_landmarks.landmark[12], pose_results.pose_landmarks.landmark[24]), # Right shoulder to right knee
            (pose_results.pose_landmarks.landmark[23], pose_results.pose_landmarks.landmark[25]), # Left knee to left ankle
            (pose_results.pose_landmarks.landmark[24], pose_results.pose_landmarks.landmark[26])  # Right knee to right ankle
        ]
        
        # Draw landmarks
        for landmark in pose_results.pose_landmarks.landmark:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), 3, self.colors['pose_landmarks'], -1)
        
        # Draw custom connections
        for connection in custom_connections:
            start_landmark, end_landmark = connection
            start_x = int(start_landmark.x * width)
            start_y = int(start_landmark.y * height)
            end_x = int(end_landmark.x * width)
            end_y = int(end_landmark.y * height)
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), 
                    self.colors['pose_connections'], 2)
        
        # Draw foot position if available
        if foot_position is not None:
            foot_x, foot_y = foot_position
            cv2.circle(frame, (foot_x, foot_y), 8, self.colors['foot_marker'], 2)
            
            # Add foot label
            cv2.putText(frame, "Foot", (foot_x + 10, foot_y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['foot_marker'], 2)
        
        return frame
    
    def draw_tracking_info(self, frame: np.ndarray, 
                          active_tracks: List[Dict], 
                          stationary_tracks: List[Dict],
                          total_detections: int) -> np.ndarray:
        """
        Draw tracking statistics on frame.
        
        Args:
            frame: Input frame
            active_tracks: List of active ball tracks
            stationary_tracks: List of stationary ball tracks
            total_detections: Total number of detections
            
        Returns:
            np.ndarray: Frame with tracking information
        """
        # Draw statistics in top-left corner
        stats = [
            f"Active Balls: {len(active_tracks)}",
            f"Stationary Balls: {len(stationary_tracks)}",
            f"Total Detections: {total_detections}"
        ]
        
        y_offset = 30
        for stat in stats:
            cv2.putText(frame, stat, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        return frame
    
    def draw_ball_trajectory(self, frame: np.ndarray, track_history: List, 
                           track_id: int, color: Tuple[int, int, int]) -> np.ndarray:
        """
        Draw ball trajectory path.
        
        Args:
            frame: Input frame
            track_history: Track position history
            track_id: Track identifier
            color: Trajectory color
            
        Returns:
            np.ndarray: Frame with trajectory visualization
        """
        if len(track_history) < 2:
            return frame
        
        # Draw trajectory line
        points = []
        for pos in track_history:
            points.append((int(pos[0]), int(pos[1])))
        
        if len(points) >= 2:
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], color, 2)
        
        return frame
