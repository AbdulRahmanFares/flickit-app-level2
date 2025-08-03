"""
Pose detection implementation using MediaPipe.

This module handles human pose detection using MediaPipe for foot position
detection and ball interaction analysis.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, List


class PoseDetector:
    """
    Pose detection using MediaPipe for foot position detection.
    
    Implements pose detection with:
    - MediaPipe Pose for human pose estimation
    - Foot position detection for ball interaction analysis
    - Custom pose visualization
    """
    
    def __init__(self, 
                 static_image_mode: bool = False,
                 model_complexity: int = 1,
                 smooth_landmarks: bool = True,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the pose detector.
        
        Args:
            static_image_mode: Whether to use static image mode
            model_complexity: Model complexity (0, 1, or 2)
            smooth_landmarks: Whether to smooth landmarks
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=False,
            smooth_segmentation=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Define custom connections for pose visualization
        self.custom_connections = [
            (self.mp_pose.PoseLandmark.NOSE, self.mp_pose.PoseLandmark.LEFT_SHOULDER),
            (self.mp_pose.PoseLandmark.NOSE, self.mp_pose.PoseLandmark.RIGHT_SHOULDER),
            (self.mp_pose.PoseLandmark.LEFT_SHOULDER, self.mp_pose.PoseLandmark.LEFT_WRIST),
            (self.mp_pose.PoseLandmark.RIGHT_SHOULDER, self.mp_pose.PoseLandmark.RIGHT_WRIST),
            (self.mp_pose.PoseLandmark.LEFT_SHOULDER, self.mp_pose.PoseLandmark.LEFT_KNEE),
            (self.mp_pose.PoseLandmark.RIGHT_SHOULDER, self.mp_pose.PoseLandmark.RIGHT_KNEE),
            (self.mp_pose.PoseLandmark.LEFT_KNEE, self.mp_pose.PoseLandmark.LEFT_ANKLE),
            (self.mp_pose.PoseLandmark.RIGHT_KNEE, self.mp_pose.PoseLandmark.RIGHT_ANKLE)
        ]
    
    def detect_pose(self, frame: np.ndarray):
        """
        Detect pose in the given frame.
        
        Args:
            frame: Input frame
            
        Returns:
            MediaPipe pose results
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_results = self.pose.process(rgb_frame)
        return pose_results
    
    def get_foot_position(self, pose_results, frame_width: int, frame_height: int) -> Optional[Tuple[int, int]]:
        """
        Get foot position from pose detection results.
        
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
        right_foot = pose_results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_FOOT_INDEX]
        foot_x = int(right_foot.x * frame_width)
        foot_y = int(right_foot.y * frame_height)
        
        # Also get left foot as backup
        left_foot = pose_results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_FOOT_INDEX]
        left_foot_x = int(left_foot.x * frame_width)
        left_foot_y = int(left_foot.y * frame_height)
        
        # Use the foot that's lower in the frame (closer to ground)
        if foot_y > left_foot_y:
            return (foot_x, foot_y)
        else:
            return (left_foot_x, left_foot_y)
    
    def draw_pose(self, frame: np.ndarray, pose_results, 
                  landmark_color: Tuple[int, int, int] = (255, 0, 0),
                  connection_color: Tuple[int, int, int] = (0, 255, 255),
                  landmark_radius: int = 3,
                  connection_thickness: int = 2) -> np.ndarray:
        """
        Draw pose landmarks and connections on frame.
        
        Args:
            frame: Input frame
            pose_results: MediaPipe pose detection results
            landmark_color: BGR color for landmarks
            connection_color: BGR color for connections
            landmark_radius: Radius of landmark circles
            connection_thickness: Thickness of connection lines
            
        Returns:
            np.ndarray: Frame with drawn pose
        """
        if pose_results.pose_landmarks is None:
            return frame
        
        height, width = frame.shape[:2]
        
        # Draw landmarks
        for landmark in pose_results.pose_landmarks.landmark:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), landmark_radius, landmark_color, -1)
        
        # Draw custom connections
        for connection in self.custom_connections:
            start_landmark = pose_results.pose_landmarks.landmark[connection[0]]
            end_landmark = pose_results.pose_landmarks.landmark[connection[1]]
            
            start_x = int(start_landmark.x * width)
            start_y = int(start_landmark.y * height)
            end_x = int(end_landmark.x * width)
            end_y = int(end_landmark.y * height)
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), 
                    connection_color, connection_thickness)
        
        return frame
    
    def draw_foot_position(self, frame: np.ndarray, foot_position: Optional[Tuple[int, int]], 
                          color: Tuple[int, int, int] = (0, 0, 255),
                          radius: int = 8,
                          thickness: int = 2) -> np.ndarray:
        """
        Draw foot position on frame.
        
        Args:
            frame: Input frame
            foot_position: Foot position (x, y)
            color: BGR color for foot marker
            radius: Radius of foot marker
            thickness: Thickness of foot marker
            
        Returns:
            np.ndarray: Frame with drawn foot position
        """
        if foot_position is not None:
            foot_x, foot_y = foot_position
            cv2.circle(frame, (foot_x, foot_y), radius, color, thickness)
            
            # Add label
            label = "Foot"
            cv2.putText(frame, label, (foot_x + 10, foot_y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def close(self):
        """Close the pose detector and release resources."""
        if self.pose:
            self.pose.close()
