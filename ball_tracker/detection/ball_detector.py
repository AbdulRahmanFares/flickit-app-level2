"""
Ball detection implementation using YOLO models.

This module handles ball detection using YOLO models with CLAHE enhancement
for improved detection accuracy in various lighting conditions.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple
from ultralytics import YOLO


class BallDetector:
    """
    Ball detection using YOLO models with CLAHE enhancement.
    
    Implements ball detection with:
    - YOLO model for object detection
    - CLAHE (Contrast Limited Adaptive Histogram Equalization) for image enhancement
    - Ball class filtering for sports-related objects
    """
    
    def __init__(self, 
                 model_name: str = 'yolo11n.pt',
                 conf_threshold: float = 0.5,
                 ball_classes: List[str] = None):
        """
        Initialize the ball detector.
        
        Args:
            model_name: YOLO model name or path
            conf_threshold: Confidence threshold for detections
            ball_classes: List of ball-related class names to detect
        """
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.ball_classes = ball_classes or ['sports ball', 'soccer ball', 'football', 'ball']
        self.model = None
        self.clahe = None
        
    def load_model(self):
        """Load the YOLO model."""
        try:
            print(f"Loading YOLO model: {self.model_name}")
            self.model = YOLO(self.model_name)
            print("YOLO model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def setup_clahe(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        """
        Setup CLAHE for image enhancement.
        
        Args:
            clip_limit: CLAHE contrast limiting threshold
            tile_grid_size: CLAHE grid size
        """
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    def enhance_image(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance image using CLAHE.
        
        Args:
            frame: Input frame
            
        Returns:
            np.ndarray: Enhanced frame
        """
        if self.clahe is None:
            return frame
            
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        enhanced_frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return enhanced_frame
    
    def detect_balls(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect balls in the given frame.
        
        Args:
            frame: Input frame
            
        Returns:
            List[Dict]: List of ball detections
        """
        if self.model is None:
            self.load_model()
        
        # Enhance frame using CLAHE
        enhanced_frame = self.enhance_image(frame)
        
        # Run detection
        results = self.model(enhanced_frame, conf=self.conf_threshold)
        
        ball_detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    # Only detect balls (sports ball, soccer ball, etc.)
                    if any(ball_class in class_name.lower() for ball_class in self.ball_classes):
                        ball_detections.append({
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'confidence': float(confidence),
                            'class_id': class_id,
                            'class_name': class_name
                        })
        
        return ball_detections
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict], 
                       color: Tuple[int, int, int] = (0, 0, 0), 
                       thickness: int = 2) -> np.ndarray:
        """
        Draw detection bounding boxes on frame.
        
        Args:
            frame: Input frame
            detections: List of detections
            color: BGR color for bounding boxes
            thickness: Line thickness
            
        Returns:
            np.ndarray: Frame with drawn detections
        """
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame, 
                         (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), 
                         color, thickness)
            
            # Add label
            label = f"Ball: {confidence:.2f}"
            cv2.putText(frame, label, 
                       (int(bbox[0]), int(bbox[1]) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
        
        return frame
