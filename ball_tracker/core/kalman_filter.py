"""
Kalman Filter implementation for ball position prediction.

This module implements a Kalman Filter for tracking ball positions
and predicting future positions based on current state and measurements.
"""

import numpy as np
from typing import Tuple


class KalmanFilter:
    """
    Kalman Filter for ball position prediction.
    
    Implements a 4-state Kalman filter with position (x, y) and velocity (vx, vy).
    Used for predicting ball positions and smoothing tracking data.
    """
    
    def __init__(self):
        """Initialize the Kalman Filter with default parameters."""
        # State: [x, y, vx, vy] (position and velocity)
        self.state = np.array([0, 0, 0, 0], dtype=np.float32)
        
        # State transition matrix
        self.F = np.array([
            [1, 0, 1, 0],  # x = x + vx
            [0, 1, 0, 1],  # y = y + vy
            [0, 0, 1, 0],  # vx = vx
            [0, 0, 0, 1]   # vy = vy
        ], dtype=np.float32)
        
        # Measurement matrix (we only observe position)
        self.H = np.array([
            [1, 0, 0, 0],  # x
            [0, 1, 0, 0]   # y
        ], dtype=np.float32)
        
        # Process noise covariance
        self.Q = np.eye(4, dtype=np.float32) * 0.1
        
        # Measurement noise covariance
        self.R = np.eye(2, dtype=np.float32) * 1.0
        
        # Initial state covariance
        self.P = np.eye(4, dtype=np.float32) * 1000
    
    def predict(self) -> np.ndarray:
        """
        Predict next state based on current state and motion model.
        
        Returns:
            np.ndarray: Predicted position [x, y]
        """
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state[:2]  # Return predicted position
    
    def update(self, measurement: np.ndarray) -> np.ndarray:
        """
        Update state with new measurement.
        
        Args:
            measurement: New position measurement [x, y]
            
        Returns:
            np.ndarray: Updated position [x, y]
        """
        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        y = measurement - self.H @ self.state
        self.state = self.state + K @ y
        
        # Update covariance
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P
        
        return self.state[:2]
    
    def reset(self):
        """Reset the filter to initial state."""
        self.state = np.array([0, 0, 0, 0], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 1000
