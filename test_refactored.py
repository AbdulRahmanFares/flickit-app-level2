#!/usr/bin/env python3
"""
Test script for the refactored ball tracking system.

This script tests the modular components to ensure they work correctly
after the refactoring process.
"""

import sys
import os
import numpy as np
import cv2

# Import from ball_tracker package
from ball_tracker.core.kalman_filter import KalmanFilter
from ball_tracker.core.ball_tracker import BallTracker
from ball_tracker.detection.ball_detector import BallDetector
from ball_tracker.detection.pose_detector import PoseDetector
from ball_tracker.visualization.visualizer import Visualizer


def test_kalman_filter():
    """Test Kalman filter functionality."""
    print("Testing Kalman Filter...")
    
    kf = KalmanFilter()
    
    # Test prediction
    predicted = kf.predict()
    assert len(predicted) == 2, "Prediction should return 2D position"
    
    # Test update
    measurement = np.array([100.0, 200.0])
    updated = kf.update(measurement)
    assert len(updated) == 2, "Update should return 2D position"
    
    print("✓ Kalman Filter test passed")


def test_ball_tracker():
    """Test ball tracker functionality."""
    print("Testing Ball Tracker...")
    
    tracker = BallTracker()
    
    # Test color generation
    color1 = tracker.get_color(1)
    color2 = tracker.get_color(2)
    assert color1 != color2, "Different track IDs should have different colors"
    
    # Test track update
    detections = [{
        'bbox': [100, 100, 150, 150],
        'confidence': 0.8,
        'class_id': 0,
        'class_name': 'sports ball'
    }]
    
    tracks = tracker.update_tracks(detections, 1)
    assert len(tracks) == 1, "Should create one track"
    assert tracks[0]['track_id'] == 1, "First track should have ID 1"
    
    print("✓ Ball Tracker test passed")


def test_ball_detector():
    """Test ball detector functionality."""
    print("Testing Ball Detector...")
    
    detector = BallDetector()
    
    # Test CLAHE setup
    detector.setup_clahe(2.0, (8, 8))
    assert detector.clahe is not None, "CLAHE should be initialized"
    
    # Test image enhancement
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    enhanced = detector.enhance_image(test_frame)
    assert enhanced.shape == test_frame.shape, "Enhanced image should have same shape"
    
    print("✓ Ball Detector test passed")


def test_pose_detector():
    """Test pose detector functionality."""
    print("Testing Pose Detector...")
    
    detector = PoseDetector()
    
    # Test pose detection on random frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    pose_results = detector.detect_pose(test_frame)
    
    # Test foot position extraction
    foot_pos = detector.get_foot_position(pose_results, 640, 480)
    # foot_pos might be None if no pose detected, which is expected
    
    print("✓ Pose Detector test passed")


def test_visualizer():
    """Test visualizer functionality."""
    print("Testing Visualizer...")
    
    visualizer = Visualizer()
    
    # Test color definitions
    assert 'active_ball_dot' in visualizer.colors, "Should have active ball dot color"
    assert 'stationary_ball_box' in visualizer.colors, "Should have stationary ball box color"
    
    # Test drawing functions
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_track = {
        'track_id': 1,
        'bbox': [100, 100, 150, 150],
        'confidence': 0.8,
        'center': [125, 125]
    }
    
    # Test active ball drawing
    result_frame = visualizer.draw_active_ball(test_frame, test_track, 10.5, {})
    assert result_frame.shape == test_frame.shape, "Drawing should preserve frame shape"
    
    print("✓ Visualizer test passed")


def test_integration():
    """Test integration of components."""
    print("Testing Component Integration...")
    
    # Create components
    tracker = BallTracker()
    detector = BallDetector()
    pose_detector = PoseDetector()
    visualizer = Visualizer()
    
    # Test workflow
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Simulate detection
    detections = [{
        'bbox': [100, 100, 150, 150],
        'confidence': 0.8,
        'class_id': 0,
        'class_name': 'sports ball'
    }]
    
    # Update tracks
    tracks = tracker.update_tracks(detections, 1)
    
    # Get predictions
    predictions = tracker.predict_next_positions()
    
    # Draw results
    for track in tracks:
        velocity = tracker.get_ball_velocity(track['track_id'])
        test_frame = visualizer.draw_active_ball(test_frame, track, velocity, predictions)
    
    print("✓ Integration test passed")


def main():
    """Run all tests."""
    print("Running refactored code tests...")
    print("=" * 50)
    
    try:
        test_kalman_filter()
        test_ball_tracker()
        test_ball_detector()
        test_pose_detector()
        test_visualizer()
        test_integration()
        
        print("=" * 50)
        print("✓ All tests passed! Refactored code is working correctly.")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
