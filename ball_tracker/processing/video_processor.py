"""
Video processing implementation for ball tracking and analysis.

This module handles video processing pipeline including frame extraction,
detection, tracking, and output video generation.
"""

import cv2
import os
import numpy as np
from typing import List, Dict, Optional, Tuple
from ..core.ball_tracker import BallTracker
from ..detection.ball_detector import BallDetector
from ..detection.pose_detector import PoseDetector
from ..visualization.visualizer import Visualizer


class VideoProcessor:
    """
    Video processor for ball tracking and analysis.
    
    Implements end-to-end video processing with:
    - Ball detection using YOLO
    - Pose detection using MediaPipe
    - Ball tracking with ID consistency
    - Visualization and output generation
    """
    
    def __init__(self, 
                 conf_threshold: float = 0.5,
                 frame_interval: int = 1,
                 clip_limit: float = 2.0,
                 tile_grid_size: Tuple[int, int] = (8, 8)):
        """
        Initialize the video processor.
        
        Args:
            conf_threshold: Confidence threshold for detections
            frame_interval: Process every Nth frame
            clip_limit: CLAHE contrast limiting threshold
            tile_grid_size: CLAHE grid size
        """
        self.conf_threshold = conf_threshold
        self.frame_interval = frame_interval
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        
        # Initialize components
        self.ball_detector = BallDetector(conf_threshold=conf_threshold)
        self.pose_detector = PoseDetector()
        self.ball_tracker = BallTracker()
        self.visualizer = Visualizer()
        
        # Processing statistics
        self.frame_count = 0
        self.processed_count = 0
        self.total_detections = 0
    
    def process_video(self, video_path: str, output_video_path: str) -> Dict:
        """
        Process video end-to-end with ball tracking and pose detection.
        
        Args:
            video_path: Path to input video file
            output_video_path: Path to save output video
            
        Returns:
            Dict: Processing statistics
        """
        # Check if input file exists
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file '{video_path}' not found!")
        
        # Load models
        self.ball_detector.load_model()
        self.ball_detector.setup_clahe(self.clip_limit, self.tile_grid_size)
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties:")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")
        print(f"  Resolution: {width}x{height}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        print(f"  Processing every {self.frame_interval} frame(s)")
        print(f"  Confidence threshold: {self.conf_threshold}")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output video file {output_video_path}")
        
        print("Starting video processing...")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Process frame if it matches the interval
                if self.frame_count % self.frame_interval == 0:
                    processed_frame = self._process_frame(frame, fps)
                    out.write(processed_frame)
                    self.processed_count += 1
                    
                    # Print progress every 100 frames
                    if self.processed_count % 100 == 0:
                        print(f"Processed {self.processed_count} frames, "
                              f"{self.total_detections} detections, "
                              f"{len(self.ball_tracker.track_history)} tracks...")
                else:
                    # For frames we skip, just write the original frame
                    out.write(frame)
                
                self.frame_count += 1
        
        finally:
            # Release resources
            cap.release()
            out.release()
            self.pose_detector.close()
        
        # Return processing statistics
        stats = {
            'total_frames': self.frame_count,
            'processed_frames': self.processed_count,
            'total_detections': self.total_detections,
            'total_tracks': len(self.ball_tracker.track_history),
            'output_path': output_video_path
        }
        
        print(f"\nVideo processing complete!")
        print(f"Total frames processed: {self.processed_count}")
        print(f"Total detections: {self.total_detections}")
        print(f"Total tracks: {len(self.ball_tracker.track_history)}")
        print(f"Output video saved: {output_video_path}")
        
        return stats
    
    def _process_frame(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """
        Process a single frame with detection, tracking, and visualization.
        
        Args:
            frame: Input frame
            fps: Frames per second
            
        Returns:
            np.ndarray: Processed frame with visualizations
        """
        # Step 1: Detect balls
        ball_detections = self.ball_detector.detect_balls(frame)
        
        # Step 2: Detect pose and foot position
        pose_results = self.pose_detector.detect_pose(frame)
        foot_position = self.pose_detector.get_foot_position(
            pose_results, frame.shape[1], frame.shape[0])
        
        # Step 3: Find active ball (ball near foot)
        active_ball = self.ball_tracker.find_active_ball(ball_detections, foot_position)
        
        # Step 4: Update tracks for all balls
        all_tracked_balls = self.ball_tracker.update_tracks(ball_detections, self.frame_count)
        
        # Step 5: Separate active and stationary balls
        active_tracked_balls, stationary_tracked_balls = self._separate_balls(
            all_tracked_balls, active_ball)
        
        # Step 6: Draw pose
        frame = self.pose_detector.draw_pose(frame, pose_results, foot_position)
        
        # Step 7: Draw active balls
        predictions = self.ball_tracker.predict_next_positions()
        for track in active_tracked_balls:
            track_id = track['track_id']
            velocity = self.ball_tracker.get_ball_velocity(track_id, fps)
            frame = self.visualizer.draw_active_ball(frame, track, velocity, predictions)
            self.total_detections += 1
        
        # Step 8: Draw stationary balls
        for track in stationary_tracked_balls:
            track_id = track['track_id']
            velocity = self.ball_tracker.get_ball_velocity(track_id, fps)
            frame = self.visualizer.draw_stationary_ball(frame, track, velocity)
            self.total_detections += 1
        
        # Step 9: Draw tracking information
        frame = self.visualizer.draw_tracking_info(
            frame, active_tracked_balls, stationary_tracked_balls, self.total_detections)
        
        return frame
    
    def _separate_balls(self, all_tracked_balls: List[Dict], 
                       active_ball: Optional[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Separate balls into active and stationary categories.
        
        Args:
            all_tracked_balls: All tracked balls
            active_ball: Active ball near foot
            
        Returns:
            Tuple[List[Dict], List[Dict]]: Active and stationary ball lists
        """
        active_tracked_balls = []
        stationary_tracked_balls = []
        
        for track in all_tracked_balls:
            # Check if this is the active ball (near foot)
            is_active = False
            if active_ball:
                active_bbox = active_ball['bbox']
                track_bbox = track['bbox']
                # Compare bounding boxes to identify active ball
                if (abs(active_bbox[0] - track_bbox[0]) < 5 and 
                    abs(active_bbox[1] - track_bbox[1]) < 5 and
                    abs(active_bbox[2] - track_bbox[2]) < 5 and
                    abs(active_bbox[3] - track_bbox[3]) < 5):
                    is_active = True
            
            if is_active:
                active_tracked_balls.append(track)
            else:
                stationary_tracked_balls.append(track)
        
        return active_tracked_balls, stationary_tracked_balls
    
    def process_single_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process a single frame for testing purposes.
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple[np.ndarray, List[Dict]]: Processed frame and detections
        """
        # Load model if not already loaded
        if self.ball_detector.model is None:
            self.ball_detector.load_model()
            self.ball_detector.setup_clahe(self.clip_limit, self.tile_grid_size)
        
        # Detect balls
        detections = self.ball_detector.detect_balls(frame)
        
        # Draw detections
        frame = self.ball_detector.draw_detections(frame, detections)
        
        return frame, detections
