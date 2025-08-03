#!/usr/bin/env python3
"""
Main application entry point for ball tracking and analysis.

This script provides the main interface for processing videos with ball tracking,
pose detection, and analysis capabilities.
"""

import os
import sys
from ball_tracker.processing.video_processor import VideoProcessor


def main():
    """Main application function."""
    # File paths
    video_file = "test.mp4"
    output_video = "output.mp4"
    
    # Check if input files exist
    if not os.path.exists(video_file):
        print(f"Error: Video file '{video_file}' not found!")
        print("Please make sure test.mp4 is in the current directory.")
        return
    
    try:
        # Initialize video processor with default parameters
        processor = VideoProcessor(
            conf_threshold=0.5,      # Confidence threshold for detections
            frame_interval=1,        # Process every frame
            clip_limit=2.0,          # CLAHE contrast limit
            tile_grid_size=(8, 8)    # CLAHE grid size
        )
        
        # Process video end-to-end
        stats = processor.process_video(
            video_path=video_file,
            output_video_path=output_video
        )
        
        # Print final statistics
        print("\n" + "="*50)
        print("PROCESSING SUMMARY")
        print("="*50)
        print(f"Input video: {video_file}")
        print(f"Output video: {output_video}")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Processed frames: {stats['processed_frames']}")
        print(f"Total detections: {stats['total_detections']}")
        print(f"Total tracks: {stats['total_tracks']}")
        print("="*50)
        
    except Exception as e:
        print(f"Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
