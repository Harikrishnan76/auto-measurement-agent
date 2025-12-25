"""Multi-frame averaging and smoothing for stable landmark extraction.

Implements:
- Multi-frame capture (20-30 frames)
- Landmark averaging to remove jitter
- Moving average filter
- Kalman filter for smooth trajectories
- Stability scoring

This dramatically improves measurement consistency.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque


class FrameAverager:
    """Averages landmarks across multiple frames to remove noise."""
    
    def __init__(self, num_frames: int = 25):
        """Initialize frame averager.
        
        Args:
            num_frames: Number of frames to average (default 25)
        """
        self.num_frames = num_frames
        self.frame_buffer = deque(maxlen=num_frames)
    
    def add_frame(self, landmarks: List[Dict]) -> None:
        """Add a frame's landmarks to the buffer.
        
        Args:
            landmarks: 33 MediaPipe landmarks
        """
        self.frame_buffer.append(landmarks)
    
    def get_averaged_landmarks(self) -> Optional[List[Dict]]:
        """Compute averaged landmarks from all buffered frames.
        
        Returns:
            Averaged 33 landmarks, or None if insufficient frames
        """
        if len(self.frame_buffer) < 3:
            return None
        
        num_landmarks = 33
        averaged = []
        
        for i in range(num_landmarks):
            # Collect values for this landmark across all frames
            x_vals = []
            y_vals = []
            z_vals = []
            vis_vals = []
            x_px_vals = []
            y_px_vals = []
            
            for frame in self.frame_buffer:
                if i < len(frame):
                    lm = frame[i]
                    x_vals.append(lm.get("x", 0))
                    y_vals.append(lm.get("y", 0))
                    z_vals.append(lm.get("z", 0))
                    vis_vals.append(lm.get("visibility", 0))
                    x_px_vals.append(lm.get("x_px", 0))
                    y_px_vals.append(lm.get("y_px", 0))
            
            if not x_vals:
                # No data for this landmark
                averaged.append({
                    "index": i,
                    "x": 0, "y": 0, "z": 0,
                    "visibility": 0,
                    "x_px": 0, "y_px": 0
                })
                continue
            
            # Average the values
            avg_landmark = {
                "index": i,
                "x": float(np.mean(x_vals)),
                "y": float(np.mean(y_vals)),
                "z": float(np.mean(z_vals)),
                "visibility": float(np.mean(vis_vals)),
                "x_px": float(np.mean(x_px_vals)),
                "y_px": float(np.mean(y_px_vals)),
            }
            
            averaged.append(avg_landmark)
        
        return averaged
    
    def get_stability_scores(self) -> Dict[int, Dict]:
        """Calculate stability score for each landmark.
        
        Returns:
            Dict mapping landmark index to stability metrics
        """
        if len(self.frame_buffer) < 3:
            return {}
        
        num_landmarks = 33
        stability = {}
        
        for i in range(num_landmarks):
            x_px_vals = []
            y_px_vals = []
            
            for frame in self.frame_buffer:
                if i < len(frame):
                    lm = frame[i]
                    x_px_vals.append(lm.get("x_px", 0))
                    y_px_vals.append(lm.get("y_px", 0))
            
            if not x_px_vals:
                stability[i] = {"stability": 0.0, "std_dev": 0.0, "jitter": 0.0}
                continue
            
            # Calculate standard deviation (jitter measure)
            std_x = float(np.std(x_px_vals))
            std_y = float(np.std(y_px_vals))
            total_jitter = np.sqrt(std_x**2 + std_y**2)
            
            # Stability score: inverse of jitter (normalized)
            # Lower jitter = higher stability
            stability_score = max(0.0, 1.0 - (total_jitter / 50.0))  # 50px jitter = 0 stability
            
            stability[i] = {
                "stability": float(stability_score),
                "std_dev": float(total_jitter),
                "jitter": float(total_jitter),
                "samples": len(x_px_vals)
            }
        
        return stability
    
    def is_ready(self) -> bool:
        """Check if enough frames have been collected.
        
        Returns:
            True if ready to average
        """
        return len(self.frame_buffer) >= min(10, self.num_frames // 2)
    
    def clear(self) -> None:
        """Clear the frame buffer."""
        self.frame_buffer.clear()


class MovingAverageFilter:
    """Apply exponential moving average filter to smooth landmark trajectories."""
    
    def __init__(self, alpha: float = 0.3):
        """Initialize moving average filter.
        
        Args:
            alpha: Smoothing factor (0-1). Lower = smoother but more lag.
        """
        self.alpha = alpha
        self.previous = None
    
    def filter(self, landmarks: List[Dict]) -> List[Dict]:
        """Apply moving average filter to landmarks.
        
        Args:
            landmarks: Current frame landmarks
            
        Returns:
            Smoothed landmarks
        """
        if self.previous is None:
            # First frame - no smoothing
            self.previous = landmarks
            return landmarks
        
        smoothed = []
        
        for i, lm in enumerate(landmarks):
            if i < len(self.previous):
                prev_lm = self.previous[i]
                
                # Exponential moving average: smoothed = α × current + (1-α) × previous
                smoothed_lm = {
                    "index": i,
                    "x": self.alpha * lm.get("x", 0) + (1 - self.alpha) * prev_lm.get("x", 0),
                    "y": self.alpha * lm.get("y", 0) + (1 - self.alpha) * prev_lm.get("y", 0),
                    "z": self.alpha * lm.get("z", 0) + (1 - self.alpha) * prev_lm.get("z", 0),
                    "visibility": self.alpha * lm.get("visibility", 0) + (1 - self.alpha) * prev_lm.get("visibility", 0),
                    "x_px": self.alpha * lm.get("x_px", 0) + (1 - self.alpha) * prev_lm.get("x_px", 0),
                    "y_px": self.alpha * lm.get("y_px", 0) + (1 - self.alpha) * prev_lm.get("y_px", 0),
                }
                
                smoothed.append(smoothed_lm)
            else:
                smoothed.append(lm)
        
        self.previous = smoothed
        return smoothed
    
    def reset(self) -> None:
        """Reset the filter state."""
        self.previous = None


class KalmanFilter1D:
    """Simple 1D Kalman filter for landmark coordinate smoothing."""
    
    def __init__(self, process_variance: float = 1e-5, measurement_variance: float = 1e-2):
        """Initialize Kalman filter.
        
        Args:
            process_variance: Process noise (how much state changes)
            measurement_variance: Measurement noise (sensor accuracy)
        """
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.estimate = None
        self.estimate_error = 1.0
    
    def update(self, measurement: float) -> float:
        """Update filter with new measurement.
        
        Args:
            measurement: New observed value
            
        Returns:
            Filtered estimate
        """
        if self.estimate is None:
            # Initialize
            self.estimate = measurement
            return measurement
        
        # Prediction step
        prediction = self.estimate
        prediction_error = self.estimate_error + self.process_variance
        
        # Update step
        kalman_gain = prediction_error / (prediction_error + self.measurement_variance)
        self.estimate = prediction + kalman_gain * (measurement - prediction)
        self.estimate_error = (1 - kalman_gain) * prediction_error
        
        return self.estimate


class KalmanLandmarkFilter:
    """Kalman filter for all landmark coordinates."""
    
    def __init__(self):
        """Initialize Kalman filters for 33 landmarks × (x, y) coordinates."""
        self.filters = {}
        for i in range(33):
            self.filters[i] = {
                "x_px": KalmanFilter1D(),
                "y_px": KalmanFilter1D(),
                "x": KalmanFilter1D(),
                "y": KalmanFilter1D(),
                "z": KalmanFilter1D(),
            }
    
    def filter(self, landmarks: List[Dict]) -> List[Dict]:
        """Apply Kalman filtering to all landmarks.
        
        Args:
            landmarks: Raw landmarks
            
        Returns:
            Filtered landmarks
        """
        filtered = []
        
        for i, lm in enumerate(landmarks):
            if i not in self.filters:
                filtered.append(lm)
                continue
            
            # Filter each coordinate
            filtered_lm = {
                "index": i,
                "x": self.filters[i]["x"].update(lm.get("x", 0)),
                "y": self.filters[i]["y"].update(lm.get("y", 0)),
                "z": self.filters[i]["z"].update(lm.get("z", 0)),
                "visibility": lm.get("visibility", 0),  # Don't filter visibility
                "x_px": self.filters[i]["x_px"].update(lm.get("x_px", 0)),
                "y_px": self.filters[i]["y_px"].update(lm.get("y_px", 0)),
            }
            
            filtered.append(filtered_lm)
        
        return filtered
    
    def reset(self) -> None:
        """Reset all filters."""
        for i in range(33):
            self.filters[i] = {
                "x_px": KalmanFilter1D(),
                "y_px": KalmanFilter1D(),
                "x": KalmanFilter1D(),
                "y": KalmanFilter1D(),
                "z": KalmanFilter1D(),
            }


class MultiFrameProcessor:
    """Complete multi-frame processing pipeline."""
    
    def __init__(self, num_frames: int = 25, use_kalman: bool = True):
        """Initialize multi-frame processor.
        
        Args:
            num_frames: Number of frames to average
            use_kalman: Whether to apply Kalman filtering
        """
        self.averager = FrameAverager(num_frames)
        self.kalman_filter = KalmanLandmarkFilter() if use_kalman else None
        self.moving_avg_filter = MovingAverageFilter(alpha=0.4)
    
    def process_frame(self, landmarks: List[Dict]) -> Optional[List[Dict]]:
        """Process a single frame and return smoothed result.
        
        Args:
            landmarks: Raw landmarks from this frame
            
        Returns:
            Processed landmarks (None if not ready)
        """
        # Add to frame buffer
        self.averager.add_frame(landmarks)
        
        # Check if ready
        if not self.averager.is_ready():
            return None
        
        # Get averaged landmarks
        averaged = self.averager.get_averaged_landmarks()
        
        if averaged is None:
            return None
        
        # Apply Kalman filter if enabled
        if self.kalman_filter:
            averaged = self.kalman_filter.filter(averaged)
        
        # Apply moving average for extra smoothness
        smoothed = self.moving_avg_filter.filter(averaged)
        
        return smoothed
    
    def get_stability_report(self) -> Dict:
        """Get stability report from frame averaging.
        
        Returns:
            Stability metrics for all landmarks
        """
        stability = self.averager.get_stability_scores()
        
        if not stability:
            return {"overall_stability": 0.0, "ready": False}
        
        # Calculate overall stability
        stabilities = [s["stability"] for s in stability.values() if "stability" in s]
        overall = float(np.mean(stabilities)) if stabilities else 0.0
        
        return {
            "overall_stability": overall,
            "per_landmark": stability,
            "ready": self.averager.is_ready(),
            "frames_collected": len(self.averager.frame_buffer),
            "quality": (
                "excellent" if overall >= 0.85 else
                "good" if overall >= 0.70 else
                "acceptable" if overall >= 0.55 else
                "poor"
            )
        }
    
    def reset(self) -> None:
        """Reset all processors."""
        self.averager.clear()
        if self.kalman_filter:
            self.kalman_filter.reset()
        self.moving_avg_filter.reset()
