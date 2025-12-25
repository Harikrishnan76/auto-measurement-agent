"""Image quality and pose validation module.

Implements enterprise-grade validation:
- Lighting and brightness checks
- Background complexity detection
- Posture validation (standing straight, arms position)
- Landmark visibility thresholds
- Image quality scoring

This ensures only high-quality captures proceed to measurement extraction.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional


class ImageQualityValidator:
    """Validates image quality for measurement accuracy."""
    
    # Quality thresholds
    MIN_BRIGHTNESS = 80  # Out of 255
    MAX_BRIGHTNESS = 240
    MIN_CONTRAST = 30
    MAX_BACKGROUND_COMPLEXITY = 50  # Edge density threshold
    
    @staticmethod
    def check_brightness(image_bgr: np.ndarray) -> Dict:
        """Check if image has adequate lighting.
        
        Args:
            image_bgr: OpenCV BGR image
            
        Returns:
            Dict with brightness score and pass/fail status
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        passed = ImageQualityValidator.MIN_BRIGHTNESS <= avg_brightness <= ImageQualityValidator.MAX_BRIGHTNESS
        
        return {
            "brightness": float(avg_brightness),
            "passed": bool(passed),
            "message": "Good lighting" if passed else (
                "Too dark - increase lighting" if avg_brightness < ImageQualityValidator.MIN_BRIGHTNESS
                else "Too bright - reduce lighting"
            ),
            "score": min(1.0, avg_brightness / 180.0) if passed else 0.5
        }
    
    @staticmethod
    def check_contrast(image_bgr: np.ndarray) -> Dict:
        """Check image contrast quality.
        
        Args:
            image_bgr: OpenCV BGR image
            
        Returns:
            Dict with contrast score and status
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        contrast = np.std(gray)
        
        passed = contrast >= ImageQualityValidator.MIN_CONTRAST
        
        return {
            "contrast": float(contrast),
            "passed": bool(passed),
            "message": "Good contrast" if passed else "Low contrast - check subject/background difference",
            "score": min(1.0, contrast / 80.0) if passed else 0.6
        }
    
    @staticmethod
    def check_background_complexity(image_bgr: np.ndarray) -> Dict:
        """Detect busy/complex background (should be plain).
        
        Args:
            image_bgr: OpenCV BGR image
            
        Returns:
            Dict with background complexity score
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Edge detection to measure background complexity
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size * 100
        
        passed = edge_density < ImageQualityValidator.MAX_BACKGROUND_COMPLEXITY
        
        return {
            "edge_density": float(edge_density),
            "passed": bool(passed),
            "message": "Plain background" if passed else "Background too busy - use plain wall",
            "score": max(0.3, 1.0 - (edge_density / 100.0))
        }
    
    @staticmethod
    def assess_overall_quality(image_bgr: np.ndarray) -> Dict:
        """Comprehensive image quality assessment.
        
        Args:
            image_bgr: OpenCV BGR image
            
        Returns:
            Complete quality report with overall score
        """
        brightness_check = ImageQualityValidator.check_brightness(image_bgr)
        contrast_check = ImageQualityValidator.check_contrast(image_bgr)
        background_check = ImageQualityValidator.check_background_complexity(image_bgr)
        
        # Overall score: weighted average
        overall_score = (
            brightness_check["score"] * 0.4 +
            contrast_check["score"] * 0.3 +
            background_check["score"] * 0.3
        )
        
        all_passed = (
            brightness_check["passed"] and
            contrast_check["passed"] and
            background_check["passed"]
        )
        
        return {
            "brightness": brightness_check,
            "contrast": contrast_check,
            "background": background_check,
            "overall_score": float(overall_score),
            "passed": bool(all_passed),
            "quality_level": (
                "excellent" if overall_score >= 0.85 else
                "good" if overall_score >= 0.70 else
                "acceptable" if overall_score >= 0.55 else
                "poor"
            )
        }


class PostureValidator:
    """Validates proper standing posture for accurate measurements."""
    
    # Posture thresholds
    MAX_SHOULDER_TILT_DEGREES = 10  # Shoulders should be level
    MIN_ARM_SEPARATION_RATIO = 0.15  # Arms away from body (% of shoulder width)
    MAX_LEAN_ANGLE_DEGREES = 15  # Forward/backward lean
    MIN_LANDMARK_VISIBILITY = 0.70  # Minimum visibility for key landmarks
    OPTIMAL_LANDMARK_VISIBILITY = 0.85  # Target visibility
    
    @staticmethod
    def check_shoulder_level(landmarks: List[Dict]) -> Dict:
        """Check if shoulders are level (not tilted).
        
        Args:
            landmarks: 33 MediaPipe landmarks
            
        Returns:
            Shoulder tilt validation result
        """
        if len(landmarks) < 33:
            return {"passed": False, "message": "Insufficient landmarks", "tilt_angle": 0.0}
        
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        
        # Calculate angle
        dy = left_shoulder.get("y_px", 0) - right_shoulder.get("y_px", 0)
        dx = left_shoulder.get("x_px", 0) - right_shoulder.get("x_px", 0)
        
        if dx == 0:
            tilt_angle = 0.0
        else:
            tilt_angle = abs(np.degrees(np.arctan(dy / dx)))
        
        passed = tilt_angle <= PostureValidator.MAX_SHOULDER_TILT_DEGREES
        
        return {
            "tilt_angle": float(tilt_angle),
            "passed": bool(passed),
            "message": "Shoulders level" if passed else f"Shoulders tilted {tilt_angle:.1f}° - stand straight",
            "score": max(0.0, 1.0 - (tilt_angle / 30.0))
        }
    
    @staticmethod
    def check_arm_position(landmarks: List[Dict]) -> Dict:
        """Check if arms are slightly away from body.
        
        Args:
            landmarks: 33 MediaPipe landmarks
            
        Returns:
            Arm position validation result
        """
        if len(landmarks) < 33:
            return {"passed": False, "message": "Insufficient landmarks"}
        
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_elbow = landmarks[13]
        right_elbow = landmarks[14]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        # Shoulder width
        shoulder_width = abs(left_shoulder.get("x_px", 0) - right_shoulder.get("x_px", 0))
        
        # Average arm separation from body centerline
        body_center_x = (left_hip.get("x_px", 0) + right_hip.get("x_px", 0)) / 2
        
        left_arm_sep = abs(left_elbow.get("x_px", 0) - body_center_x)
        right_arm_sep = abs(right_elbow.get("x_px", 0) - body_center_x)
        avg_separation = (left_arm_sep + right_arm_sep) / 2
        
        separation_ratio = avg_separation / shoulder_width if shoulder_width > 0 else 0
        
        passed = separation_ratio >= PostureValidator.MIN_ARM_SEPARATION_RATIO
        
        return {
            "separation_ratio": float(separation_ratio),
            "passed": bool(passed),
            "message": "Arms properly positioned" if passed else "Arms too close to body - spread slightly",
            "score": min(1.0, separation_ratio / 0.3)
        }
    
    @staticmethod
    def check_standing_straight(landmarks: List[Dict]) -> Dict:
        """Check if person is standing straight (not leaning).
        
        Args:
            landmarks: 33 MediaPipe landmarks
            
        Returns:
            Standing posture validation
        """
        if len(landmarks) < 33:
            return {"passed": False, "message": "Insufficient landmarks"}
        
        nose = landmarks[0]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_ankle = landmarks[27]
        right_ankle = landmarks[28]
        
        # Calculate lean angle
        hip_center_x = (left_hip.get("x_px", 0) + right_hip.get("x_px", 0)) / 2
        ankle_center_x = (left_ankle.get("x_px", 0) + right_ankle.get("x_px", 0)) / 2
        
        hip_center_y = (left_hip.get("y_px", 0) + right_hip.get("y_px", 0)) / 2
        ankle_center_y = (left_ankle.get("y_px", 0) + right_ankle.get("y_px", 0)) / 2
        
        dx = nose.get("x_px", 0) - ankle_center_x
        dy = hip_center_y - ankle_center_y
        
        if dy == 0:
            lean_angle = 0.0
        else:
            lean_angle = abs(np.degrees(np.arctan(dx / dy)))
        
        passed = lean_angle <= PostureValidator.MAX_LEAN_ANGLE_DEGREES
        
        return {
            "lean_angle": float(lean_angle),
            "passed": bool(passed),
            "message": "Standing straight" if passed else f"Leaning {lean_angle:.1f}° - stand straight",
            "score": max(0.0, 1.0 - (lean_angle / 30.0))
        }
    
    @staticmethod
    def check_landmark_visibility(landmarks: List[Dict], key_indices: Optional[List[int]] = None) -> Dict:
        """Check visibility of key landmarks.
        
        Args:
            landmarks: 33 MediaPipe landmarks
            key_indices: Landmark indices to check (None = check all critical ones)
            
        Returns:
            Visibility check result
        """
        if key_indices is None:
            # Critical landmarks for body measurement
            key_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
        
        visibilities = []
        for idx in key_indices:
            if idx < len(landmarks):
                vis = landmarks[idx].get("visibility", 0.0)
                visibilities.append(vis)
        
        if not visibilities:
            return {"passed": False, "message": "No landmarks detected", "avg_visibility": 0.0}
        
        avg_visibility = float(np.mean(visibilities))
        min_visibility = float(np.min(visibilities))
        
        passed = avg_visibility >= PostureValidator.MIN_LANDMARK_VISIBILITY
        optimal = avg_visibility >= PostureValidator.OPTIMAL_LANDMARK_VISIBILITY
        
        return {
            "avg_visibility": avg_visibility,
            "min_visibility": min_visibility,
            "passed": bool(passed),
            "optimal": bool(optimal),
            "message": (
                "Excellent visibility" if optimal else
                "Good visibility" if passed else
                f"Poor visibility ({avg_visibility:.2f}) - ensure full body visible"
            ),
            "score": avg_visibility
        }
    
    @staticmethod
    def validate_posture(landmarks: List[Dict]) -> Dict:
        """Comprehensive posture validation.
        
        Args:
            landmarks: 33 MediaPipe landmarks
            
        Returns:
            Complete posture validation report
        """
        shoulder_check = PostureValidator.check_shoulder_level(landmarks)
        arm_check = PostureValidator.check_arm_position(landmarks)
        standing_check = PostureValidator.check_standing_straight(landmarks)
        visibility_check = PostureValidator.check_landmark_visibility(landmarks)
        
        # Overall posture score
        overall_score = (
            shoulder_check.get("score", 0) * 0.25 +
            arm_check.get("score", 0) * 0.20 +
            standing_check.get("score", 0) * 0.25 +
            visibility_check.get("score", 0) * 0.30
        )
        
        all_passed = (
            shoulder_check["passed"] and
            arm_check["passed"] and
            standing_check["passed"] and
            visibility_check["passed"]
        )
        
        return {
            "shoulders": shoulder_check,
            "arms": arm_check,
            "standing": standing_check,
            "visibility": visibility_check,
            "overall_score": float(overall_score),
            "passed": bool(all_passed),
            "quality_level": (
                "excellent" if overall_score >= 0.85 else
                "good" if overall_score >= 0.70 else
                "acceptable" if overall_score >= 0.55 else
                "poor"
            ),
            "recommendations": PostureValidator._generate_recommendations(
                shoulder_check, arm_check, standing_check, visibility_check
            )
        }
    
    @staticmethod
    def _generate_recommendations(shoulder, arm, standing, visibility) -> List[str]:
        """Generate actionable recommendations for the user."""
        recommendations = []
        
        if not shoulder["passed"]:
            recommendations.append("Stand with shoulders level")
        if not arm["passed"]:
            recommendations.append("Move arms slightly away from body")
        if not standing["passed"]:
            recommendations.append("Stand straight, don't lean forward or backward")
        if not visibility["passed"]:
            recommendations.append("Ensure full body is visible in frame")
        
        if not recommendations:
            recommendations.append("Perfect posture! Ready to capture.")
        
        return recommendations
