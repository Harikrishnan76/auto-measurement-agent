"""Camera calibration module for converting pixel measurements to centimeters.

This module implements calibration using a known distance (1.5m) and body height
to establish a cm_per_pixel conversion factor.
"""
import math
from typing import Dict, List, Tuple


class CameraCalibration:
    """Manages camera calibration for pixel-to-cm conversion."""

    # Standard body proportions (approximate)
    HEAD_RATIO = 0.13  # Head is ~13% of total height
    TORSO_RATIO = 0.35  # Torso ~35%
    LEG_RATIO = 0.50  # Legs ~50%

    def __init__(self, known_distance_m: float = 1.5):
        """Initialize calibration with known distance from camera to person.

        Args:
            known_distance_m: Distance in meters (default 1.5m for tailor shop)
        """
        self.known_distance_m = known_distance_m
        self.known_distance_cm = known_distance_m * 100
        self.cm_per_pixel = None
        self.calibration_data = None

    def calibrate_from_height(
        self,
        pose_landmarks: List[Dict],
        known_height_cm: float = None,
    ) -> Dict:
        """Calculate calibration using pose height estimation (IMPROVED).

        Uses proper head-to-ankle distance for accurate scale factor.
        Formula: scale_factor = real_height_cm / pixel_height
        
        Then all measurements: real_distance = pixel_distance × scale_factor

        Args:
            pose_landmarks: 33 MediaPipe landmarks with x_px, y_px
            known_height_cm: User's actual height in cm (REQUIRED for accuracy)

        Returns:
            calibration_data dict with cm_per_pixel and confidence
        """
        if not pose_landmarks or len(pose_landmarks) < 33:
            return {"error": "Insufficient landmarks for calibration"}

        # Get landmarks - use proper head-to-ankle measurement
        nose = pose_landmarks[0]  # Top of head proxy
        left_eye = pose_landmarks[2]
        right_eye = pose_landmarks[5]
        left_ankle = pose_landmarks[27]
        right_ankle = pose_landmarks[28]
        left_heel = pose_landmarks[29]
        right_heel = pose_landmarks[30]

        # Use top of head (average of eyes + offset) to floor (heels)
        if not (nose and left_eye and right_eye and left_ankle and right_ankle and left_heel and right_heel):
            return {"error": "Could not detect critical landmarks (head and ankles)"}
        
        # Estimate top of head from eyes (eyes are ~15cm below top of head)
        eye_mid_y = (left_eye["y_px"] + right_eye["y_px"]) / 2
        head_offset_px = abs(nose["y_px"] - eye_mid_y) * 1.5  # Approximate head height above eyes
        head_top_y = eye_mid_y - head_offset_px
        
        # Floor level (average of heels and ankles)
        floor_y = (left_heel["y_px"] + right_heel["y_px"] + left_ankle["y_px"] + right_ankle["y_px"]) / 4
        
        # Calculate full height in pixels
        height_px = abs(head_top_y - floor_y)

        # REQUIRE known height for accurate calibration
        if not known_height_cm or known_height_cm < 100 or known_height_cm > 250:
            return {
                "error": "User height (known_height_cm) is REQUIRED and must be between 100-250 cm for accurate calibration"
            }
        
        estimated_height_cm = known_height_cm
        confidence = 0.95  # High confidence when user provides height

        # Calculate cm per pixel — guard against zero pixel height
        if height_px < 10:  # Minimum reasonable pixel height
            # Fallback to a sensible default calibration
            self.cm_per_pixel = 0.26
            self.calibration_data = {
                "known_distance_m": self.known_distance_m,
                "estimated_height_cm": estimated_height_cm,
                "height_pixels": height_px,
                "cm_per_pixel": self.cm_per_pixel,
                "confidence": 0.50,
                "method": "fallback_default",
                "warning": "Pixel height too small - using fallback calibration"
            }
            return self.calibration_data

        # PROPER CALIBRATION: scale_factor = real_height / pixel_height
        self.cm_per_pixel = estimated_height_cm / height_px
        self.calibration_data = {
            "known_distance_m": self.known_distance_m,
            "known_height_cm": estimated_height_cm,
            "height_pixels": float(height_px),
            "cm_per_pixel": float(self.cm_per_pixel),
            "confidence": confidence,
            "method": "height_based_improved",
            "scale_factor": float(self.cm_per_pixel),  # Explicit scale factor
        }

        return self.calibration_data

    def calibrate_from_reference_object(
        self,
        object_width_px: float,
        object_width_cm: float = 21.0,  # A4 paper width
    ) -> Dict:
        """Calculate calibration using reference object (e.g., A4 paper).

        Args:
            object_width_px: Detected object width in pixels
            object_width_cm: Actual object width in cm (A4 = 21cm)

        Returns:
            calibration_data dict with cm_per_pixel and high confidence
        """
        if object_width_px <= 0:
            return {"error": "Invalid object width in pixels"}

        self.cm_per_pixel = object_width_cm / object_width_px
        self.calibration_data = {
            "known_distance_m": self.known_distance_m,
            "reference_object_width_cm": object_width_cm,
            "reference_object_width_px": object_width_px,
            "cm_per_pixel": self.cm_per_pixel,
            "confidence": 0.98,  # Reference object is very accurate
            "method": "reference_object",
        }

        return self.calibration_data

    def pixels_to_cm(self, pixels: float) -> float:
        """Convert pixel distance to centimeters.

        Args:
            pixels: Distance in pixels

        Returns:
            Distance in centimeters
        """
        if self.cm_per_pixel is None:
            raise ValueError("Calibration not performed. Call calibrate_from_height or calibrate_from_reference_object first.")
        return pixels * self.cm_per_pixel

    def get_calibration_status(self) -> Dict:
        """Get current calibration status.

        Returns:
            Status dict with calibration info
        """
        if self.cm_per_pixel is None:
            return {"calibrated": False, "error": "Not calibrated"}

        return {
            "calibrated": True,
            "cm_per_pixel": self.cm_per_pixel,
            "calibration_data": self.calibration_data,
        }


class DepthEstimation:
    """Simple depth estimation using body proportions."""

    @staticmethod
    def estimate_focal_length(
        known_object_size_cm: float,
        object_width_pixels: float,
        known_distance_m: float = 1.5,
    ) -> float:
        """Estimate camera focal length using known distance and object size.

        Focal length = (object_width_px × distance) / object_width_cm

        Args:
            known_object_size_cm: Real-world size in cm
            object_width_pixels: Detected size in pixels
            known_distance_m: Distance from camera to object

        Returns:
            Estimated focal length in pixels
        """
        if object_width_pixels == 0 or known_object_size_cm == 0:
            return 0

        distance_cm = known_distance_m * 100
        focal_length = (object_width_pixels * distance_cm) / known_object_size_cm
        return focal_length

    @staticmethod
    def estimate_distance_from_size(
        real_size_cm: float,
        detected_size_pixels: float,
        focal_length: float,
    ) -> float:
        """Estimate distance using focal length and object size.

        distance = (real_size_cm × focal_length) / detected_size_pixels

        Args:
            real_size_cm: Known real-world size in cm
            detected_size_pixels: Detected size in pixels
            focal_length: Camera focal length in pixels

        Returns:
            Estimated distance in centimeters
        """
        if detected_size_pixels == 0:
            return 0
        return (real_size_cm * focal_length) / detected_size_pixels


def get_default_calibration(known_height_cm: float = 170.0) -> CameraCalibration:
    """Create a pre-calibrated camera with default settings.

    Args:
        known_height_cm: Person's height in cm

    Returns:
        CameraCalibration object ready to use
    """
    calib = CameraCalibration(known_distance_m=1.5)
    # Pre-populate with standard calibration
    calib.cm_per_pixel = 0.26  # Typical for 1.5m distance with 1080p camera
    calib.calibration_data = {
        "known_distance_m": 1.5,
        "estimated_height_cm": known_height_cm,
        "cm_per_pixel": 0.26,
        "confidence": 0.70,
        "method": "default",
        "note": "Use actual calibration for better accuracy",
    }
    return calib
