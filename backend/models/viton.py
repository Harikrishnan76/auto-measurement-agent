"""
Virtual Try-On Model for Ladies Wear (Jackets, Blouses, Chudithars)
Uses image processing and pose-based garment overlay with OpenCV and MediaPipe
Optimized for accuracy and user-friendly results
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Optional, Dict
import logging
import os
import uuid
from io import BytesIO
from PIL import Image

logger = logging.getLogger(__name__)


class VirtualTryOnEngine:
    """
    Virtual try-on engine using pose detection and intelligent garment overlay.
    Specifically designed for ladies' jackets, blouses, and chudithars.
    """
    
    def __init__(self):
        """Initialize MediaPipe pose detector and processing parameters."""
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.5
        )
        
        # Key landmark indices for upper body garments
        self.LANDMARKS = {
            'left_shoulder': 11,
            'right_shoulder': 12,
            'left_elbow': 13,
            'right_elbow': 14,
            'left_wrist': 15,
            'right_wrist': 16,
            'left_hip': 23,
            'right_hip': 24,
            'left_knee': 25,
            'right_knee': 26,
            'nose': 0,
            'neck': None  # Will be calculated as midpoint
        }
    
    def process_tryon(
        self,
        user_image: np.ndarray,
        garment_image: np.ndarray,
        garment_type: str = 'jacket'
    ) -> Tuple[bool, np.ndarray, str]:
        """
        Process virtual try-on by overlaying garment on user image.
        
        Args:
            user_image: User's photo (BGR format)
            garment_image: Garment photo (BGR format)
            garment_type: Type of garment ('jacket', 'churidar')
            
        Returns:
            Tuple of (success, result_image, message)
        """
        try:
            logger.info(f"Starting virtual try-on for {garment_type}")
            
            # Validate inputs
            if user_image is None or garment_image is None:
                return False, None, "Invalid input images"
            
            # Process user image to detect pose
            user_rgb = cv2.cvtColor(user_image, cv2.COLOR_BGR2RGB)
            results = self.pose.process(user_rgb)
            
            if not results.pose_landmarks:
                return False, None, "Could not detect person in the photo. Please ensure you're visible and well-lit."
            
            # Get body measurements and key points
            landmarks = results.pose_landmarks.landmark
            h, w = user_image.shape[:2]
            
            # Calculate key body points
            body_points = self._extract_body_points(landmarks, w, h)
            
            if not body_points:
                return False, None, "Could not detect upper body landmarks. Please stand straight facing the camera."
            
            # Process garment based on type
            if garment_type == 'jacket':
                result = self._apply_jacket(user_image, garment_image, body_points, results)
            elif garment_type == 'churidar':
                result = self._apply_churidar(user_image, garment_image, body_points, results)
            else:
                return False, None, f"Unsupported garment type: {garment_type}"
            
            if result is None:
                return False, None, "Failed to apply garment. Please try different photos."
            
            logger.info("Virtual try-on completed successfully")
            return True, result, "Success"
            
        except Exception as e:
            logger.error(f"Error in virtual try-on: {str(e)}", exc_info=True)
            return False, None, f"Processing error: {str(e)}"
    
    def _extract_body_points(
        self,
        landmarks,
        width: int,
        height: int
    ) -> Optional[Dict[str, Tuple[int, int]]]:
        """Extract key body points from pose landmarks."""
        try:
            points = {}
            
            # Get shoulder points
            left_shoulder = landmarks[self.LANDMARKS['left_shoulder']]
            right_shoulder = landmarks[self.LANDMARKS['right_shoulder']]
            points['left_shoulder'] = (int(left_shoulder.x * width), int(left_shoulder.y * height))
            points['right_shoulder'] = (int(right_shoulder.x * width), int(right_shoulder.y * height))
            
            # Calculate neck point (midpoint between shoulders)
            points['neck'] = (
                (points['left_shoulder'][0] + points['right_shoulder'][0]) // 2,
                (points['left_shoulder'][1] + points['right_shoulder'][1]) // 2
            )
            
            # Get arm points
            left_elbow = landmarks[self.LANDMARKS['left_elbow']]
            right_elbow = landmarks[self.LANDMARKS['right_elbow']]
            points['left_elbow'] = (int(left_elbow.x * width), int(left_elbow.y * height))
            points['right_elbow'] = (int(right_elbow.x * width), int(right_elbow.y * height))
            
            left_wrist = landmarks[self.LANDMARKS['left_wrist']]
            right_wrist = landmarks[self.LANDMARKS['right_wrist']]
            points['left_wrist'] = (int(left_wrist.x * width), int(left_wrist.y * height))
            points['right_wrist'] = (int(right_wrist.x * width), int(right_wrist.y * height))
            
            # Get hip points
            left_hip = landmarks[self.LANDMARKS['left_hip']]
            right_hip = landmarks[self.LANDMARKS['right_hip']]
            points['left_hip'] = (int(left_hip.x * width), int(left_hip.y * height))
            points['right_hip'] = (int(right_hip.x * width), int(right_hip.y * height))
            
            # Get knee points for churidar
            left_knee = landmarks[self.LANDMARKS['left_knee']]
            right_knee = landmarks[self.LANDMARKS['right_knee']]
            points['left_knee'] = (int(left_knee.x * width), int(left_knee.y * height))
            points['right_knee'] = (int(right_knee.x * width), int(right_knee.y * height))
            
            # Calculate torso center
            points['torso_center'] = (
                (points['left_hip'][0] + points['right_hip'][0]) // 2,
                (points['left_hip'][1] + points['right_hip'][1]) // 2
            )
            
            return points
            
        except Exception as e:
            logger.error(f"Error extracting body points: {str(e)}")
            return None
    
    def _apply_jacket(
        self,
        user_image: np.ndarray,
        garment_image: np.ndarray,
        body_points: Dict[str, Tuple[int, int]],
        pose_results
    ) -> Optional[np.ndarray]:
        """Apply jacket/blouse - simple overlay approach."""
        try:
            result = user_image.copy()

            # Ensure we are working in BGR uint8
            if result.ndim != 3 or result.shape[2] != 3:
                return user_image
            
            # Calculate garment dimensions based on body measurements
            shoulder_width = int(np.linalg.norm(
                np.array(body_points['left_shoulder']) - np.array(body_points['right_shoulder'])
            ))
            
            torso_height = int(np.linalg.norm(
                np.array(body_points['neck']) - np.array(body_points['torso_center'])
            ))
            
            # Size for natural fit (avoid covering the whole frame)
            garment_width = max(1, int(shoulder_width * 1.60))
            garment_height = max(1, int(torso_height * 1.30))
            
            # Resize garment
            garment_resized = self._resize_garment_cover(garment_image, garment_width, garment_height)

            garment_bgr, garment_alpha = self._extract_garment_alpha(garment_resized)
            if garment_alpha is None:
                garment_alpha = self._estimate_foreground_alpha(garment_bgr)
            
            # Calculate position
            center_x = (body_points['left_shoulder'][0] + body_points['right_shoulder'][0]) // 2
            top_y = body_points['neck'][1] - int(garment_height * 0.1)
            
            x1 = max(0, center_x - garment_width // 2)
            y1 = max(0, top_y)
            x2 = min(result.shape[1], x1 + garment_width)
            y2 = min(result.shape[0], y1 + garment_height)
            
            g_x2 = x2 - x1
            g_y2 = y2 - y1
            
            if g_x2 > 0 and g_y2 > 0:
                roi = result[y1:y2, x1:x2]
                g_roi = garment_bgr[0:g_y2, 0:g_x2]
                a_roi = garment_alpha[0:g_y2, 0:g_x2]
                result[y1:y2, x1:x2] = self._alpha_composite_bgr(roi, g_roi, a_roi, strength=0.95)
            
            return result
            
        except Exception as e:
            logger.error(f"Error applying jacket: {str(e)}")
            return user_image
    
    def _apply_churidar(
        self,
        user_image: np.ndarray,
        garment_image: np.ndarray,
        body_points: Dict[str, Tuple[int, int]],
        pose_results
    ) -> Optional[np.ndarray]:
        """Apply churidar - simple overlay approach."""
        try:
            result = user_image.copy()

            # Ensure we are working in BGR uint8
            if result.ndim != 3 or result.shape[2] != 3:
                return user_image
            
            # Calculate dimensions
            shoulder_width = int(np.linalg.norm(
                np.array(body_points['left_shoulder']) - np.array(body_points['right_shoulder'])
            ))
            
            # Full length from neck to knees
            full_height = int(np.linalg.norm(
                np.array(body_points['neck']) - 
                np.array([(body_points['left_knee'][0] + body_points['right_knee'][0]) // 2,
                         (body_points['left_knee'][1] + body_points['right_knee'][1]) // 2])
            ))
            
            garment_width = max(1, int(shoulder_width * 1.30))
            garment_height = max(1, int(full_height * 1.05))
            
            # Resize garment
            garment_resized = self._resize_garment_cover(garment_image, garment_width, garment_height)

            garment_bgr, garment_alpha = self._extract_garment_alpha(garment_resized)
            if garment_alpha is None:
                garment_alpha = self._estimate_foreground_alpha(garment_bgr)
            
            # Position
            center_x = (body_points['left_shoulder'][0] + body_points['right_shoulder'][0]) // 2
            top_y = body_points['neck'][1] - int(garment_height * 0.05)
            
            # Simple overlay
            x1 = max(0, center_x - garment_width // 2)
            y1 = max(0, top_y)
            x2 = min(result.shape[1], x1 + garment_width)
            y2 = min(result.shape[0], y1 + garment_height)
            
            g_x2 = x2 - x1
            g_y2 = y2 - y1
            
            if g_x2 > 0 and g_y2 > 0:
                roi = result[y1:y2, x1:x2]
                g_roi = garment_bgr[0:g_y2, 0:g_x2]
                a_roi = garment_alpha[0:g_y2, 0:g_x2]
                result[y1:y2, x1:x2] = self._alpha_composite_bgr(roi, g_roi, a_roi, strength=0.95)
            
            return result
            
        except Exception as e:
            logger.error(f"Error applying churidar: {str(e)}")
            return user_image
    
    def _prepare_garment(self, garment_image: np.ndarray) -> np.ndarray:
        """Prepare garment image for overlay - keep original colors."""
        # Simply return the garment as-is, we'll handle transparency in blending
        return garment_image.copy()

    def _resize_garment_keep_channels(self, garment_image: np.ndarray, width: int, height: int) -> np.ndarray:
        """Resize garment while preserving alpha channel if present."""
        if garment_image is None:
            return garment_image
        if garment_image.ndim == 3 and garment_image.shape[2] == 4:
            # Resize each channel consistently
            return cv2.resize(garment_image, (width, height), interpolation=cv2.INTER_AREA)
        return cv2.resize(garment_image, (width, height), interpolation=cv2.INTER_AREA)

    def _resize_garment_cover(self, garment_image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Resize garment to *cover* the target box while preserving aspect ratio.

        This prevents very narrow/tall garments from becoming a thin strip after resizing.
        """
        if garment_image is None:
            return garment_image
        gh, gw = garment_image.shape[:2]
        if gh <= 0 or gw <= 0:
            return garment_image

        scale = max(float(target_w) / float(gw), float(target_h) / float(gh))
        new_w = max(1, int(round(gw * scale)))
        new_h = max(1, int(round(gh * scale)))
        resized = self._resize_garment_keep_channels(garment_image, new_w, new_h)

        # Center crop
        x1 = max(0, (new_w - target_w) // 2)
        y1 = max(0, (new_h - target_h) // 2)
        x2 = min(new_w, x1 + target_w)
        y2 = min(new_h, y1 + target_h)
        cropped = resized[y1:y2, x1:x2]

        # If crop is smaller due to bounds, pad to exact target size
        ch, cw = cropped.shape[:2]
        if ch == target_h and cw == target_w:
            return cropped

        if cropped.ndim == 2:
            out = np.zeros((target_h, target_w), dtype=cropped.dtype)
            out[:ch, :cw] = cropped
            return out
        out = np.zeros((target_h, target_w, cropped.shape[2]), dtype=cropped.dtype)
        out[:ch, :cw, :] = cropped
        return out

    def _extract_garment_alpha(self, garment: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (BGR, alpha[0..1]) if alpha exists; otherwise (BGR, None)."""
        if garment is None:
            return garment, None
        if garment.ndim == 2:
            bgr = cv2.cvtColor(garment, cv2.COLOR_GRAY2BGR)
            return bgr, None
        if garment.shape[2] == 4:
            bgr = garment[:, :, :3].copy()
            alpha = garment[:, :, 3].astype(np.float32) / 255.0
            return bgr, alpha
        return garment[:, :, :3].copy(), None

    def _estimate_foreground_alpha(self, garment_bgr: np.ndarray) -> np.ndarray:
        """Estimate garment alpha (0..1) robustly.

        Strategy:
        1) Try GrabCut (works well for product photos on plain backgrounds)
        2) Fallback to border-color distance + saturation heuristics

        Goal: avoid losing the garment (thin strip) and avoid blending the background.
        """
        h, w = garment_bgr.shape[:2]
        if h < 2 or w < 2:
            return np.ones((h, w), dtype=np.float32)

        # ---- 1) GrabCut ----
        try:
            mask = np.zeros((h, w), np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            margin = max(2, int(min(h, w) * 0.05))
            rect = (margin, margin, max(1, w - 2 * margin), max(1, h - 2 * margin))
            cv2.grabCut(garment_bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            # Foreground if sure/probable
            fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

            fg_ratio = float(np.mean(fg > 0))
            if 0.02 <= fg_ratio <= 0.98:
                fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
                alpha = cv2.GaussianBlur(fg, (7, 7), 0).astype(np.float32) / 255.0
                return np.clip(alpha, 0.0, 1.0)
        except Exception as e:
            logger.debug(f"GrabCut failed, falling back: {str(e)}")

        # ---- 2) Border background color + HSV saturation fallback ----
        try:
            top = garment_bgr[0:1, :, :]
            bottom = garment_bgr[h - 1 : h, :, :]
            left = garment_bgr[:, 0:1, :]
            right = garment_bgr[:, w - 1 : w, :]
            border = np.concatenate(
                [top.reshape(-1, 3), bottom.reshape(-1, 3), left.reshape(-1, 3), right.reshape(-1, 3)], axis=0
            )
            bg = np.median(border.astype(np.float32), axis=0)  # BGR
            diff = garment_bgr.astype(np.float32) - bg.reshape(1, 1, 3)
            dist = np.sqrt(np.sum(diff * diff, axis=2))

            hsv = cv2.cvtColor(garment_bgr, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(np.float32)
            val = hsv[:, :, 2].astype(np.float32)

            # Foreground if far from background OR sufficiently saturated OR dark enough
            fg = ((dist > 18.0) | (sat > 20.0) | (val < 235.0)).astype(np.uint8) * 255
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

            fg_ratio = float(np.mean(fg > 0))
            if fg_ratio < 0.02:
                # Too small: relax thresholds and dilate
                fg = ((dist > 12.0) | (sat > 12.0) | (val < 245.0)).astype(np.uint8) * 255
                fg = cv2.dilate(fg, np.ones((7, 7), np.uint8), iterations=2)

            alpha = cv2.GaussianBlur(fg, (7, 7), 0).astype(np.float32) / 255.0
            return np.clip(alpha, 0.0, 1.0)
        except Exception as e:
            logger.error(f"Error estimating garment alpha: {str(e)}")
            return np.ones((h, w), dtype=np.float32) * 0.8

    def _alpha_composite_bgr(
        self,
        base_bgr: np.ndarray,
        overlay_bgr: np.ndarray,
        alpha_01: np.ndarray,
        strength: float = 1.0,
    ) -> np.ndarray:
        """Alpha composite overlay onto base using alpha in [0..1]."""
        if base_bgr is None or overlay_bgr is None or alpha_01 is None:
            return base_bgr
        if base_bgr.shape[:2] != overlay_bgr.shape[:2] or base_bgr.shape[:2] != alpha_01.shape[:2]:
            return base_bgr

        a = np.clip(alpha_01.astype(np.float32) * float(strength), 0.0, 1.0)
        a3 = np.dstack([a, a, a])
        out = overlay_bgr.astype(np.float32) * a3 + base_bgr.astype(np.float32) * (1.0 - a3)
        return np.clip(out, 0, 255).astype(np.uint8)
    
    def _create_garment_mask(self, garment: np.ndarray) -> np.ndarray:
        """Create alpha mask for garment blending - detect non-background pixels."""
        # Convert to grayscale
        gray = cv2.cvtColor(garment, cv2.COLOR_BGR2GRAY)
        
        # Use adaptive thresholding to detect the garment
        # This works better for various background colors
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Fill holes in the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Smooth edges
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        
        return mask
    
    def _warp_garment_to_body(
        self,
        garment: np.ndarray,
        body_points: Dict[str, Tuple[int, int]],
        garment_width: int,
        garment_height: int,
        full_body: bool = False
    ) -> Optional[np.ndarray]:
        """Warp garment to fit body contours using perspective transform."""
        try:
            # Source points (garment corners)
            src_pts = np.float32([
                [0, 0],
                [garment_width, 0],
                [0, garment_height],
                [garment_width, garment_height]
            ])
            
            # Destination points (body landmarks)
            if full_body:
                # For churidar - full body
                dst_pts = np.float32([
                    [garment_width * 0.2, 0],
                    [garment_width * 0.8, 0],
                    [garment_width * 0.1, garment_height],
                    [garment_width * 0.9, garment_height]
                ])
            else:
                # For jacket - upper body with shoulder curve
                dst_pts = np.float32([
                    [garment_width * 0.15, 0],
                    [garment_width * 0.85, 0],
                    [garment_width * 0.05, garment_height],
                    [garment_width * 0.95, garment_height]
                ])
            
            # Apply perspective transform
            matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(garment, matrix, (garment_width, garment_height))
            
            return warped
            
        except Exception as e:
            logger.error(f"Error warping garment: {str(e)}")
            return None
    
    def _blend_garment(
        self,
        base_image: np.ndarray,
        garment: np.ndarray,
        mask: np.ndarray,
        center_x: int,
        top_y: int
    ) -> np.ndarray:
        """Blend garment onto base image with smooth edges - preserving original image."""
        try:
            result = base_image.copy()
            g_h, g_w = garment.shape[:2]
            
            # Calculate overlay position
            x1 = max(0, center_x - g_w // 2)
            y1 = max(0, top_y)
            x2 = min(result.shape[1], x1 + g_w)
            y2 = min(result.shape[0], y1 + g_h)
            
            # Adjust garment coordinates
            g_x1 = max(0, (g_w // 2) - center_x) if center_x < g_w // 2 else 0
            g_y1 = max(0, -top_y) if top_y < 0 else 0
            g_x2 = g_x1 + (x2 - x1)
            g_y2 = g_y1 + (y2 - y1)
            
            if g_x2 <= g_x1 or g_y2 <= g_y1 or x2 <= x1 or y2 <= y1:
                return result
            
            # Get ROIs
            roi = result[y1:y2, x1:x2].copy()
            garment_roi = garment[g_y1:g_y2, g_x1:g_x2]
            mask_roi = mask[g_y1:g_y2, g_x1:g_x2]
            
            # Create soft alpha mask (0.0 to 1.0)
            alpha = mask_roi.astype(float) / 255.0
            alpha = cv2.GaussianBlur(alpha, (15, 15), 0)
            
            # Use a lower blend factor to make it more subtle
            blend_strength = 0.7
            alpha = alpha * blend_strength
            
            # Expand alpha to 3 channels
            alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
            
            # Blend: result = garment * alpha + original * (1 - alpha)
            blended = (garment_roi.astype(float) * alpha_3ch + 
                      roi.astype(float) * (1 - alpha_3ch))
            
            result[y1:y2, x1:x2] = blended.astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"Error blending garment: {str(e)}")
            return base_image
    
    def _apply_lighting_effects(
        self,
        image: np.ndarray,
        body_points: Dict[str, Tuple[int, int]],
        pose_results
    ) -> np.ndarray:
        """Apply subtle lighting effects - keep image bright."""
        # Return image without modification to preserve brightness
        return image
    
    def _enhance_result(self, image: np.ndarray) -> np.ndarray:
        """Apply final enhancements - keep bright and natural."""
        try:
            result = image.copy()
            
            # Only apply slight brightness boost if needed
            # Check average brightness
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            
            # If image is too dark, brighten it
            if avg_brightness < 100:
                result = cv2.convertScaleAbs(result, alpha=1.3, beta=30)
            
            return result
            
        except Exception as e:
            logger.error(f"Error enhancing result: {str(e)}")
            return image
    
    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'pose'):
            self.pose.close()


# Legacy function for compatibility
def apply_tryon(person_image_bytes: bytes, garment_image_bytes: bytes | None = None, output_dir: str = '.') -> str:
    """Create a virtual try-on image using the new engine and save to output_dir.

    Returns the absolute path to the saved image.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        if garment_image_bytes is None:
            # Fallback to simple approach
            person_img = Image.open(BytesIO(person_image_bytes)).convert('RGB')
            filename = f"tryon_{uuid.uuid4().hex[:8]}.jpg"
            out_path = os.path.join(output_dir, filename)
            person_img.save(out_path, format='JPEG', quality=85)
            return out_path
        
        # Convert bytes to numpy arrays
        person_array = np.frombuffer(person_image_bytes, np.uint8)
        garment_array = np.frombuffer(garment_image_bytes, np.uint8)
        
        person_img = cv2.imdecode(person_array, cv2.IMREAD_COLOR)
        garment_img = cv2.imdecode(garment_array, cv2.IMREAD_COLOR)
        
        # Use new engine
        engine = VirtualTryOnEngine()
        success, result, message = engine.process_tryon(person_img, garment_img, 'jacket')
        
        if success and result is not None:
            filename = f"tryon_{uuid.uuid4().hex[:8]}.jpg"
            out_path = os.path.join(output_dir, filename)
            cv2.imwrite(out_path, result)
            return out_path
        else:
            # Fallback
            person_img_pil = Image.open(BytesIO(person_image_bytes)).convert('RGB')
            filename = f"tryon_{uuid.uuid4().hex[:8]}.jpg"
            out_path = os.path.join(output_dir, filename)
            person_img_pil.save(out_path, format='JPEG', quality=85)
            return out_path
            
    except Exception as e:
        logger.error(f"Error in apply_tryon: {str(e)}")
        # Final fallback
        person_img = Image.open(BytesIO(person_image_bytes)).convert('RGB')
        filename = f"tryon_{uuid.uuid4().hex[:8]}.jpg"
        out_path = os.path.join(output_dir, filename)
        person_img.save(out_path, format='JPEG', quality=85)
        return out_path

