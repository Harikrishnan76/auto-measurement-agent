"""TailorAI v2 — Professional measurement system backend.

FastAPI application for real-time body measurement capture using:
- Camera calibration (1.5m distance)
- 33 MediaPipe landmarks
- Multi-angle capture (front, side, back)
- 20+ professional tailoring measurements

Enhanced with:
- Structured logging
- Error handling
- Request tracking
- CORS support
- Environment configuration
"""

import os
import json
import uuid
import time
import logging
from datetime import datetime
from typing import Optional, Dict
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form, Depends
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy.orm import Session

from models import pose as pose_model
from models.calibration import CameraCalibration
from models.measurements import TailorMeasurementExtractor
from models.validation import ImageQualityValidator, PostureValidator
from models.frame_averaging import MultiFrameProcessor
from models.database import get_db, init_db, Customer, Measurement, MeasurementRecord
from utils import preprocess


# ============================================================================
# CONFIGURATION
# ============================================================================

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

APP_NAME = os.getenv("APP_NAME", "TailorAI v2")
APP_VERSION = os.getenv("APP_VERSION", "2.0.0")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/tailorai.log") if os.path.exists("logs") or os.makedirs("logs", exist_ok=True) else logging.NullHandler()
    ]
)

logger = logging.getLogger(__name__)


# ============================================================================
# MIDDLEWARE
# ============================================================================

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all requests with timing information."""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        logger.info(f"Request: {request.method} {request.url.path}")
        
        response = await call_next(request)
        
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        
        logger.info(f"Response: {request.method} {request.url.path} - {response.status_code} - {process_time:.3f}s")
        
        return response


# ============================================================================
# INITIALIZE FASTAPI APP
# ============================================================================

app = FastAPI(
    title=APP_NAME,
    description="Professional tailor shop measurement system with camera calibration and multi-angle capture",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add middleware
app.add_middleware(RequestLoggingMiddleware)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# DIRECTORY SETUP
# ============================================================================

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.path.join(BASE_DIR, "data")
CUSTOMERS_DIR = os.path.join(DATA_DIR, "customers")
MEASUREMENTS_FILE = os.path.join(DATA_DIR, "measurements.json")

for directory in [UPLOAD_DIR, STATIC_DIR, DATA_DIR, CUSTOMERS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Mount static files
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ============================================================================
# DATABASE INITIALIZATION
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    logger.info("Initializing MySQL database...")
    try:
        init_db()
        logger.info("[OK] MySQL database initialized successfully")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        # Continue running - allows file-based fallback


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions with consistent format."""
    logger.error(f"HTTP {exc.status_code} on {request.url.path}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error": {
                "code": exc.status_code,
                "message": exc.detail,
                "path": str(request.url.path),
            }
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors."""
    errors = [
        {
            "field": " -> ".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    
    logger.warning(f"Validation error on {request.url.path}: {errors}")
    
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error": {
                "code": 422,
                "message": "Validation error",
                "details": errors,
            }
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.exception(f"Unexpected error on {request.url.path}: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": {
                "code": 500,
                "message": "Internal server error" if not DEBUG else str(exc),
            }
        }
    )


# ============================================================================
# GLOBAL SESSION STORAGE
# ============================================================================

# In-memory session storage (use Redis in production)
SESSIONS: Dict[str, Dict] = {}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_session(session_id: str) -> Dict:
    """Get session or raise error."""
    if not session_id or session_id not in SESSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id. Please run calibration first."
        )
    return SESSIONS[session_id]


def validate_angle_type(angle_type: str) -> None:
    """Validate angle type parameter."""
    valid_angles = ["front", "side", "back"]
    if not angle_type or angle_type not in valid_angles:
        raise HTTPException(
            status_code=400,
            detail=f"angle_type must be one of: {', '.join(valid_angles)}"
        )


# ============================================================================
# API ENDPOINTS
# ============================================================================


@app.get("/")
def root():
    """Health check endpoint.
    
    Returns basic information about the API status and version.
    """
    logger.info("Health check accessed")
    return {
        "status": "ok",
        "message": f"{APP_NAME} backend is running",
        "version": APP_VERSION,
        "features": {
            "enhanced_calibration": "Height-based with quality validation",
            "multi_frame_averaging": "20-30 frames for stability",
            "posture_validation": "Standing, shoulders, arms, visibility",
            "image_quality_checks": "Lighting, contrast, background",
            "confidence_scoring": "Per-measurement accuracy scores",
            "smoothing_filters": "Moving average + Kalman filtering",
        },
        "endpoints": {
            "docs": "/docs",
            "calibrate": "/calibrate/setup",
            "capture_single": "/capture/angle",
            "capture_multiframe": "/capture/multiframe",
            "finalize_multiframe": "/capture/finalize",
            "measure": "/measure/extract",
            "customer_save": "/customer/save",
            "customer_get": "/customer/{customer_id}",
        }
    }


@app.post("/calibrate/setup")
async def calibrate_setup(image: UploadFile = File(...), known_height_cm: float = Form(...)):
    """Calibrate camera using person's height (ENHANCED with quality checks).

    Now includes:
    - Image quality validation (lighting, background)
    - Posture validation (standing straight, shoulders level)
    - Enhanced height-based calibration
    - Confidence scoring

    Args:
        image: Photo of person standing 1.5-3m from camera
        known_height_cm: Person's actual height in centimeters (REQUIRED)

    Returns:
        JSONResponse with:
            - status: Operation status
            - session_id: Unique session identifier
            - calibration: Calibration data with scale_factor
            - quality_report: Image and posture quality scores
            - warnings: List of quality warnings

    Raises:
        HTTPException: If quality checks fail or calibration is invalid
    """
    try:
        logger.info(f"[ENHANCED] Calibration requested with height: {known_height_cm}cm")
        
        # Read and process image
        image_bytes = await image.read()
        
        # Step 1: Image quality validation
        img_bgr = preprocess.bytes_to_image(image_bytes)
        quality_report = ImageQualityValidator.assess_overall_quality(img_bgr)
        
        logger.info(f"Image quality: {quality_report['quality_level']} (score: {quality_report['overall_score']:.2f})")
        
        # Extract pose landmarks
        landmarks = pose_model.extract_pose_from_image(image_bytes)

        if not landmarks.get("landmarks"):
            logger.warning("Pose detection failed during calibration")
            raise HTTPException(
                status_code=400,
                detail="Could not detect pose in image. Please ensure person is fully visible."
            )
        
        # Step 2: Posture validation
        posture_report = PostureValidator.validate_posture(landmarks["landmarks"])
        
        logger.info(f"Posture quality: {posture_report['quality_level']} (score: {posture_report['overall_score']:.2f})")
        
        # Enforce minimum quality for calibration
        warnings = []
        
        if not quality_report["passed"]:
            warnings.append(f"Image quality: {quality_report['quality_level']}")
            if quality_report["overall_score"] < 0.50:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image quality too low. Issues: {', '.join([quality_report['brightness']['message'], quality_report['contrast']['message'], quality_report['background']['message']])}"
                )
        
        if not posture_report["passed"]:
            warnings.append(f"Posture: {', '.join(posture_report['recommendations'])}")
            if posture_report["overall_score"] < 0.55:
                raise HTTPException(
                    status_code=400,
                    detail=f"Posture validation failed. Please: {', '.join(posture_report['recommendations'])}"
                )

        # Step 3: Perform calibration
        calibration = CameraCalibration(known_distance_m=1.5)
        calib_data = calibration.calibrate_from_height(
            landmarks["landmarks"],
            known_height_cm=known_height_cm,
        )

        if "error" in calib_data:
            logger.error(f"Calibration error: {calib_data['error']}")
            raise HTTPException(status_code=400, detail=calib_data["error"])

        # Step 4: Create new session with quality metadata
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = {
            "calibration": calib_data,
            "angles": {},
            "quality_reports": {
                "calibration_image": quality_report,
                "calibration_posture": posture_report,
            },
            "frame_processors": {},  # For multi-frame averaging per angle
            "created_at": datetime.utcnow().isoformat() + "Z",
        }

        logger.info(f"[OK] Calibration successful: session_id={session_id}, scale_factor={calib_data.get('cm_per_pixel'):.4f}")

        return JSONResponse({
            "status": "ok",
            "session_id": session_id,
            "calibration": calib_data,
            "quality_report": {
                "image": {
                    "score": quality_report["overall_score"],
                    "level": quality_report["quality_level"],
                    "passed": quality_report["passed"],
                },
                "posture": {
                    "score": posture_report["overall_score"],
                    "level": posture_report["quality_level"],
                    "passed": posture_report["passed"],
                    "recommendations": posture_report["recommendations"],
                },
            },
            "warnings": warnings,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Calibration failed with unexpected error")
        raise HTTPException(status_code=500, detail=f"Calibration failed: {str(e)}")


@app.post("/capture/angle")
async def capture_angle(
    image: UploadFile = File(...),
    session_id: str = Form(...),
    angle_type: str = Form(...),
):
    """Capture a single angle view for measurement.

    This endpoint captures and processes an image from a specific angle
    (front, side, or back) for body measurement extraction. Each capture
    extracts pose landmarks and stores them in the session.

    Args:
        image: Photo from specified angle
        session_id: Session ID from calibration endpoint
        angle_type: View angle - must be "front", "side", or "back"

    Returns:
        JSONResponse with:
            - status: Operation status
            - angle_type: Captured angle
            - landmarks_count: Number of detected landmarks
            - image_saved: Filename of saved image
            - avg_visibility: Average visibility score of landmarks

    Raises:
        HTTPException: If session invalid, angle type invalid, or pose detection fails
    """
    # Validate inputs
    session = get_session(session_id)
    validate_angle_type(angle_type)

    try:
        logger.info(f"Capturing {angle_type} angle for session {session_id}")
        
        # Extract pose from image
        image_bytes = await image.read()
        landmarks = pose_model.extract_pose_from_image(image_bytes)

        if not landmarks or not landmarks.get("landmarks"):
            logger.warning(f"Pose detection failed for {angle_type} angle")
            raise HTTPException(
                status_code=400,
                detail="Could not detect pose in image. Please ensure person is fully visible."
            )

        # Save image to disk
        angle_filename = f"{session_id}_{angle_type}.jpg"
        angle_path = os.path.join(UPLOAD_DIR, angle_filename)
        preprocess.save_bytes_to_file(image_bytes, angle_path)

        # Calculate average visibility
        landmark_list = landmarks["landmarks"]
        avg_visibility = sum(
            l.get("visibility", 0) for l in landmark_list
        ) / len(landmark_list) if landmark_list else 0.0

        # Store in session
        session["angles"][angle_type] = {
            "landmarks": landmark_list,
            "image": angle_filename,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        logger.info(f"Successfully captured {angle_type} angle: {len(landmark_list)} landmarks, visibility: {avg_visibility:.3f}")

        return JSONResponse({
            "status": "ok",
            "angle_type": angle_type,
            "landmarks_count": len(landmark_list),
            "image_saved": angle_filename,
            "avg_visibility": round(avg_visibility, 3),
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Capture failed for {angle_type} angle")
        raise HTTPException(status_code=500, detail=f"Capture failed: {str(e)}")


@app.post("/capture/multiframe")
async def capture_multiframe(
    image: UploadFile = File(...),
    session_id: str = Form(...),
    angle_type: str = Form(...),
    frame_number: int = Form(1),
):
    """Capture multiple frames for averaging (ENTERPRISE ACCURACY FEATURE).
    
    Collects 20-30 frames of the same angle and averages landmarks
    to eliminate jitter and dramatically improve measurement stability.
    
    Args:
        image: Frame image
        session_id: Session ID from calibration
        angle_type: View angle (front/side/back)
        frame_number: Current frame number (1-30)
    
    Returns:
        JSONResponse with frame collection progress and quality metrics
    """
    # Validate inputs
    session = get_session(session_id)
    validate_angle_type(angle_type)
    
    try:
        logger.info(f"[MULTI-FRAME] Frame {frame_number} for {angle_type} angle, session {session_id}")
        
        # Extract pose from image
        image_bytes = await image.read()
        img_bgr = preprocess.bytes_to_image(image_bytes)
        landmarks = pose_model.extract_pose_from_image(image_bytes)
        
        if not landmarks or not landmarks.get("landmarks"):
            return JSONResponse({
                "status": "warning",
                "message": f"Frame {frame_number}: Pose not detected, skipping",
                "frame_number": frame_number,
                "ready_to_finalize": False,
            })
        
        # Initialize frame processor for this angle if not exists
        if "frame_processors" not in session:
            session["frame_processors"] = {}
        
        if angle_type not in session["frame_processors"]:
            session["frame_processors"][angle_type] = MultiFrameProcessor(num_frames=25, use_kalman=True)
        
        processor = session["frame_processors"][angle_type]
        
        # Add frame to processor
        processor.process_frame(landmarks["landmarks"])
        
        # Get stability report
        stability_report = processor.get_stability_report()
        
        # Check if ready to finalize
        ready = stability_report.get("ready", False) and stability_report.get("frames_collected", 0) >= 20
        
        logger.info(f"[MULTI-FRAME] {angle_type}: frame {frame_number}, stability: {stability_report.get('overall_stability', 0):.2f}, ready: {ready}")
        
        return JSONResponse({
            "status": "ok",
            "frame_number": frame_number,
            "angle_type": angle_type,
            "frames_collected": stability_report.get("frames_collected", 0),
            "stability_score": round(stability_report.get("overall_stability", 0), 3),
            "stability_quality": stability_report.get("quality", "unknown"),
            "ready_to_finalize": ready,
            "recommended_frames": 25,
            "message": f"Collected {stability_report.get('frames_collected', 0)}/25 frames" if not ready else "Ready to finalize!",
        })
    
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Multi-frame capture failed for {angle_type}")
        raise HTTPException(status_code=500, detail=f"Multi-frame capture failed: {str(e)}")


@app.post("/capture/finalize")
async def finalize_multiframe(
    session_id: str = Form(...),
    angle_type: str = Form(...),
):
    """Finalize multi-frame capture and store averaged landmarks.
    
    Args:
        session_id: Session ID
        angle_type: Angle to finalize
    
    Returns:
        Averaged landmark data with quality metrics
    """
    session = get_session(session_id)
    validate_angle_type(angle_type)
    
    try:
        logger.info(f"[FINALIZE] Finalizing {angle_type} for session {session_id}")
        
        if "frame_processors" not in session or angle_type not in session["frame_processors"]:
            raise HTTPException(
                status_code=400,
                detail=f"No frames collected for {angle_type}. Use /capture/multiframe first."
            )
        
        processor = session["frame_processors"][angle_type]
        
        # Get averaged landmarks
        averaged_landmarks = processor.averager.get_averaged_landmarks()
        
        if not averaged_landmarks:
            raise HTTPException(
                status_code=400,
                detail="Insufficient frames collected for averaging"
            )
        
        # Get stability metrics
        stability_report = processor.get_stability_report()
        stability_scores = processor.averager.get_stability_scores()
        
        # Calculate average visibility
        avg_visibility = sum(lm.get("visibility", 0) for lm in averaged_landmarks) / len(averaged_landmarks)
        
        # Store in session
        session["angles"][angle_type] = {
            "landmarks": averaged_landmarks,
            "image": f"{session_id}_{angle_type}_averaged.jpg",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "multi_frame": True,
            "frames_used": stability_report.get("frames_collected", 0),
            "stability_score": stability_report.get("overall_stability", 0),
            "stability_per_landmark": stability_scores,
        }
        
        logger.info(f"\u2713 Finalized {angle_type}: {stability_report.get('frames_collected')} frames, stability: {stability_report.get('overall_stability'):.2f}")
        
        return JSONResponse({
            "status": "ok",
            "angle_type": angle_type,
            "landmarks_count": len(averaged_landmarks),
            "frames_used": stability_report.get("frames_collected", 0),
            "avg_visibility": round(avg_visibility, 3),
            "stability_score": round(stability_report.get("overall_stability", 0), 3),
            "stability_quality": stability_report.get("quality", "unknown"),
            "message": f"Averaged {stability_report.get('frames_collected')} frames successfully",
        })
    
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Finalization failed for {angle_type}")
        raise HTTPException(status_code=500, detail=f"Finalization failed: {str(e)}")


@app.post("/measure/extract")
async def measure_extract(session_id: str):
    """Extract all measurements from captured angles (ENHANCED).

    Now includes:
    - Confidence scoring per measurement
    - Multi-view 3D circumference calculations  
    - Stability-aware measurement quality
    - Enterprise-grade accuracy validation

    Args:
        session_id: Session ID with calibration and captured angles

    Returns:
        JSONResponse with:
            - status: Operation status
            - measurements: Complete measurement data organized by body region

    Raises:
        HTTPException: If session invalid, calibration missing, or front view missing
    """
    # Get session and validate
    session = get_session(session_id)
    
    calibration = session.get("calibration")
    angles = session.get("angles", {})

    if not calibration:
        raise HTTPException(
            status_code=400,
            detail="No calibration data. Please run calibration first."
        )

    if not angles.get("front"):
        raise HTTPException(
            status_code=400,
            detail="Front view is required. Please capture front view first."
        )

    try:
        logger.info(f"[ENHANCED] Extracting measurements for session {session_id}")
        
        # Initialize measurement extractor with calibration
        extractor = TailorMeasurementExtractor(calibration_data=calibration)

        # Get landmarks from all available angles
        front_data = angles.get("front", {})
        side_data = angles.get("side", {})
        back_data = angles.get("back", {})
        
        landmarks_front = front_data.get("landmarks", [])
        landmarks_side = side_data.get("landmarks")
        landmarks_back = back_data.get("landmarks")
        
        # Get stability scores if multi-frame was used
        stability_scores = front_data.get("stability_per_landmark", {})

        # ENHANCED: Extract with confidence scoring
        if hasattr(extractor, 'extract_with_confidence'):
            result = extractor.extract_with_confidence(
                landmarks_front=landmarks_front,
                landmarks_side=landmarks_side,
                landmarks_back=landmarks_back,
                stability_scores=stability_scores,
            )
            measurements = result.get("measurements", {})
            confidence_scores = result.get("confidence_scores", {})
            overall_confidence = result.get("overall_confidence", 0)
        else:
            # Fallback to standard extraction
            measurements = extractor.extract_all_measurements(
                landmarks_front=landmarks_front,
                landmarks_side=landmarks_side,
                landmarks_back=landmarks_back,
            )
            confidence_scores = {}
            overall_confidence = 0.75

        # Store measurements in session
        session["measurements"] = measurements
        session["confidence_scores"] = confidence_scores
        session["overall_confidence"] = overall_confidence
        session["measurements_extracted_at"] = datetime.utcnow().isoformat() + "Z"

        # Count total measurements
        total_measurements = sum(
            len(measurements.get(region, {}))
            for region in ["upper_body", "torso", "lower_body", "full_body"]
        )
        
        # Quality assessment
        multi_frame_used = front_data.get("multi_frame", False)
        has_side_view = landmarks_side is not None
        has_back_view = landmarks_back is not None
        
        quality_level = "excellent" if (overall_confidence >= 0.85 and multi_frame_used and has_side_view) else \
                       "good" if overall_confidence >= 0.70 else \
                       "acceptable" if overall_confidence >= 0.55 else "poor"

        logger.info(f"\u2713 Extracted {total_measurements} measurements, confidence: {overall_confidence:.2f}, quality: {quality_level}")

        return JSONResponse({
            "status": "ok",
            "measurements": measurements,
            "total_measurements": total_measurements,
            "confidence_scores": confidence_scores,
            "overall_confidence": round(overall_confidence, 3),
            "quality_level": quality_level,
            "quality_factors": {
                "multi_frame_averaging": multi_frame_used,
                "has_side_view": has_side_view,
                "has_back_view": has_back_view,
                "frames_used_front": front_data.get("frames_used", 1),
            },
        })

    except Exception as e:
        logger.exception("Measurement extraction failed")
        raise HTTPException(status_code=500, detail=f"Measurement extraction failed: {str(e)}")


@app.post("/customer/save")
async def customer_save(request: Request, db: Session = Depends(get_db)):
    """Save complete customer profile with measurements to MySQL.

    This endpoint creates a permanent customer record including personal
    information, measurements, calibration data, and captured images.

    Args:
        request: JSON body containing:
            - session_id: Session ID with measurements
            - customer_info: Dict with name, phone, email

    Returns:
        JSONResponse with:
            - status: Operation status
            - customer_id: Unique customer identifier
            - measurement_id: Unique measurement identifier
            - measurements_count: Total number of measurements

    Raises:
        HTTPException: If session invalid or measurements missing
    """
    try:
        # Parse request body
        payload = await request.json()
        session_id = payload.get("session_id")
        customer_info = payload.get("customer_info", {})

        logger.info(f"Saving customer profile for session {session_id}")

        # Validate session
        session = get_session(session_id)

        measurements = session.get("measurements")
        calibration = session.get("calibration")
        angles = session.get("angles", {})
        confidence_scores = session.get("confidence_scores", {})
        overall_confidence = session.get("overall_confidence", 0)

        if not measurements:
            raise HTTPException(
                status_code=400,
                detail="No measurements found. Please run extraction first."
            )

        # Create customer ID
        customer_id = str(uuid.uuid4())
        
        # Create customer record
        customer = Customer(
            id=customer_id,
            name=customer_info.get("name", ""),
            phone=customer_info.get("phone", ""),
            email=customer_info.get("email", ""),
        )
        db.add(customer)
        
        # Create measurement record
        measurement_id = str(uuid.uuid4())
        measurement = Measurement(
            id=measurement_id,
            customer_id=customer_id,
            known_height_cm=calibration.get("known_height_cm") if calibration else None,
            cm_per_pixel=calibration.get("cm_per_pixel") if calibration else None,
            calibration_quality=calibration.get("quality") if calibration else None,
            upper_body=measurements.get("upper_body", {}),
            torso=measurements.get("torso", {}),
            lower_body=measurements.get("lower_body", {}),
            full_body=measurements.get("full_body", {}),
            overall_confidence=overall_confidence,
            quality_level=session.get("quality_level", "unknown"),
            front_image=angles.get("front", {}).get("image", ""),
            side_image=angles.get("side", {}).get("image", ""),
            back_image=angles.get("back", {}).get("image", ""),
            landmarks_front=angles.get("front", {}).get("landmarks", []),
            landmarks_side=angles.get("side", {}).get("landmarks"),
            landmarks_back=angles.get("back", {}).get("landmarks"),
        )
        db.add(measurement)
        
        # Commit to database
        db.commit()

        # Count measurements
        measurements_count = (
            len(measurements.get("upper_body", {})) +
            len(measurements.get("torso", {})) +
            len(measurements.get("lower_body", {})) +
            len(measurements.get("full_body", {}))
        )

        logger.info(f"[OK] Customer saved to MySQL: {customer_id} with {measurements_count} measurements")

        # Clean up session
        del SESSIONS[session_id]

        return JSONResponse({
            "status": "ok",
            "customer_id": customer_id,
            "measurement_id": measurement_id,
            "measurements_count": measurements_count,
        })

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception("Failed to save customer profile")
        raise HTTPException(status_code=500, detail=f"Failed to save customer profile: {str(e)}")


@app.get("/customer/{customer_id}")
def customer_get(customer_id: str, db: Session = Depends(get_db)):
    """Retrieve customer profile and measurements from MySQL.

    Args:
        customer_id: Customer UUID

    Returns:
        JSONResponse with:
            - status: Operation status
            - customer: Complete customer profile with all measurements

    Raises:
        HTTPException: If customer not found
    """
    try:
        logger.info(f"Retrieving customer profile: {customer_id}")
        
        # Query customer from database
        customer = db.query(Customer).filter(Customer.id == customer_id).first()

        if not customer:
            logger.warning(f"Customer not found: {customer_id}")
            raise HTTPException(
                status_code=404,
                detail=f"Customer with ID '{customer_id}' not found"
            )

        # Get latest measurement
        latest_measurement = db.query(Measurement).filter(
            Measurement.customer_id == customer_id
        ).order_by(Measurement.created_at.desc()).first()

        customer_data = customer.to_dict()
        if latest_measurement:
            customer_data["latest_measurement"] = latest_measurement.to_dict()

        logger.info(f"Customer profile retrieved successfully: {customer_id}")

        return JSONResponse({
            "status": "ok",
            "customer": customer_data,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to retrieve customer data")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve customer data: {str(e)}")


@app.get("/customer/{customer_id}/history")
def customer_history(customer_id: str, db: Session = Depends(get_db)):
    """Get all measurement history for a customer from MySQL.

    Args:
        customer_id: Customer UUID

    Returns:
        JSONResponse with:
            - status: Operation status
            - history: List of measurement records
            - total_records: Total number of records

    Raises:
        HTTPException: If customer not found
    """
    try:
        logger.info(f"Retrieving customer history: {customer_id}")
        
        # Check customer exists
        customer = db.query(Customer).filter(Customer.id == customer_id).first()

        if not customer:
            logger.warning(f"Customer not found for history: {customer_id}")
            raise HTTPException(
                status_code=404,
                detail=f"Customer with ID '{customer_id}' not found"
            )

        # Get all measurements for this customer
        measurements = db.query(Measurement).filter(
            Measurement.customer_id == customer_id
        ).order_by(Measurement.created_at.desc()).all()

        history = [m.to_dict() for m in measurements]
        
        logger.info(f"Customer history retrieved: {customer_id}, {len(history)} records")
        
        return JSONResponse({
            "status": "ok",
            "customer": customer.to_dict(),
            "history": history,
            "total_records": len(history),
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to retrieve customer history")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve customer history: {str(e)}")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to retrieve customer history")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve customer history: {str(e)}")


@app.get("/favicon.ico")
def favicon():
    """Serve favicon.
    
    Returns:
        FileResponse with favicon.ico or 204 No Content
    """
    path = os.path.join(STATIC_DIR, "favicon.ico")
    if os.path.exists(path):
        return FileResponse(path)
    else:
        # Return 204 No Content instead of 404 for missing favicon
        from fastapi.responses import Response
        return Response(status_code=204)


# ============================================================================
# PREDICT ENDPOINTS
# ============================================================================

@app.post("/predict/pose")
async def predict_pose(image: UploadFile = File(...)):
    """Extract pose landmarks from an image."""
    try:
        logger.info("Pose prediction requested")
        image_bytes = await image.read()
        landmarks = pose_model.extract_pose_from_image(image_bytes)

        if not landmarks.get("landmarks"):
            logger.warning("Pose detection failed")
            raise HTTPException(
                status_code=400,
                detail="Could not detect pose in image. Ensure the person is fully visible."
            )

        logger.info("Pose prediction successful")
        return JSONResponse({
            "status": "ok",
            "landmarks": landmarks,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Pose prediction failed")
        raise HTTPException(status_code=500, detail=f"Pose prediction failed: {str(e)}")


@app.post("/predict/measure")
async def predict_measure(image: UploadFile = File(...), known_height_cm: Optional[float] = Form(None)):
    """Estimate measurements from an image."""
    try:
        logger.info("Measurement prediction requested")
        image_bytes = await image.read()
        landmarks = pose_model.extract_pose_from_image(image_bytes)

        if not landmarks.get("landmarks"):
            logger.warning("Pose detection failed for measurement prediction")
            raise HTTPException(
                status_code=400,
                detail="Could not detect pose in image. Ensure the person is fully visible."
            )

        # Perform measurement estimation
        calibration = CameraCalibration(known_distance_m=1.5)
        calib_data = calibration.calibrate_from_height(
            landmarks["landmarks"],
            known_height_cm=known_height_cm,
        )

        extractor = TailorMeasurementExtractor(calibration_data=calib_data)
        measurements = extractor.extract_all_measurements(
            landmarks_front=landmarks["landmarks"],
        )

        # Add units field based on whether height was provided
        measurements["units"] = "cm" if known_height_cm else "px"
        
        # For compatibility with tests, extract shoulder width if available
        # Try different possible keys for shoulder width
        shoulder_width = None
        if "torso" in measurements:
            torso = measurements["torso"]
            # Try various possible shoulder measurement keys
            shoulder_width = (torso.get("shoulder_width_cm") or 
                            torso.get("shoulder_width") or
                            torso.get("shoulder_span_cm") or
                            torso.get("shoulder_span"))
        
        if shoulder_width:
            measurements["shoulder_width"] = shoulder_width
        else:
            # If no shoulder measurement found, add an error for test compatibility
            measurements["error"] = "Shoulder width measurement not available"

        logger.info("Measurement prediction successful")
        return JSONResponse({
            "status": "ok",
            "measurements": measurements,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Measurement prediction failed")
        raise HTTPException(status_code=500, detail=f"Measurement prediction failed: {str(e)}")


@app.post("/save_measurements")
async def save_measurements(request: Request, db: Session = Depends(get_db)):
    """Save measurements to MySQL database."""
    try:
        payload = await request.json()
        measurements = payload.get("measurements")
        meta = payload.get("meta", {})

        if not measurements:
            logger.warning("Missing measurements in payload")
            raise HTTPException(
                status_code=400,
                detail="Missing 'measurements' key in payload."
            )

        # Create a record in database
        record_id = str(uuid.uuid4())
        record = MeasurementRecord(
            id=record_id,
            measurements=measurements,
            meta=meta,
        )
        
        db.add(record)
        db.commit()

        logger.info(f"Measurements saved to MySQL: {record_id}")
        return JSONResponse({
            "status": "ok",
            "saved": record.to_dict(),
        })

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception("Failed to save measurements")
        raise HTTPException(status_code=500, detail=f"Failed to save measurements: {str(e)}")


@app.post("/tryon")
async def tryon(
    image: UploadFile = File(...),
    garment: UploadFile = File(None),
    height_cm: Optional[float] = Form(None),
    gender: Optional[str] = Form("neutral"),
):
    """Virtual try-on endpoint."""
    try:
        image_bytes = await image.read()
        
        # Create uploads directory if it doesn't exist
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Generate a unique filename for the output
        output_filename = f"tryon_{uuid.uuid4()}.jpg"
        output_path = uploads_dir / output_filename
        
        # For now, save the original image as the "try-on" result
        # In a real implementation, you would process the image and garment
        with open(output_path, "wb") as f:
            f.write(image_bytes)
        
        logger.info(f"Try-on completed for image: {image.filename}")
        if garment:
            logger.info(f"Garment provided: {garment.filename}")

        return JSONResponse({
            "status": "ok",
            "output": f"/uploads/{output_filename}",
        })

    except Exception as e:
        logger.exception("Failed during virtual try-on")
        raise HTTPException(status_code=500, detail=f"Failed during try-on: {str(e)}")


@app.post("/virtual-tryon")
async def virtual_tryon_ladies(
    user_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    garment_type: str = Form("jacket")
):
    """
    Virtual try-on endpoint for ladies wear (jackets, blouses, chudithars).
    Uses advanced pose detection and garment overlay.
    
    Args:
        user_image: User's photo
        garment_image: Garment photo  
        garment_type: Type of garment ('jacket' or 'churidar')
    
    Returns:
        JSON with success status and result image URL
    """
    import cv2
    import numpy as np
    from models.viton import VirtualTryOnEngine
    
    try:
        logger.info(f"Virtual try-on request: garment_type={garment_type}")
        
        # Read uploaded images
        user_bytes = await user_image.read()
        garment_bytes = await garment_image.read()
        
        # Convert to numpy arrays
        user_array = np.frombuffer(user_bytes, np.uint8)
        garment_array = np.frombuffer(garment_bytes, np.uint8)
        
        # Keep user as BGR; keep garment alpha if provided (e.g., PNG)
        user_img = cv2.imdecode(user_array, cv2.IMREAD_COLOR)
        garment_img = cv2.imdecode(garment_array, cv2.IMREAD_UNCHANGED)
        
        if user_img is None:
            raise HTTPException(status_code=400, detail="Invalid user image format")
        
        if garment_img is None:
            raise HTTPException(status_code=400, detail="Invalid garment image format")
        
        # Process virtual try-on
        engine = VirtualTryOnEngine()
        success, result_img, message = engine.process_tryon(
            user_img, 
            garment_img, 
            garment_type
        )
        
        if not success:
            logger.error(f"Virtual try-on failed: {message}")
            return JSONResponse(
                content={
                    "success": False,
                    "message": message,
                    "result_image_url": None
                },
                status_code=400
            )
        
        # Save result image
        result_filename = f"tryon_{uuid.uuid4().hex[:12]}.jpg"
        result_path = os.path.join(UPLOAD_DIR, result_filename)
        
        cv2.imwrite(result_path, result_img)
        
        result_url = f"/uploads/{result_filename}"
        
        logger.info(f"Virtual try-on completed successfully: {result_url}")
        
        return JSONResponse(
            content={
                "success": True,
                "message": "Virtual try-on completed successfully",
                "result_image_url": result_url
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in virtual try-on: {str(e)}", exc_info=True)
        return JSONResponse(
            content={
                "success": False,
                "message": f"Processing error: {str(e)}",
                "result_image_url": None
            },
            status_code=500
        )


# ============================================================================
# LIST CUSTOMERS ENDPOINT
# ============================================================================

@app.get("/customers")
def list_customers(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """List all customers with pagination.

    Args:
        skip: Number of records to skip
        limit: Maximum number of records to return

    Returns:
        JSONResponse with list of customers
    """
    try:
        customers = db.query(Customer).offset(skip).limit(limit).all()
        total = db.query(Customer).count()
        
        return JSONResponse({
            "status": "ok",
            "customers": [c.to_dict() for c in customers],
            "total": total,
            "skip": skip,
            "limit": limit,
        })
    except Exception as e:
        logger.exception("Failed to list customers")
        raise HTTPException(status_code=500, detail=f"Failed to list customers: {str(e)}")


# ============================================================================
# APPLICATION STARTUP
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting {APP_NAME} v{APP_VERSION}")
    logger.info(f"Debug mode: {DEBUG}")
    uvicorn.run(
        "app:app",
        host=HOST,
        port=PORT,
        reload=DEBUG,
        log_level="debug" if DEBUG else "info"
    )
