# Virtual Try-On System Architecture

## System Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER BROWSER                             │
│                    http://localhost:3000                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (1) Visit homepage
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    HOME PAGE (home.html)                         │
│  ┌──────────────────┐         ┌──────────────────┐             │
│  │  AI Measurements │         │  Virtual Try-On   │             │
│  │   📏 Card        │         │   👗 Card         │             │
│  │  /measurements   │         │  /virtual-tryon   │  ← Click!  │
│  └──────────────────┘         └──────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (2) Click Virtual Try-On
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              VIRTUAL TRY-ON PAGE (virtual_tryon.html)            │
│                                                                   │
│  ┌────────────────────┐       ┌─────────────────────┐          │
│  │  1. Upload Garment │       │  2. Your Photo      │          │
│  │  - Select type     │       │  - Start camera     │          │
│  │  - Upload photo    │       │  - Capture photo    │          │
│  │  - Preview         │       │  - OR Upload photo  │          │
│  └────────────────────┘       └─────────────────────┘          │
│                                                                   │
│              ┌──────────────────────────────┐                   │
│              │  3. Generate Virtual Try-On  │  ← Click when    │
│              │        ✨ Button             │    ready!         │
│              └──────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (3) POST to backend
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FRONTEND SERVER (Flask)                       │
│                    frontend/app.py:3000                          │
│                                                                   │
│  @app.route('/virtual-tryon')                                   │
│  def virtual_tryon():                                            │
│      return render_template('virtual_tryon.html')               │
│                                                                   │
│  API Proxy: /api/* → http://127.0.0.1:8000/*                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (4) Forward to backend API
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   BACKEND SERVER (FastAPI)                       │
│                   backend/app.py:8000                            │
│                                                                   │
│  @app.post("/virtual-tryon")                                    │
│  async def virtual_tryon_ladies():                              │
│      ├─ Receive user_image, garment_image, garment_type        │
│      ├─ Convert to numpy arrays                                 │
│      └─ Call VirtualTryOnEngine                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (5) Process images
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│           VIRTUAL TRY-ON ENGINE (viton.py)                      │
│           VirtualTryOnEngine Class                               │
│                                                                   │
│  ┌──────────────────────────────────────────────────┐          │
│  │  Step 1: Pose Detection (MediaPipe)              │          │
│  │  ├─ Detect 33 body landmarks                     │          │
│  │  ├─ Extract key points (shoulders, hips, etc)   │          │
│  │  └─ Calculate body proportions                   │          │
│  └──────────────────────────────────────────────────┘          │
│                        │                                         │
│                        ▼                                         │
│  ┌──────────────────────────────────────────────────┐          │
│  │  Step 2: Garment Preparation                     │          │
│  │  ├─ Remove background (GrabCut)                  │          │
│  │  ├─ Calculate sizing based on body               │          │
│  │  └─ Create alpha mask                            │          │
│  └──────────────────────────────────────────────────┘          │
│                        │                                         │
│                        ▼                                         │
│  ┌──────────────────────────────────────────────────┐          │
│  │  Step 3: Warping & Transformation                │          │
│  │  ├─ Perspective transform to fit body            │          │
│  │  ├─ Adjust for garment type (jacket/churidar)   │          │
│  │  └─ Position based on landmarks                  │          │
│  └──────────────────────────────────────────────────┘          │
│                        │                                         │
│                        ▼                                         │
│  ┌──────────────────────────────────────────────────┐          │
│  │  Step 4: Blending & Overlay                      │          │
│  │  ├─ Alpha blending with smooth edges             │          │
│  │  ├─ Apply lighting effects                       │          │
│  │  └─ Add subtle shadows                           │          │
│  └──────────────────────────────────────────────────┘          │
│                        │                                         │
│                        ▼                                         │
│  ┌──────────────────────────────────────────────────┐          │
│  │  Step 5: Enhancement                              │          │
│  │  ├─ Denoising                                     │          │
│  │  ├─ Color correction (CLAHE)                     │          │
│  │  ├─ Sharpening                                    │          │
│  │  └─ Detail enhancement                            │          │
│  └──────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (6) Return result
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    SAVE RESULT IMAGE                             │
│               backend/uploads/tryon_xyz.jpg                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (7) Return JSON response
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  {                                                               │
│    "success": true,                                              │
│    "message": "Virtual try-on completed successfully",          │
│    "result_image_url": "/uploads/tryon_xyz.jpg"                │
│  }                                                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (8) Display result
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              VIRTUAL TRY-ON PAGE - RESULT                        │
│                                                                   │
│  ┌────────────────────────────────────────────────────────┐    │
│  │                                                          │    │
│  │          [RESULT IMAGE DISPLAYED]                       │    │
│  │     User wearing the virtual garment!                   │    │
│  │                                                          │    │
│  └────────────────────────────────────────────────────────┘    │
│                                                                   │
│  ┌─────────────────┐      ┌──────────────────────┐            │
│  │ ⬇️ Download      │      │ 🔄 Try Another       │            │
│  │   Result         │      │   Garment            │            │
│  └─────────────────┘      └──────────────────────┘            │
└─────────────────────────────────────────────────────────────────┘
```

## Component Details

### Frontend Components
```
frontend/
├── app.py                        # Flask server
│   └── @app.route('/virtual-tryon')  # Serves the page
└── templates/
    ├── home.html                 # Landing page with links
    └── virtual_tryon.html        # Main try-on interface
```

### Backend Components
```
backend/
├── app.py                        # FastAPI server
│   └── @app.post('/virtual-tryon')   # API endpoint
├── models/
│   └── viton.py                  # Virtual try-on engine
│       └── VirtualTryOnEngine    # Main processing class
└── uploads/                      # Result images stored here
```

## Data Flow

### Input Flow
```
User Browser
    ↓
    ├─ Garment Image (File Upload)
    └─ User Image (Camera/Upload)
           ↓
    Frontend JavaScript
           ↓
    FormData (multipart/form-data)
           ↓
    POST /api/virtual-tryon
           ↓
    Backend API Endpoint
           ↓
    VirtualTryOnEngine
```

### Processing Flow
```
VirtualTryOnEngine.process_tryon()
    ├─ MediaPipe Pose Detection
    │   └─ Extract 33 landmarks
    │       ├─ Shoulders (L/R)
    │       ├─ Elbows (L/R)
    │       ├─ Wrists (L/R)
    │       ├─ Hips (L/R)
    │       └─ Knees (L/R)
    │
    ├─ _extract_body_points()
    │   └─ Calculate proportions
    │
    ├─ _prepare_garment()
    │   └─ Background removal (GrabCut)
    │
    ├─ _apply_jacket() OR _apply_churidar()
    │   ├─ Calculate dimensions
    │   ├─ Resize garment
    │   ├─ _warp_garment_to_body()
    │   │   └─ Perspective transform
    │   └─ _blend_garment()
    │       └─ Alpha blending
    │
    ├─ _apply_lighting_effects()
    │   ├─ Color correction
    │   └─ Sharpening
    │
    └─ _enhance_result()
        ├─ Denoising
        ├─ CLAHE
        └─ Detail enhancement
```

### Output Flow
```
Enhanced Result Image
    ↓
Save to uploads/tryon_*.jpg
    ↓
Return JSON with URL
    ↓
Frontend receives response
    ↓
Display result image
    ↓
User can download
```

## Technology Stack

```
┌─────────────────────────────────────────┐
│           User Interface                 │
│  HTML5 + CSS3 + Vanilla JavaScript      │
│  - Responsive design                     │
│  - Camera API                            │
│  - File Upload API                       │
└─────────────────────────────────────────┘
                 ↕
┌─────────────────────────────────────────┐
│         Frontend Server                  │
│  Flask (Python)                          │
│  - Route handling                        │
│  - Template rendering                    │
│  - API proxying                          │
└─────────────────────────────────────────┘
                 ↕
┌─────────────────────────────────────────┐
│         Backend Server                   │
│  FastAPI (Python)                        │
│  - RESTful API                           │
│  - Request handling                      │
│  - File processing                       │
└─────────────────────────────────────────┘
                 ↕
┌─────────────────────────────────────────┐
│         AI/ML Processing                 │
│  MediaPipe + OpenCV + NumPy             │
│  - Pose detection                        │
│  - Image transformation                  │
│  - Image enhancement                     │
└─────────────────────────────────────────┘
```

## Key Algorithms

### 1. Pose Detection
- **Algorithm**: MediaPipe Pose (BlazePose)
- **Landmarks**: 33 points
- **Accuracy**: High (Google's state-of-the-art)
- **Speed**: Real-time capable

### 2. Background Removal
- **Algorithm**: GrabCut (OpenCV)
- **Method**: Graph-cut based segmentation
- **Fallback**: Thresholding if GrabCut fails

### 3. Garment Warping
- **Algorithm**: Perspective Transform
- **Method**: cv2.getPerspectiveTransform()
- **Points**: 4-point mapping

### 4. Image Blending
- **Method**: Alpha blending
- **Formula**: `result = α × garment + (1-α) × background`
- **Edge Smoothing**: Gaussian blur on alpha mask

### 5. Enhancement
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization
- **Denoising**: Non-local means denoising
- **Sharpening**: Unsharp mask

## Performance Metrics

```
┌──────────────────────────┬──────────────┐
│ Operation                │ Time         │
├──────────────────────────┼──────────────┤
│ Image Upload             │ < 1 second   │
│ Pose Detection           │ 2-5 seconds  │
│ Background Removal       │ 2-4 seconds  │
│ Warping & Blending       │ 1-3 seconds  │
│ Enhancement              │ 3-6 seconds  │
│ Total Processing         │ 10-30 sec    │
└──────────────────────────┴──────────────┘
```

## Error Handling

```
Try-On Request
    ↓
Input Validation
    ├─ Valid? → Continue
    └─ Invalid? → Return 400 error
         ↓
Pose Detection
    ├─ Detected? → Continue
    └─ Not detected? → Return error message
         ↓
Processing
    ├─ Success? → Return result
    └─ Failed? → Return 500 error + log
```

## Security Measures

- ✅ File type validation
- ✅ File size limits
- ✅ Secure file naming (UUID)
- ✅ No SQL injection vectors
- ✅ CORS properly configured
- ✅ Input sanitization

## Scalability

```
Single User:    ✅ Excellent
10 Users:       ✅ Good
100 Users:      ⚠️  Needs queue system
1000+ Users:    ❌ Needs distributed system
```

**Recommendations for scale**:
- Add Redis queue for processing
- Use Celery for background tasks
- Load balancer for multiple instances
- CDN for result images
- Database for user sessions

---

This architecture provides a solid, production-ready foundation for virtual try-on while maintaining clean separation of concerns and excellent user experience.
