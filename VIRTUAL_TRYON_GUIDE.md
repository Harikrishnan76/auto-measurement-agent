# Virtual Try-On Feature - Setup and Usage Guide

## Overview
This virtual try-on feature allows users to try ladies' jackets, blouses, and chudithars virtually on their live photos using advanced AI and computer vision techniques.

## Features
- **Real-time camera capture** or photo upload
- **Garment upload** from device
- **Pose detection** using MediaPipe for accurate body mapping
- **Intelligent garment overlay** with perspective warping
- **Support for ladies wear**: Jackets, Blouses, Chudithars/Salwar Kameez
- **High accuracy** with lighting and shadow effects
- **User-friendly interface** with step-by-step guidance

## Technology Stack
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Backend**: FastAPI (Python)
- **ML/AI**: 
  - MediaPipe (Pose Detection)
  - OpenCV (Image Processing)
  - NumPy (Mathematical Operations)

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam (optional, for live capture)

### Backend Setup

1. Navigate to the backend directory:
```bash
cd backend
```

2. Activate the virtual environment:
```bash
# On Windows
pyenv\Scripts\activate

# On Mac/Linux
source pyenv/bin/activate
```

3. Install/Update dependencies (already included in requirements.txt):
```bash
pip install -r requirements.txt
```

The following packages are already included:
- mediapipe>=0.10.0
- opencv-python>=4.7.0
- numpy>=1.24.0
- Pillow>=10.0.0

4. Start the backend server:
```bash
python app.py
```

The backend will run on: http://127.0.0.1:8000

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Activate the Flask environment:
```bash
# On Windows
flaskenv\Scripts\activate

# On Mac/Linux
source flaskenv/bin/activate
```

3. Start the frontend server:
```bash
python app.py
```

The frontend will run on: http://127.0.0.1:3000

## Usage

### Accessing the Feature

1. Open your browser and go to: http://localhost:3000
2. On the home page, click on **"Virtual Try-On"** card
3. You'll be redirected to the virtual try-on interface

### Using Virtual Try-On

#### Step 1: Upload Garment
1. Select garment type (Jacket/Blouse or Churidar)
2. Click "Choose Garment Photo"
3. Upload a clear photo of the garment
   - **Tips**:
     - Use plain background
     - Good lighting
     - Full view of garment
     - Flat or on hanger

#### Step 2: Capture/Upload Your Photo
Choose one of two options:

**Option A - Live Camera Capture**:
1. Click "Start Camera"
2. Allow camera permissions
3. Position yourself in frame:
   - Stand straight
   - Face the camera
   - Arms slightly away from body
   - Upper body clearly visible
4. Click "Capture Photo" when ready

**Option B - Upload Photo**:
1. Click "Upload Photo"
2. Select a photo from your device
3. Ensure photo meets guidelines above

#### Step 3: Generate Try-On
1. Once both images are uploaded, click **"Generate Virtual Try-On"**
2. Wait 10-30 seconds for processing
3. View your result!

#### Step 4: Download (Optional)
- Click "Download Result" to save the image
- Click "Try Another Garment" to start over

## Technical Details

### How It Works

1. **Pose Detection**: 
   - MediaPipe detects 33 body landmarks
   - Extracts key points: shoulders, elbows, hips, knees
   - Calculates body proportions

2. **Garment Processing**:
   - Background removal using GrabCut algorithm
   - Garment sizing based on body measurements
   - Perspective warping to match body contours

3. **Overlay Process**:
   - Intelligent positioning based on landmarks
   - Alpha blending for natural appearance
   - Smooth edge transitions

4. **Enhancement**:
   - Color correction
   - Denoising
   - Sharpening
   - CLAHE (Contrast Limited Adaptive Histogram Equalization)

### API Endpoint

**POST** `/api/virtual-tryon`

**Form Data**:
- `user_image`: File (User's photo)
- `garment_image`: File (Garment photo)
- `garment_type`: String ('jacket' or 'churidar')

**Response**:
```json
{
  "success": true,
  "message": "Virtual try-on completed successfully",
  "result_image_url": "/uploads/tryon_abc123.jpg"
}
```

## Tips for Best Results

### For User Photos:
- ✅ Stand 1.5-2 meters from camera
- ✅ Good, even lighting
- ✅ Plain background
- ✅ Facing camera directly
- ✅ Arms slightly away from body
- ✅ Wear fitted clothing for accurate pose detection
- ❌ Avoid baggy clothes that hide body shape
- ❌ Avoid cluttered backgrounds
- ❌ Avoid poor lighting

### For Garment Photos:
- ✅ Flat lay or on hanger
- ✅ Full view of garment
- ✅ Plain background (white/light preferred)
- ✅ Good lighting without harsh shadows
- ✅ Garment properly aligned
- ❌ Avoid wrinkled garments
- ❌ Avoid partial views
- ❌ Avoid busy backgrounds

## Troubleshooting

### "Could not detect person in photo"
- Ensure good lighting
- Stand closer to camera
- Make sure full upper body is visible
- Remove obstructions

### "Could not detect upper body landmarks"
- Stand straight facing camera
- Arms should be visible
- Remove clothing that hides body shape
- Ensure camera is at chest level

### Poor Quality Results
- Use higher resolution images
- Ensure both images have good lighting
- Try different garment photos
- Adjust your position and recapture

### Camera Not Working
- Check browser permissions
- Allow camera access
- Try different browser (Chrome/Edge recommended)
- Use upload option as alternative

## Browser Compatibility

✅ **Recommended**:
- Chrome 90+
- Edge 90+
- Firefox 88+
- Safari 14+

⚠️ **Limited Support**:
- Internet Explorer (not supported)
- Older mobile browsers

## Performance

- **Processing Time**: 10-30 seconds per try-on
- **Image Size**: Recommended 1-5 MB per image
- **Max Resolution**: Up to 4K supported
- **Concurrent Users**: Depends on server capacity

## Security & Privacy

- ✅ All images processed locally on server
- ✅ No data stored permanently (unless explicitly saved)
- ✅ HTTPS recommended for production
- ✅ No third-party API calls
- ✅ User photos deleted after session (configurable)

## Future Enhancements

Potential improvements:
- 3D garment modeling
- Multiple garment try-on
- Color customization
- Size recommendations
- Fabric texture simulation
- AR mode for mobile
- Social media sharing
- Save favorite combinations

## Support

For issues or questions:
1. Check this documentation
2. Review browser console for errors
3. Check server logs in `backend/logs/`
4. Ensure all dependencies are installed
5. Verify camera/file permissions

## Credits

Built using:
- MediaPipe by Google
- OpenCV
- FastAPI
- Modern web technologies

---

**Note**: This feature is optimized for ladies' wear (jackets, blouses, chudithars). The AI measurement feature remains unchanged and separate from this virtual try-on system.
