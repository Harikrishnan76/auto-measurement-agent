# Quick Start Guide - Virtual Try-On Feature

## Starting the Application

### 1. Start Backend Server (Terminal 1)

```bash
# Navigate to backend
cd c:\Users\harik\Auto-measurement-agent\backend

# Activate virtual environment
pyenv\Scripts\activate

# Start FastAPI server
python app.py
```

**Backend URL**: http://127.0.0.1:8000

### 2. Start Frontend Server (Terminal 2)

```bash
# Navigate to frontend
cd c:\Users\harik\Auto-measurement-agent\frontend

# Activate Flask environment
flaskenv\Scripts\activate

# Start Flask server
python app.py
```

**Frontend URL**: http://127.0.0.1:3000

## Accessing Virtual Try-On

1. Open browser: http://localhost:3000
2. Click on **"Virtual Try-On"** card on the home page
3. Follow the on-screen instructions

## Quick Test

### Test Images You Can Use:
- **User Photo**: Take a selfie or use any photo where you're standing straight, facing camera
- **Garment Photo**: Take a photo of any jacket, blouse, or churidar on a plain background

### Steps:
1. Select garment type (Jacket/Blouse or Churidar)
2. Upload garment photo
3. Either start camera and capture, or upload your photo
4. Click "Generate Virtual Try-On"
5. Wait 10-30 seconds
6. View and download result!

## What's Working

✅ Virtual try-on page with beautiful UI
✅ Camera capture and photo upload
✅ Garment upload with preview
✅ MediaPipe pose detection
✅ Intelligent garment overlay
✅ Perspective warping for natural fit
✅ Image enhancement and smoothing
✅ Download results
✅ AI Measurements page (unchanged)

## Important Notes

- **AI Measurements**: The existing AI measurement feature is completely untouched and works as before at `/measurements`
- **Virtual Try-On**: New feature accessible at `/virtual-tryon`
- **Both features work independently**

## Troubleshooting

### If backend won't start:
```bash
# Check if port 8000 is in use
netstat -ano | findstr :8000

# Install missing dependencies
pip install -r requirements.txt
```

### If frontend won't start:
```bash
# Check if port 3000 is in use
netstat -ano | findstr :3000

# Try different port
set PORT=3001
python app.py
```

### If camera doesn't work:
- Use the "Upload Photo" option instead
- Check browser permissions
- Try Chrome or Edge browser

## For Best Results

**User Photo**:
- Stand 1.5-2m from camera
- Good lighting
- Plain background
- Face camera directly
- Arms slightly away from body

**Garment Photo**:
- Flat or on hanger
- Plain background
- Full view of garment
- Good lighting
- No wrinkles

---

**Need more help?** Check VIRTUAL_TRYON_GUIDE.md for detailed documentation.
