from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import threading
from src.webcam import start_webcam, generate_frames,latest_metrics
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request

app = FastAPI(
    title="Driver Drowsiness Detection API",
    description="Real-Time Driver Drowsiness Detection using OpenCV, MediaPipe and CNN",
    version="1.0.0"
)
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")
# -----------------------------
# Global Process Variable

# -----------------------------

webcam_thread = None
running = False


# -----------------------------
# Home
# -----------------------------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# -----------------------------
# Health Check
# -----------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# -----------------------------
# Start Detection
# -----------------------------

@app.post("/start")
def start_detection():

    global webcam_thread, running

    if running:
        raise HTTPException(
            status_code=400,
            detail="Driver Detection is already running."
        )

    running = True

    webcam_thread = threading.Thread(
        target=start_webcam,
        daemon=True
    )

    webcam_thread.start()

    return {
        "message": "Driver Detection Started Successfully"
    }

# -----------------------------
# Stop Detection
# -----------------------------

@app.post("/stop")
def stop_detection():

    global running

    running = False

    return {
        "message": "Press 'Q' on the webcam window to stop detection."
    }
@app.get("/video")
def video_feed():

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

# -----------------------------
# API Information
# -----------------------------

@app.get("/info")
def info():

    return {

        "Project": "Driver Drowsiness Detection",

        "Framework": "FastAPI",

        "Computer Vision": "OpenCV + MediaPipe",

        "Deep Learning": "TensorFlow CNN",

        "Features": [

            "Eye Detection",

            "EAR",

            "MAR",

            "Head Pose",

            "Drowsiness Score",

            "Alarm System"

        ]
    }
@app.get("/metrics")
def get_metrics():
    return latest_metrics