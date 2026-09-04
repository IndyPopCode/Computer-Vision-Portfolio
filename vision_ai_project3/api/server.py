"""
VisionAI Production Server (Project 3)
--------------------------------------
FastAPI backend streaming low-latency YOLO inference via Multipart HTTP.
"""
# api/server.py
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from core.detector import PPEDetector
import os
import config

app = FastAPI()
detector = PPEDetector()

@app.get("/")
def home():
    """Reads the external HTML file and serves it to the browser."""
    html_path = os.path.join(config.BASE_DIR, "ui", "index.html")
    
    with open(html_path, "r", encoding="utf-8") as file:
        return HTMLResponse(content=file.read())
@app.get("/video_feed")
def video_feed():
    return StreamingResponse(detector.process_video_stream(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/metrics")
def get_metrics():
    return JSONResponse(content=detector.latest_metrics)