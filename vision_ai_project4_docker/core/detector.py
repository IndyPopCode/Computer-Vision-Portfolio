# core/detector.py
import cv2
from ultralytics import YOLO
from .analytics import SafetyAnalytics
import config

class PPEDetector:
    def __init__(self):
        print("[SYSTEM] Loading Neural Network...")
        self.model = YOLO(config.MODEL_PATH)
        self.analytics = SafetyAnalytics()
        self.latest_metrics = {
            "total_people": 0,
            "compliant_workers": 0,
            "violations": 0,
            "compliance_rate": "100%"
        }

    def process_video_stream(self):
        """Generator function handling the camera hardware and inference."""
        cap = cv2.VideoCapture("test_video.mp4")
        
        while True:
            success, frame = cap.read()
            if not success:
                break
                
            results = self.model(frame, conf=0.4, verbose=False)
            
            # 1. Draw the AI boxes on the frame FIRST
            annotated_frame = results[0].plot()

            # 2. Pass BOTH the math results AND the picture to the analytics engine
            self.latest_metrics = self.analytics.analyze_frame(results, annotated_frame)

            # 3. Compress and send to the browser
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                   
        cap.release()