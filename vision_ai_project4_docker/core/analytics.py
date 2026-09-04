"""
VisionAI Safety Analytics Engine (Project 3)
--------------------------------------------
Stateful tracking and parsing of YOLO bounding boxes for safety compliance.
Modified: Helmet-only mandatory compliance rules.
"""
# core/analytics.py
import os
import csv
import cv2
from datetime import datetime
from config import BASE_DIR, CONFIDENCE_THRESHOLD

class SafetyAnalytics:
    def __init__(self):
        self.total_violations = 0
        
        # --- NEW: Storage Architecture ---
        self.log_dir = os.path.join(BASE_DIR, "logs")
        self.img_dir = os.path.join(self.log_dir, "violations")
        self.csv_path = os.path.join(self.log_dir, "safety_log.csv")
        self.cooldown_timer = 0  # Prevents logging spam
        
        # Create the folders if they don't exist
        os.makedirs(self.img_dir, exist_ok=True)
        
        # Initialize the CSV file with headers if it is brand new
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Total Workers", "Compliant", "Violations", "Evidence File"])

    def analyze_frame(self, results, annotated_frame):
        """
        Parses bounding boxes, calculates safety compliance, and manages the Black Box logger.
        """
        boxes = results[0].boxes
        names = results[0].names
        
        frame_people, frame_helmets = 0, 0

        for box in boxes:
            label = names[int(box.cls[0])].lower()
            confidence = float(box.conf[0])

            if "person" in label and confidence >= CONFIDENCE_THRESHOLD:
                frame_people += 1
            elif "helmet" in label and confidence >= CONFIDENCE_THRESHOLD:
                frame_helmets += 1

        if frame_people > 0:
            frame_violations = max(0, frame_people - frame_helmets)
            frame_compliant = frame_people - frame_violations
            compliance_rate = f"{int((frame_compliant / frame_people) * 100)}%"
        else:
            frame_violations = 0
            frame_compliant = 0
            compliance_rate = "100%"

        # --- NEW: The Black Box Logging Logic ---
        if frame_violations > 0:
            if self.cooldown_timer <= 0:
                # 1. Generate a clean, Windows-safe timestamp string
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                img_filename = f"violation_{timestamp}.jpg"
                img_filepath = os.path.join(self.img_dir, img_filename)
                
                # 2. Save the image to the hard drive (with the AI bounding boxes drawn on it)
                cv2.imwrite(img_filepath, annotated_frame)
                
                # 3. Append a new row to our CSV database
                with open(self.csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp, frame_people, frame_compliant, frame_violations, img_filename])
                
                # 4. Trigger the Cooldown (Wait ~50 frames before taking another picture)
                self.cooldown_timer = 50 
            else:
                self.cooldown_timer -= 1  # Tick down the cooldown
        else:
            # If the screen is clear of violations, reset the cooldown instantly
            self.cooldown_timer = 0

        return {
            "total_people": frame_people,
            "compliant_workers": frame_compliant,
            "violations": frame_violations,
            "compliance_rate": compliance_rate
        }