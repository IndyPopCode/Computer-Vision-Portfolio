"""Dwell time tracker.
Measures how long each identified person remains visible
and saves the dwell duration to a CSV log."""

# How this module works:
# - Load the YOLO model and open the webcam.
# - Track each person and remember when they first appear.
# - Calculate dwell time for every tracked ID.
# - Append dwell data to a CSV file for later analysis.

import cv2
import time
from ultralytics import YOLO
import pandas as pd
import os
from datetime import datetime
# Load model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Store first seen times
entry_times = {}

# Make sure the log folder exists before writing files.
os.makedirs("logs", exist_ok=True)

# Create a unique filename for this session's dwell time data.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

csv_file = f"logs/dwell_times_{timestamp}.csv"
# Create the CSV with a fixed header row.
df = pd.DataFrame(columns=[
    "timestamp",
    "track_id",
    "dwell_time"
])

df.to_csv(csv_file, index=False)   

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        classes=[0],
        verbose=False
    )

    boxes = results[0].boxes

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = box

            x1, y1, x2, y2 = map(int, box)

            # First time seeing this ID
            if track_id not in entry_times:
                entry_times[track_id] = time.time()

            # Calculate dwell time
            dwell_time = (
                time.time() - entry_times[track_id]
            )
            # Save dwell data
            dwell_data = pd.DataFrame([{
                "timestamp": datetime.now(),
                "track_id": track_id,
                "dwell_time": round(dwell_time, 2)
            }])

            # Append to CSV
            dwell_data.to_csv(
                csv_file,
                mode='a',
                header=False,
                index=False
            )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display ID and dwell time
            text = (
                f"ID {track_id} | "
                f"{dwell_time:.1f}s"
            )

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("Dwell Time Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()