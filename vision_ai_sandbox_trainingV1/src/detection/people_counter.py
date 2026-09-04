"""People counting and tracking script.
Uses YOLO to detect people on webcam frames,
tracks unique IDs, and displays counts.
"""

# How this module works:
# - Load a YOLOv8 model and open the webcam.
# - Detect and track people in every frame.
# - Count current visible people and total unique IDs.
# - Draw the tracking overlay and show counts on screen.

import cv2
import os
from ultralytics import YOLO

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'yolov8n.pt')

# Load YOLO model
model = YOLO(model_path)

# Open webcam
cap = cv2.VideoCapture(0)

# Store IDs that have been seen so far.
seen_ids = set()

while True:

    # Read a frame from the webcam.
    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO tracking on the frame. We restrict detection to people only.
    results = model.track(
        frame,
        persist=True,
        classes=[0],   # Only detect PERSON class
        verbose=False
    )

    boxes = results[0].boxes

    current_people = 0

    # Check detections
    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)

        current_people = len(ids)

        for track_id in ids:
            seen_ids.add(track_id)

    # Draw tracking visuals
    annotated_frame = results[0].plot()

    # Analytics text
    total_unique = len(seen_ids)

    cv2.putText(
        annotated_frame,
        f"Current People: {current_people}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Total Unique People: {total_unique}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # Show window
    cv2.imshow("People Analytics", annotated_frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()