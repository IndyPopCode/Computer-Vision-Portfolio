"""YOLO tracking example.
Loads a YOLO model, tracks objects in webcam frames,
and displays current and unique person counts."""

# How this module works:
# - Load the YOLO model from the models directory.
# - Capture webcam frames and run tracker inference.
# - Draw tracking results and show the annotated frame.
# - Use tracked IDs to compute unique person statistics.

import cv2
import os
from ultralytics import YOLO

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'yolov8n.pt')

# Load YOLO model
model = YOLO(model_path)

# Open the webcam capture device.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

while True:

    # Grab a frame from the webcam.
    ret, frame = cap.read()

    if not ret:
        break

    # Track objects in the current frame using the YOLO tracker.
    results = model.track(
        frame,
        persist=True,
        verbose=False
    )

    # Draw tracking results
    annotated_frame = results[0].plot()

    # Show frame
    cv2.imshow("YOLO Tracking", annotated_frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()