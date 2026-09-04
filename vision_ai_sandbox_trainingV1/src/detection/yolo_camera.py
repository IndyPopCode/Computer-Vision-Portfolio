"""Simple YOLO camera script.
Loads the YOLO model, captures webcam frames,
and displays detection results in real time."""

# How this module works:
# - Load a YOLOv8 model from the models directory.
# - Open the webcam and capture frames.
# - Run the model on each frame and plot detections.
# - Display the annotated video output.

import cv2
import os
from ultralytics import YOLO

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'yolov8n.pt')

# Load pretrained YOLO model from the models folder.
model = YOLO(model_path)

# Open the default webcam stream.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

while True:

    # Capture a single webcam frame.
    ret, frame = cap.read()

    if not ret:
        break

    # Run the YOLO model on the current frame.
    results = model(frame)

    # Overlay detected bounding boxes and labels on the image.
    annotated_frame = results[0].plot()

    # Show frame
    cv2.imshow("YOLO Detection", annotated_frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()