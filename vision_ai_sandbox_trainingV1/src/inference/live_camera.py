"""Live prediction loop using a FastAI-trained object classifier.
This script opens the webcam, uses a trained classifier to
predict objects in each frame, and overlays the prediction
and confidence score on the displayed video."""

# How this module works:
# - Load a trained FastAI learner from the models directory.
# - Open the webcam and capture each frame.
# - Convert the frame to RGB and run the model prediction.
# - Display the predicted label and confidence on the video.

import cv2
import os
from fastai.vision.all import *
import numpy as np

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'object_classifier.pkl')

# Load trained FastAI model from the project models folder.
learn = load_learner(model_path)

# Open the default webcam device.
cap = cv2.VideoCapture(0)

# If the camera cannot be opened, stop the script.
if not cap.isOpened():
    print("Could not open webcam")
    exit()

while True:

    # Capture a single frame from the webcam.
    ret, frame = cap.read()

    if not ret:
        break

    # FastAI expects RGB images, but OpenCV provides BGR.
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run image classification on the current frame.
    pred, pred_idx, probs = learn.predict(img)

    # Convert model confidence to a percentage.
    confidence = float(probs[pred_idx]) * 100

    # Create text
    if confidence > 80:
        text = f"{pred} ({confidence:.1f}%)"
    else:
        text = "UNCERTAIN"

    # Put prediction on screen
    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show webcam
    cv2.imshow("Vision AI Camera", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()