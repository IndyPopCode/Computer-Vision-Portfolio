"""FastAI classification wrapper for live webcam inference.
This module loads a trained FastAI learner and overlays
prediction results onto each input frame."""

# How this module works:
# - Load a FastAI learner from the models folder.
# - Convert incoming OpenCV frames to RGB.
# - Predict class labels and confidence scores.
# - Render the prediction text on the input frame.

import cv2
import os
from fastai.vision.all import *
import numpy as np

class FastAIClassifier:
    def __init__(self, threshold=80.0):
        """
        Initializes the FastAI classification module and loads the model into memory.
        """
        print("[MODULE] Initializing FastAI Classifier...")
        self.threshold = threshold
        
        # Resolve the path to the trained FastAI model file.
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
        model_path = os.path.join(project_root, 'models', 'object_classifier.pkl')
        
        # Load the trained FastAI learner object from disk.
        self.learn = load_learner(model_path)

    def update(self, frame):
        """
        Processes a single frame, predicts the class, and draws the overlay.
        """
        # Convert BGR -> RGB for FastAI
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Predict
        pred, pred_idx, probs = self.learn.predict(img)
        confidence = float(probs[pred_idx]) * 100

        # Create text based on threshold
        if confidence > self.threshold:
            text = f"{pred} ({confidence:.1f}%)"
            color = (0, 255, 0) # Green
        else:
            text = "UNCERTAIN"
            color = (0, 0, 255) # Red

        # Put prediction on screen
        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )
        
        return frame