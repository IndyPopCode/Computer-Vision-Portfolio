"""Live activity monitor using YOLO tracking.
Monitors movement of detected people and displays active vs idle counts."""

# How this module works:
# - Load a YOLO model and capture webcam frames.
# - Track people and calculate movement distance each frame.
# - Increment active or idle counters based on movement.
# - Display the counts directly on the video feed.

import cv2
import math
import os
from ultralytics import YOLO

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'yolov8n.pt')

# Load model
model = YOLO(model_path)

# Open the default webcam device.
cap = cv2.VideoCapture(0)

# Store the previous center location for each tracked person.
previous_positions = {}

# Counters for the current frame.
active_count = 0
idle_count = 0

# Movement threshold to separate active vs idle behavior.
MOVEMENT_THRESHOLD = 30

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Run tracking
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        verbose=False
    )

    boxes = results[0].boxes

    # Reset counters each frame
    active_count = 0
    idle_count = 0

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = box

            # Calculate center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            current_position = (center_x, center_y)

            # First appearance
            if track_id not in previous_positions:
                previous_positions[track_id] = current_position
                continue

            # Previous position
            prev_x, prev_y = previous_positions[track_id]

            # Distance moved
            distance = math.sqrt(
                (center_x - prev_x) ** 2 +
                (center_y - prev_y) ** 2
            )

            # Activity logic
            # Use movement distance to determine whether the person is active.
            if distance > MOVEMENT_THRESHOLD:
                MOVEMENT_THRESHOLD = 10
                active_count += 1
                status = "ACTIVE"
                color = (0, 255, 0)

            else:
                idle_count += 1
                status = "IDLE"
                color = (0, 0, 255)

            # Update position
            previous_positions[track_id] = current_position

            # Draw status
            cv2.putText(
                frame,
                f"ID {track_id}: {status}",
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # Show analytics
    cv2.putText(
        frame,
        f"Active: {active_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Idle: {idle_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # Display frame
    cv2.imshow("Activity Monitor", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()