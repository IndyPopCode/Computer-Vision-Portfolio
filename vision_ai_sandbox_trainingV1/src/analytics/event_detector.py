"""Event detection system.
Tracks movement to determine whether activity has started or stopped
and prints event messages when the state changes."""

# How this module works:
# - Load YOLO tracking and capture webcam frames.
# - Monitor whether tracked people are moving or stationary.
# - Detect transitions between active and inactive states.
# - Print start/stop event messages to the console.

import cv2
import math
from datetime import datetime
from ultralytics import YOLO

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Store the last known center position for each tracked person.
previous_positions = {}

# Distance threshold in pixels for activity detection.
MOVEMENT_THRESHOLD = 30

# Track whether the scene was active in the previous frame.
previous_active = False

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

    active_count = 0
    idle_count = 0

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = box

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            current_position = (center_x, center_y)

            if track_id not in previous_positions:
                previous_positions[track_id] = current_position
                continue

            prev_x, prev_y = previous_positions[track_id]

            distance = math.sqrt(
                (center_x - prev_x) ** 2 +
                (center_y - prev_y) ** 2
            )

            if distance > MOVEMENT_THRESHOLD:
                active_count += 1
                status = "ACTIVE"
                color = (0, 255, 0)

            else:
                idle_count += 1
                status = "IDLE"
                color = (0, 0, 255)

            previous_positions[track_id] = current_position

            cv2.putText(
                frame,
                f"{status}",
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # Current system state
    current_active = active_count > 0

    # Detect events
    if current_active and not previous_active:

        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] "
            f"EVENT: Activity Started"
        )

    if not current_active and previous_active:

        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] "
            f"EVENT: Activity Stopped"
        )

    previous_active = current_active

    # Display counts
    cv2.putText(
        frame,
        f"Active: {active_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Event Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()