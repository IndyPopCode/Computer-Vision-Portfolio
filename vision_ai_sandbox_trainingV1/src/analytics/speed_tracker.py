"""Speed and direction tracker.
Estimates motion speed and movement direction for each tracked person,
and visualizes the object trail on the frame."""

# How this module works:
# - Track each person and record their position over time.
# - Compute speed using distance divided by elapsed time.
# - Determine the primary movement direction.
# - Draw the person trail and display speed/direction labels.

import cv2
import time
from ultralytics import YOLO
import os

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Store the last known position for each tracked person.
previous_positions = {}

# Store the last frame time for each tracked ID.
previous_times = {}

# Maintain a short movement trail for each person.
track_history = {}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        verbose=False
    )

    boxes = results[0].boxes

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = map(int, box)

            # Calculate center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            current_time = time.time()

            speed = 0
            direction = "STILL"

            # Calculate speed and direction
            if track_id in previous_positions:

                prev_x, prev_y = previous_positions[track_id]

                dx = center_x - prev_x
                dy = center_y - prev_y

                distance = (
                    (dx ** 2 + dy ** 2) ** 0.5
                )

                time_diff = (
                    current_time -
                    previous_times[track_id]
                )

                if time_diff > 0:
                    speed = distance / time_diff

                # Determine direction
                if abs(dx) > abs(dy):

                    if dx > 0:
                        direction = "RIGHT"
                    else:
                        direction = "LEFT"

                else:

                    if dy > 0:
                        direction = "DOWN"
                    else:
                        direction = "UP"

            # Update stored values
            previous_positions[track_id] = (
                center_x,
                center_y
            )

            previous_times[track_id] = current_time

            # Create track history
            if track_id not in track_history:
                track_history[track_id] = []

            track_history[track_id].append(
                (center_x, center_y)
            )

            # Limit trail length
            if len(track_history[track_id]) > 40:
                track_history[track_id].pop(0)

            # Draw person box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (255, 255, 255),
                -1
            )

            # Draw movement trail
            points = track_history[track_id]

            for i in range(1, len(points)):

                cv2.line(
                    frame,
                    points[i - 1],
                    points[i],
                    (0, 255, 255),
                    2
                )

            # Draw direction arrow
            if track_id in previous_positions:

                prev_x, prev_y = previous_positions[track_id]

                cv2.arrowedLine(
                    frame,
                    (prev_x, prev_y),
                    (center_x, center_y),
                    (255, 0, 0),
                    3
                )

            # Movement state
            if speed > 30:
                movement_state = "MOVING"
            else:
                movement_state = "STATIONARY"

            # Display analytics text
            text = (
                f"ID {track_id} | "
                f"{speed:.1f}px/s | "
                f"{direction} | "
                f"{movement_state}"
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

    cv2.imshow(
        "Speed & Direction Tracking",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()