"""Activity logger for live people tracking.
This module detects people, determines whether each tracked person
is moving or idle, and writes a timestamped summary to a CSV file."""

# How this module works:
# - Load a YOLO model and open the webcam.
# - Track people across frames and compute movement distance.
# - Label tracked people as ACTIVE or IDLE.
# - Save a timestamped CSV row with active and idle counts each frame.

import cv2
import math
import csv
import os
from datetime import datetime
from ultralytics import YOLO

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
model_path = os.path.join(project_root, 'models', 'yolov8n.pt')
logs_dir = os.path.join(project_root, 'logs')

# Load model
model = YOLO(model_path)

# Open the default webcam device.
cap = cv2.VideoCapture(0)

# Store the last known center position for each tracked ID.
previous_positions = {}

# A threshold in pixels for deciding if a person is moving or idle.
MOVEMENT_THRESHOLD = 30

# Create a timestamped CSV filename for this session.
timestamp_for_file = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = os.path.join(logs_dir, f"activity_log_{timestamp_for_file}.csv")

# Ensure logs directory exists
os.makedirs(logs_dir, exist_ok=True)

csv_file = open(filename, mode="w", newline="")

csv_writer = csv.writer(csv_file)

# Write header
csv_writer.writerow([
    "timestamp",
    "active_people",
    "idle_people"
])

print(f"Logging to: {filename}")
csv_file.flush()  # Ensure header is written immediately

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

            # Decide whether the person moved enough to be considered active.
            if distance > MOVEMENT_THRESHOLD:
                active_count += 1
                status = "ACTIVE"
                color = (0, 255, 0)

            else:
                idle_count += 1
                status = "IDLE"
                color = (0, 0, 255)

            # Update the last known location for this tracked person.
            previous_positions[track_id] = current_position

            # Draw status text near the tracked person.
            cv2.putText(
                frame,
                f"ID {track_id}: {status}",
                (center_x, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # Timestamp
    timestamp = datetime.now().strftime("%H:%M:%S")

    # Save row to CSV
    csv_writer.writerow([
        timestamp,
        active_count,
        idle_count
    ])
    csv_file.flush()  # Ensure data is written to disk immediately

    # Display analytics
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

    cv2.imshow("Activity Logger", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
csv_file.flush()  # Flush remaining data
csv_file.close()
print(f"Logging complete. File saved to: {filename}")

cap.release()
cv2.destroyAllWindows()