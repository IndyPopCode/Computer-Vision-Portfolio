"""Occupancy counting script.
Uses a vertical line to count entries and exits, tracking
IDs to estimate net occupancy in the scene."""

# How this module works:
# - Load YOLO tracking and open the webcam.
# - Draw a vertical counting line at the center.
# - Compare each tracked ID’s last x position to the line.
# - Increment entries or exits when a person crosses the line.
# - Display the current occupancy count.

import cv2
from ultralytics import YOLO

# Load model
model = YOLO("models/yolov8n.pt")

# Webcam
cap = cv2.VideoCapture(0)

# Store the last x-coordinate for each tracked ID.
previous_x = {}

# IDs that have already been counted during this session.
counted_ids = set()

# Total entry and exit counts.
entries = 0
exits = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width, _ = frame.shape

    # Vertical counting line
    line_x = width // 2

    # Draw line
    cv2.line(
        frame,
        (line_x, 0),
        (line_x, height),
        (255, 255, 0),
        2
    )

    # Run tracking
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

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 255, 0),
                -1
            )

            # Draw ID
            cv2.putText(
                frame,
                f"ID {track_id}",
                (center_x, center_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Check previous position
            if track_id in previous_x:

                prev_x = previous_x[track_id]

                # Crossing LEFT -> RIGHT
                if (
                    prev_x < line_x and
                    center_x >= line_x -20 and
                    track_id not in counted_ids
                ):

                    entries += 1
                    counted_ids.add(track_id)

                    print(f"ENTRY detected | ID {track_id}")

                # Crossing RIGHT -> LEFT
                elif (
                    prev_x > line_x and
                    center_x <= line_x +20 and
                    track_id not in counted_ids
                ):

                    exits += 1
                    counted_ids.add(track_id)

                    print(f"EXIT detected | ID {track_id}")

            # Update previous position
            previous_x[track_id] = center_x

    # Display counters
    cv2.putText(
        frame,
        f"Entries: {entries}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Exits: {exits}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    occupancy = entries - exits

    cv2.putText(
        frame,
        f"Occupancy: {occupancy}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    cv2.imshow("Occupancy Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# LIMITATION NOTE:
# Entry/exit counting reliability depends heavily on:
# - webcam FPS and hardware performance
# - YOLO tracking consistency
# - lighting conditions
# - smooth object movement across frames
#
# Fast movement, partial visibility, skipped frames,
# or unstable tracking IDs can cause missed crossing events.
#
# This is a common real-world computer vision challenge,
# especially on CPU-only systems or lower-end webcams.
#
# Possible improvements:
# - increase FPS
# - improve lighting
# - use stronger tracking algorithms
# - add tolerance zones around counting lines
# - use GPU acceleration