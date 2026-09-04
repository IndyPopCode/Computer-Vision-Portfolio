import cv2
import time
from ultralytics import YOLO

"""Single-zone monitoring script.
Tracks people inside a defined zone and measures how long they stay there."""

# How this module works:
# - Load the YOLO model and open the webcam.
# - Define a rectangular monitoring zone.
# - Track each person and calculate their time inside the zone.
# - Display the zone occupancy count and time labels.

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Define the monitoring zone rectangle on the screen.
ZONE_X1 = 200
ZONE_Y1 = 150

ZONE_X2 = 500
ZONE_Y2 = 400

# Track how long each person stays inside the zone.
zone_entry_times = {}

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

    # Draw monitoring zone
    cv2.rectangle(
        frame,
        (ZONE_X1, ZONE_Y1),
        (ZONE_X2, ZONE_Y2),
        (0, 0, 255),
        3
    )

    zone_count = 0

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = map(int, box)

            # Person center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Check if inside zone
            inside_zone = (
                ZONE_X1 < center_x < ZONE_X2 and
                ZONE_Y1 < center_y < ZONE_Y2
            )

            if inside_zone:

                zone_count += 1

                # First time entering zone
                if track_id not in zone_entry_times:
                    zone_entry_times[track_id] = time.time()

                # Calculate time inside zone
                zone_time = (
                    time.time() -
                    zone_entry_times[track_id]
                )

                color = (0, 0, 255)

                status = (
                    f"IN ZONE: {zone_time:.1f}s"
                )

            else:

                # Remove timer if leaving zone
                if track_id in zone_entry_times:
                    del zone_entry_times[track_id]

                zone_time = 0

                color = (0, 255, 0)

                status = "OUTSIDE"

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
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

            # Display tracking info
            text = (
                f"ID {track_id} | {status}"
            )

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Display occupancy count
    cv2.putText(
        frame,
        f"Zone Occupancy: {zone_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3
    )

    cv2.imshow("Zone Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()