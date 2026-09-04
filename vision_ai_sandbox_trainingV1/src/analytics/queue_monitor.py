"""Queue monitoring module.
Defines a queue region on screen and shows how long each tracked person
has been waiting inside that zone."""

# How this module works:
# - Define a queue region in the video frame.
# - Track people inside the queue area using YOLO.
# - Record entry timestamps for each tracked ID.
# - Display wait time for people currently in the queue.

import cv2
import time
from ultralytics import YOLO

# Load model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Define the queue region on the screen.
QUEUE_ZONE = (200, 150, 500, 450)

# Keep entry timestamps for each tracked person currently in the queue.
entry_times = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        classes=[0],  # only track people
        verbose=False,
        tracker="bytetrack.yaml"
    )

    # Draw the Queue Zone
    cv2.rectangle(frame, (QUEUE_ZONE[0], QUEUE_ZONE[1]), (QUEUE_ZONE[2], QUEUE_ZONE[3]), (255, 0, 0), 2)
    cv2.putText(frame, "Checkout Queue", (QUEUE_ZONE[0], QUEUE_ZONE[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Track currently visible IDs in the zone to clean up people who left
    current_ids_in_zone = set()

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        
        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            
            # Calculate bottom-center point (representing feet for better accuracy)
            center_x = int((x1 + x2) / 2)
            bottom_y = int(y2)

            cv2.circle(frame, (center_x, bottom_y), 5, (0, 255, 0), -1)

            # Check if person is inside the Queue Zone
            inside_queue = (
                QUEUE_ZONE[0] <= center_x <= QUEUE_ZONE[2]
                and
                QUEUE_ZONE[1] <= bottom_y <= QUEUE_ZONE[3]
            )

            if inside_queue:
                current_ids_in_zone.add(track_id)
                
                # If they just entered, record the exact time
                if track_id not in entry_times:
                    entry_times[track_id] = time.time()
                
                # Calculate live wait time
                current_time = time.time()
                wait_time = int(current_time - entry_times[track_id])
                
                # Display the timer above their bounding box
                cv2.putText(
                    frame,
                    f"ID:{track_id} | Wait: {wait_time}s",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255), # Orange text
                    2
                )

    # Clean up dictionary: remove IDs that are no longer in the queue zone
    stale_ids = [tid for tid in entry_times.keys() if tid not in current_ids_in_zone]
    for tid in stale_ids:
        del entry_times[tid]

    cv2.imshow("Live Queue Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()