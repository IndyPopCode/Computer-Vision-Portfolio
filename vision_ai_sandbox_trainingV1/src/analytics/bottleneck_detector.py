"""Bottleneck detection module.
Tracks people in a fixed region and raises a bottleneck alert
when occupancy and average wait time both exceed configured thresholds."""

# How this module works:
# - Define a bottleneck zone on the screen.
# - Track people within the zone and measure entry times.
# - Compute occupancy and average wait time.
# - Mark the zone as a bottleneck when both thresholds are met.

import cv2
import time
from ultralytics import YOLO

# Load model
model = YOLO("models/yolov8n.pt")
cap = cv2.VideoCapture(0)

# Define the rectangular zone used to detect bottlenecks.
ZONE = (150, 100, 550, 400)

# Bottleneck occurs only when both occupancy and wait time are high.
MAX_OCCUPANCY = 3          # Trigger if 3 or more people are in the zone
MAX_AVG_WAIT_TIME = 10     # AND the average wait time is 10 seconds or more

entry_times = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame, 
        persist=True, 
        classes=[0], 
        verbose=False, 
        tracker="bytetrack.yaml"
    )

    current_ids_in_zone = set()
    total_wait_time = 0
    occupancy_count = 0

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        
        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            
            # Calculate true center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # Check Zone Membership
            inside_zone = (
                ZONE[0] <= center_x <= ZONE[2] 
                and 
                ZONE[1] <= center_y <= ZONE[3]
            )
            
            if inside_zone:
                occupancy_count += 1
                current_ids_in_zone.add(track_id)
                
                # Register entry time if new
                if track_id not in entry_times:
                    entry_times[track_id] = time.time()
                
                # Calculate individual wait time
                wait_time = int(time.time() - entry_times[track_id])
                total_wait_time += wait_time
                
                # Draw the visual marker at the true center
                cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)
            
            

    # Clean up memory
    stale_ids = [tid for tid in entry_times.keys() if tid not in current_ids_in_zone]
    for tid in stale_ids:
        del entry_times[tid]

    # Calculate the Average Wait Time
    avg_wait_time = 0
    if occupancy_count > 0:
        avg_wait_time = int(total_wait_time / occupancy_count)

    # Dual-condition logic
    is_bottleneck = (occupancy_count >= MAX_OCCUPANCY) and (avg_wait_time >= MAX_AVG_WAIT_TIME)

    # Render visuals
    color = (0, 0, 255) if is_bottleneck else (255, 0, 0)
    cv2.rectangle(frame, (ZONE[0], ZONE[1]), (ZONE[2], ZONE[3]), color, 2)
    
    status_text = "BOTTLENECK DETECTED" if is_bottleneck else "FLOW NORMAL"
    
    cv2.putText(frame, f"Status: {status_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Occupancy: {occupancy_count} / {MAX_OCCUPANCY}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Avg Wait: {avg_wait_time}s / {MAX_AVG_WAIT_TIME}s", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Bottleneck Analytics", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()