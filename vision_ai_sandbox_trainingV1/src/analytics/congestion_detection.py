"""Real-time congestion detection.
Defines two zones and marks them as congested when the
number of people inside exceeds a threshold."""

# How this module works:
# - Define two monitoring zones on the screen.
# - Count people inside each zone every frame.
# - Compare counts against a congestion threshold.
# - Display each zone’s congestion state on the video.

import cv2
from ultralytics import YOLO

# Load model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Define two zones that the script will monitor separately.
ZONE_A = (50, 100, 300, 400)
ZONE_B = (350, 100, 600, 400)

# If the number of people in a zone reaches this threshold, the zone is labeled congested.
CONGESTION_THRESHOLD = 2

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        classes=[0],  # only track people
        verbose=False
    )

    # Reset zone counts each frame
    zone_counts = {"Zone A": 0, "Zone B": 0}

    # Ensure detections exist before processing
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        
        for box in boxes:
            x1, y1, x2, y2 = box
            
            # Calculate center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Draw the tracked center
            cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

            # Check Zone Membership
            inside_zone_a = (
                ZONE_A[0] <= center_x <= ZONE_A[2]
                and
                ZONE_A[1] <= center_y <= ZONE_A[3]
            )

            inside_zone_b = (
                ZONE_B[0] <= center_x <= ZONE_B[2]
                and
                ZONE_B[1] <= center_y <= ZONE_B[3]
            )

            # Update Counts
            if inside_zone_a:
                zone_counts["Zone A"] += 1
            if inside_zone_b:
                zone_counts["Zone B"] += 1

    # Draw Zones
    cv2.rectangle(frame, (ZONE_A[0], ZONE_A[1]), (ZONE_A[2], ZONE_A[3]), (255, 0, 0), 2)
    cv2.rectangle(frame, (ZONE_B[0], ZONE_B[1]), (ZONE_B[2], ZONE_B[3]), (255, 0, 0), 2)

    # Determine Congestion and Overlay Text
    for zone_name, count in zone_counts.items():
        if count >= CONGESTION_THRESHOLD:
            status = "CONGESTED"
            color = (0, 0, 255) # Red text
        else:
            status = "NORMAL"
            color = (0, 255, 0) # Green text

        y_pos = 40 if zone_name == "Zone A" else 80

        cv2.putText(
            frame,
            f"{zone_name}: {status} ({count})",
            (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.imshow("Live Congestion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()