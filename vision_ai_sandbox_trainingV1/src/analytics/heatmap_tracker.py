"""Heatmap tracker for motion intensity.
Accumulates tracked object positions over time to show
where people move most frequently in the frame."""

# How this module works:
# - Create a heatmap array matching the video frame size.
# - Add intensity at each tracked person location.
# - Apply decay so older motion fades gradually.
# - Overlay the heatmap onto the live video feed.

import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Read first frame
ret, frame = cap.read()

if not ret:
    print("Failed to access webcam.")
    exit()

# Create an empty heatmap array that matches the video frame size.
heatmap = np.zeros(
    (frame.shape[0], frame.shape[1]),
    dtype=np.float32
)

while True:

    # Gradually decay the heatmap values so older movement fades over time.
    heatmap *= 0.992

    ret, frame = cap.read()

    if not ret:
        break

    # Run YOLO tracking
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

            x1, y1, x2, y2 = map(int, box)

            # Center point
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Very slow heat buildup
            cv2.circle(
                heatmap,
                (cx, cy),
                18,
                0.01,
                -1
            )

            # Draw tracking box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Show tracking ID
            cv2.putText(
                frame,
                f"ID {track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Smooth heatmap
    heatmap_blur = cv2.GaussianBlur(
        heatmap,
        (71, 71),
        0
    )

    # Normalize heat values
    heatmap_norm = cv2.normalize(
        heatmap_blur,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    # Convert to uint8
    heatmap_uint8 = heatmap_norm.astype(np.uint8)

    # Apply color map
    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # Blend heatmap with webcam
    overlay = cv2.addWeighted(
        frame,
        0.75,
        heatmap_color,
        0.45,
        0
    )

    # Display result
    cv2.imshow(
        "AI Heatmap Analytics",
        overlay
    )

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()