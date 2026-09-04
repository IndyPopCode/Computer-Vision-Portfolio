"""Multi-zone monitoring system.
Defines multiple spatial zones, tracks people moving between them,
and logs zone events such as enters, exits, and transitions."""

# How this module works:
# - Define multiple screen zones to monitor.
# - Track people and determine which zone each person is in.
# - Log enter, exit, and zone transition events.
# - Draw occupancy, trails, and labels on the video.

import cv2
import time
import os
import pandas as pd

from datetime import datetime
from ultralytics import YOLO

# Load the YOLO detection model used for all zone analytics.
model = YOLO("models/yolov8n.pt")

# Open the webcam feed.
cap = cv2.VideoCapture(0)

# Ensure the logs directory exists so we can write events.
os.makedirs("logs", exist_ok=True)

# Generate a session filename for zone event recording.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

csv_file = (
    f"logs/zone_events_{timestamp}.csv"
)

# Create CSV file
df = pd.DataFrame(columns=[
    "timestamp",
    "track_id",
    "event",
    "zone"
])

df.to_csv(csv_file, index=False)

# ---------------------------------------------------
# DEFINE ZONES
# ---------------------------------------------------

zones = {

    # Left side of screen
    "Zone A": (
        0,      # x1
        100,    # y1
        320,    # x2
        470     # y2
    ),

    # Right side of screen
    "Zone B": (
        321,
        100,
        640,
        470
    )
}

# Store previous zones
person_zones = {}
zone_transitions = []
# Store movement history
track_history = {}
# Store zone entry times
zone_entry_times = {}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO tracking
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        verbose=False
    )

    boxes = results[0].boxes

    # ---------------------------------------------------
    # DRAW ZONES
    # ---------------------------------------------------

    for zone_name, (
        zx1, zy1, zx2, zy2
    ) in zones.items():

        cv2.rectangle(
            frame,
            (zx1, zy1),
            (zx2, zy2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            zone_name,
            (zx1, zy1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    # Occupancy counter
    zone_counts = {
        zone: 0 for zone in zones
    }

    # ---------------------------------------------------
    # PROCESS TRACKING
    # ---------------------------------------------------

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)
        coords = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(ids, coords):

            x1, y1, x2, y2 = map(int, box)

            # ---------------------------------------------------
            # TRACKING POINT (CENTER OF BODY)
            # ---------------------------------------------------

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Create history list for new IDs
            if track_id not in track_history:
                track_history[track_id] = []

            # Save current position
            track_history[track_id].append(
                (center_x, center_y)
            )

            # Keep trail length limited
            if len(track_history[track_id]) > 80:
                track_history[track_id].pop(0)

            current_zone = None

            # ---------------------------------------------------
            # CHECK WHICH ZONE PERSON IS IN
            # ---------------------------------------------------

            for zone_name, (
                zx1, zy1, zx2, zy2
            ) in zones.items():

                inside = (
                    zx1 < center_x < zx2 and
                    zy1 < center_y < zy2
                )

                if inside:

                    current_zone = zone_name

                    zone_counts[zone_name] += 1

                    # Start dwell timer
                    if (
                        track_id not in
                        zone_entry_times
                    ):

                        zone_entry_times[
                            track_id
                        ] = time.time()

                    break

            # ---------------------------------------------------
            # GET PREVIOUS ZONE
            # ---------------------------------------------------

            previous_zone = (
                person_zones.get(track_id)
            )
            # Detect movement between zones
            if (
                previous_zone is not None and
                current_zone is not None and
                previous_zone != current_zone
            ):

                transition = (
                    f"{previous_zone} -> {current_zone}"
                )

                zone_transitions.append(transition)

                print(
                    f"ID {track_id}: "
                    f"{transition}"
                )

                # Save transition event
                transition_data = pd.DataFrame([{
                    "timestamp": datetime.now(),
                    "track_id": track_id,
                    "event": "TRANSITION",
                    "zone": transition
                }])

                transition_data.to_csv(
                    csv_file,
                    mode='a',
                    header=False,
                    index=False
                )

            # ---------------------------------------------------
            # ENTER EVENT
            # ---------------------------------------------------

            if (
                current_zone is not None and
                previous_zone != current_zone
            ):

                event_data = pd.DataFrame([{
                    "timestamp": datetime.now(),
                    "track_id": track_id,
                    "event": "ENTER",
                    "zone": current_zone
                }])

                event_data.to_csv(
                    csv_file,
                    mode='a',
                    header=False,
                    index=False
                )

            # ---------------------------------------------------
            # EXIT EVENT
            # ---------------------------------------------------

            if (
                previous_zone is not None and
                current_zone is None
            ):

                event_data = pd.DataFrame([{
                    "timestamp": datetime.now(),
                    "track_id": track_id,
                    "event": "EXIT",
                    "zone": previous_zone
                }])

                event_data.to_csv(
                    csv_file,
                    mode='a',
                    header=False,
                    index=False
                )

            # ---------------------------------------------------
            # UPDATE PERSON STATE
            # ---------------------------------------------------

            person_zones[track_id] = (
                current_zone
            )

            # ---------------------------------------------------
            # DWELL TIME
            # ---------------------------------------------------

            dwell_time = 0

            if (
                track_id in zone_entry_times and
                current_zone is not None
            ):

                dwell_time = (
                    time.time() -
                    zone_entry_times[track_id]
                )

            # ---------------------------------------------------
            # COLORS
            # ---------------------------------------------------

            if current_zone:
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)

            # ---------------------------------------------------
            # DRAW PERSON BOX
            # ---------------------------------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # ---------------------------------------------------
            # DRAW TRACKING POINT
            # ---------------------------------------------------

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
                    3
                )
            # ---------------------------------------------------
            # DEBUG COORDINATES
            # ---------------------------------------------------

            cv2.putText(
                frame,
                f"({center_x}, {center_y})",
                (center_x + 10, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # ---------------------------------------------------
            # DISPLAY LABEL
            # ---------------------------------------------------

            label = (
                f"ID {track_id} | "
                f"{current_zone} | "
                f"{dwell_time:.1f}s"
            )

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # ---------------------------------------------------
    # DISPLAY OCCUPANCY COUNTS
    # ---------------------------------------------------

    y_offset = 40

    for zone_name, count in (
        zone_counts.items()
    ):

        cv2.putText(
            frame,
            f"{zone_name}: {count}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        y_offset += 40

    # ---------------------------------------------------
    # SHOW WINDOW
    # ---------------------------------------------------
# Display latest transition
    if len(zone_transitions) > 0:

        latest_transition = (
            zone_transitions[-1]
        )

        cv2.putText(
            frame,
            f"Latest: {latest_transition}",
            (20, 440),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
    cv2.imshow(
        "Multi-Zone Monitoring",
        frame
    )

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()