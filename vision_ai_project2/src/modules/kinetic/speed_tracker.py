"""
VisionAI Speed Tracker
---------------------
Kinetic analysis module that estimates object speed and flags speed violations.
Maintains rolling histories and writes speed events to CSV logs.
"""

import cv2
import csv
import os
import math
import time
from datetime import datetime

class SpeedTracker:
    def __init__(self, pixels_per_meter=150, speed_limit_kmh=5.0):
        print(f"[MODULE] SpeedTracker Online. Calibration: {pixels_per_meter} px/m")
        self.pixels_per_meter = pixels_per_meter
        self.speed_limit_kmh = speed_limit_kmh
        
        # Store tracking history: {track_id: [(x, y, timestamp), ...]}
        self.history = {}
        self.speeds = {} 
        self.flagged_ids = set() # Prevent duplicate logging for the same speed burst
        
        self._setup_logging()

    def _setup_logging(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 3 levels deep: kinetic -> modules -> src -> root
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..')) 
        logs_dir = os.path.join(project_root, 'logs')
        os.makedirs(logs_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = os.path.join(logs_dir, f"speed_tracker_{timestamp_str}.csv")

        with open(self.log_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'track_id', 'speed_kmh', 'status'])

    def update(self, frame, tracked_objects):
        current_time = time.time()
        current_ids = set()

        for track_id, x1, y1, x2, y2 in tracked_objects:
            # Get the exact center of the bounding box
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            current_ids.add(track_id)

            if track_id not in self.history:
                self.history[track_id] = []
            
            # Save current position and timestamp for this track.
            self.history[track_id].append((cx, cy, current_time))

            # Keep only recent samples to reduce jitter and improve responsiveness.
            self.history[track_id] = [p for p in self.history[track_id] if current_time - p[2] <= 1.0]

            # Calculate speed only once enough time has passed for a stable estimate.
            if len(self.history[track_id]) >= 2:
                oldest_point = self.history[track_id][0]
                time_elapsed = current_time - oldest_point[2]

                if time_elapsed > 0.3:
                    # Calculate displacement in pixels across the rolling window of frames.
                    dx = cx - oldest_point[0]
                    dy = cy - oldest_point[1]
                    pixel_distance = math.sqrt(dx**2 + dy**2)
                    
                    # Convert pixel displacement to meters using calibration.
                    meters_traveled = pixel_distance / self.pixels_per_meter
                    speed_mps = meters_traveled / time_elapsed
                    speed_kmh = speed_mps * 3.6 # Convert m/s to km/h
                    
                    self.speeds[track_id] = speed_kmh

            # Draw the Speed UI
            current_speed = self.speeds.get(track_id, 0.0)
            status = "NORMAL"
            color = (0, 255, 0) # Green for walking

            if current_speed > self.speed_limit_kmh:
                color = (0, 0, 255) # Red for running/speeding
                status = "SPEEDING"
                if track_id not in self.flagged_ids:
                    # Only log the first violation per track until the target slows down.
                    self._log_event(track_id, round(current_speed, 1), status)
                    self.flagged_ids.add(track_id)
            elif track_id in self.flagged_ids and current_speed < (self.speed_limit_kmh - 1.0):
                # Reset the warning state once the object falls back below the limit.
                self.flagged_ids.remove(track_id)

            # Draw speed under the bounding box
            cv2.putText(frame, f"{current_speed:.1f} km/h", (int(x1), int(y2) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Cleanup people who left the screen
        stale_ids = [tid for tid in self.history.keys() if tid not in current_ids]
        for tid in stale_ids:
            del self.history[tid]
            if tid in self.speeds:
                del self.speeds[tid]
            if tid in self.flagged_ids:
                self.flagged_ids.remove(tid)

        return frame

    def _log_event(self, track_id, speed, status):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([current_time, track_id, speed, status])