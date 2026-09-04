"""
VisionAI Queue Monitor
----------------------
Temporal analysis module for tracking wait time inside a defined queue polygon.
Logs events as CSV when wait thresholds are exceeded or completed.
"""

import cv2
import csv
import os
import numpy as np
from datetime import datetime

class QueueMonitor:
    def __init__(self, zone_points, wait_threshold_seconds=10):
        print(f"[MODULE] QueueMonitor Online. Threshold: {wait_threshold_seconds}s")
        self.zone_points = np.array(zone_points, np.int32)
        self.wait_threshold = wait_threshold_seconds
        
        # Dictionary to store entry times: {track_id: entry_datetime}
        self.active_waiters = {}
        # Track who has already exceeded the threshold so we only log the breach once
        self.flagged_ids = set()
        
        self._setup_logging()

    def _setup_logging(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 3 levels deep: temporal -> modules -> src -> root
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..')) 
        logs_dir = os.path.join(project_root, 'logs')
        os.makedirs(logs_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = os.path.join(logs_dir, f"queue_monitor_{timestamp_str}.csv")

        with open(self.log_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'track_id', 'wait_time_seconds', 'status'])

    def update(self, frame, tracked_objects):
        # Draw the queue boundary and label it clearly on the frame.
        cv2.polylines(frame, [self.zone_points], isClosed=True, color=(255, 0, 0), thickness=2)
        cv2.putText(frame, "Queue Zone", (self.zone_points[0][0], self.zone_points[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        current_ids_in_zone = set()

        for track_id, x1, y1, x2, y2 in tracked_objects:
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # Check if person is inside the queue zone
            result = cv2.pointPolygonTest(self.zone_points, (center_x, center_y), False)
            
            if result >= 0:
                current_ids_in_zone.add(track_id)
                
                # 1. New person enters the queue: start timing their wait.
                if track_id not in self.active_waiters:
                    self.active_waiters[track_id] = datetime.now()
                
                # 2. Calculate current wait time using the stored entry timestamp.
                wait_time = (datetime.now() - self.active_waiters[track_id]).total_seconds()
                
                # 3. Mark objects that exceed the configured queue threshold.
                if wait_time > self.wait_threshold:
                    color = (0, 0, 255) # Red for waiting too long
                    if track_id not in self.flagged_ids:
                        self._log_event(track_id, round(wait_time, 1), "EXCEEDED_THRESHOLD")
                        self.flagged_ids.add(track_id)
                else:
                    color = (0, 255, 255) # Yellow for within acceptable wait time
                
                # Draw wait time directly above the person
                cv2.putText(frame, f"Wait: {int(wait_time)}s", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        # 4. Cleanup people who left the queue: stop timing and log the completed wait.
        stale_ids = [tid for tid in self.active_waiters.keys() if tid not in current_ids_in_zone]
        for tid in stale_ids:
            total_wait = (datetime.now() - self.active_waiters[tid]).total_seconds()
            self._log_event(tid, round(total_wait, 1), "COMPLETED_WAIT")
            del self.active_waiters[tid]
            if tid in self.flagged_ids:
                self.flagged_ids.remove(tid)

        return frame

    def _log_event(self, track_id, wait_time, status):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([current_time, track_id, wait_time, status])