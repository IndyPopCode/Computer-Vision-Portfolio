"""Line crossing analysis component.
Tracks object vertical movement across a tripwire and logs
entry/exit counts to a CSV file."""

# How this module works:
# - Draw a horizontal tripwire across the frame.
# - Track object centroids and compare their previous position.
# - Count entries when objects cross downward.
# - Count exits when objects cross upward.
# - Log the totals to a timestamped CSV file.

import cv2
import csv
import os
from datetime import datetime

class LineCrossingAnalyzer:
    def __init__(self, tripwire_y=250):
        self.tripwire_y = tripwire_y
        self.line_start = (50, self.tripwire_y)
        self.line_end = (590, self.tripwire_y)
        
        self.entries = 0
        self.exits = 0
        self.track_history = {}
        
        self._setup_logging()

    def _setup_logging(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
        logs_dir = os.path.join(project_root, 'logs')
        os.makedirs(logs_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = os.path.join(logs_dir, f"line_crossing_{timestamp_str}.csv")

        with open(self.log_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'entries', 'exits'])
            
        print(f"[MODULE] LineCrossingAnalyzer initialized. Logging to: {self.log_filename}")

    def update(self, frame, tracked_objects):
        # Draw the tripwire
        cv2.line(frame, self.line_start, self.line_end, (255, 0, 255), 2)
        
        current_ids = set()
        event_occurred = False

        for track_id, x1, y1, x2, y2 in tracked_objects:
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            current_ids.add(track_id)
            
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)

            if track_id in self.track_history:
                prev_y = self.track_history[track_id]
                
                if prev_y < self.tripwire_y and center_y >= self.tripwire_y:
                    self.entries += 1
                    event_occurred = True
                    
                elif prev_y > self.tripwire_y and center_y <= self.tripwire_y:
                    self.exits += 1
                    event_occurred = True

            self.track_history[track_id] = center_y

        if event_occurred:
            self._log_event()

        # Remove IDs that are no longer visible to avoid stale tracking history.
        stale_ids = [tid for tid in self.track_history.keys() if tid not in current_ids]
        for tid in stale_ids:
            del self.track_history[tid]

        cv2.putText(frame, f"Entries (Down): {self.entries}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Exits (Up): {self.exits}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame

    def _log_event(self):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([current_time, self.entries, self.exits])