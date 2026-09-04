"""
VisionAI Zone Occupancy Analyzer
--------------------------------
Spatial analysis module to monitor occupancy inside a polygonal zone.
Logs occupancy changes and renders congestion state on the video frame.
"""

import cv2
import csv
import os
import numpy as np
from datetime import datetime

class ZoneOccupancyAnalyzer:
    def __init__(self, zone_points, threshold=3):
        print(f"[MODULE] ZoneOccupancyAnalyzer Online. Threshold: {threshold}")
        # Convert points to a numpy array for OpenCV polygon math
        self.zone_points = np.array(zone_points, np.int32)
        self.threshold = threshold
        
        self.current_occupancy = 0
        self.last_logged_occupancy = -1  # Used for state-change logging
        
        self._setup_logging()

    def _setup_logging(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 3 levels deep: spatial -> modules -> src -> root
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..')) 
        
        logs_dir = os.path.join(project_root, 'logs')
        os.makedirs(logs_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = os.path.join(logs_dir, f"zone_occupancy_{timestamp_str}.csv")

        with open(self.log_filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['timestamp', 'occupancy', 'status'])

    def update(self, frame, tracked_objects):
        occupancy = 0
        
        # 1. Count people inside the polygonal zone using the center point.
        for track_id, x1, y1, x2, y2 in tracked_objects:
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # cv2.pointPolygonTest returns >=0 when a point is inside or on the boundary.
            result = cv2.pointPolygonTest(self.zone_points, (center_x, center_y), False)
            
            if result >= 0: # 1 is inside, 0 is on the line
                occupancy += 1

        self.current_occupancy = occupancy
        
        # 2. Determine status and choose overlay color based on threshold.
        if occupancy >= self.threshold:
            status = "CONGESTED"
            color = (0, 0, 255)  # Red
        else:
            status = "NORMAL"
            color = (0, 255, 0)  # Green

        # 3. Draw the zone boundary and occupancy status on the frame.
        cv2.polylines(frame, [self.zone_points], isClosed=True, color=color, thickness=2)
        
        # Anchor the text slightly above the top-left corner of the zone
        text_x = self.zone_points[0][0]
        text_y = self.zone_points[0][1] - 10
        cv2.putText(frame, f"Zone: {status} ({occupancy}/{self.threshold})", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 4. State-change logging: avoid duplicate log rows when the occupancy stays the same.
        if self.current_occupancy != self.last_logged_occupancy:
            self._log_event(status)
            self.last_logged_occupancy = self.current_occupancy

        return frame

    def _log_event(self, status):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_filename, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([current_time, self.current_occupancy, status])