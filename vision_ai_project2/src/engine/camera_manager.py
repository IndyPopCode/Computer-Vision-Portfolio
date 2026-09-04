"""
Multi-Camera Thread Manager
---------------------------
This module creates dedicated background threads for each camera stream.
Each camera is separated from the main processing loop so frame capture
does not block analytics, UI refresh, or model inference.

The background thread keeps pulling frames continuously, while the main code
reads the latest available frame from memory. This avoids FPS bottlenecks when
multiple cameras are active.
"""

import cv2
import threading
import time

class ThreadedCamera:
    def __init__(self, src=0, name="Camera"):
        print(f"[SYSTEM] Initializing {name} on source: {src}")
        self.src = src
        self.name = name
        self.cap = cv2.VideoCapture(self.src)
        
        # Read the first frame to ensure connection is valid
        self.grabbed, self.frame = self.cap.read()
        if not self.grabbed:
            print(f"[ERROR] Could not read from {self.name} (Source: {src}).")
            
        self.started = False
        # The lock prevents the background thread and main thread from fighting over the frame
        self.read_lock = threading.Lock()

    def start(self):
        """Starts the background worker thread."""
        if self.started:
            print(f"[WARNING] {self.name} is already running.")
            return self
            
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True # Ensures thread dies when the main program is closed
        self.thread.start()
        print(f"[SYSTEM] {self.name} background worker started.")
        return self

    def update(self):
        """The background loop that continuously pulls new frames.

        The main thread reads the latest frame copy from memory, so it does not
        have to wait on `cap.read()` or camera latency. This is the key to
        preserving throughput when multiple cameras are connected.
        """
        while self.started:
            grabbed, frame = self.cap.read()
            
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame
                
            # Throttle the loop slightly to avoid consuming all CPU without
            # hurting frame availability for the main pipeline.
            time.sleep(0.01) 

    def read(self):
        """Called by the main AI pipeline to instantly grab the newest frame from memory."""
        with self.read_lock:
            if self.frame is not None:
                return self.grabbed, self.frame.copy()
            return self.grabbed, None

    def stop(self):
        """Safely shuts down the camera and the background worker."""
        self.started = False
        if hasattr(self, 'thread'):
            self.thread.join()
        self.cap.release()
        print(f"[SYSTEM] {self.name} safely shut down.")