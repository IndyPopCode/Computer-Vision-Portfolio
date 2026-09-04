"""
VisionAI Multi-Camera Analytics Engine (Project 2)
-------------------------------------------------
Runs two camera streams in parallel and routes each stream into its own
analytics pipeline. Camera 0 is used for spatial and temporal analysis.
Camera 1 is used for kinetic and flow analysis.
"""

import cv2
from ultralytics import YOLO
from src.engine.camera_manager import ThreadedCamera

# Import analytics modules and shared system components used by the engine.
from src.modules.flow.line_crossing import LineCrossingAnalyzer
from src.modules.kinetic.speed_tracker import SpeedTracker
from src.modules.notifications.alert_manager import AlertManager
from src.modules.spatial.congestion_detection import ZoneOccupancyAnalyzer
from src.modules.temporal.queue_monitor import QueueMonitor


def main():
    print("[SYSTEM] Booting VisionAI Multi-Camera Infrastructure...")

    # 1. Initialize a shared YOLO model for both camera feeds.
    # This avoids loading two separate models and keeps the system efficient.
    yolo_model = YOLO("models/yolov8n.pt")

    # 2. Initialize Centralized Alert System
    alert_system = AlertManager()

    # 3. Allocate isolated analytics stacks for each camera.
    # Camera 0 and Camera 1 each get their own analytics flow.
    print("[SYSTEM] Allocating analytical engines...")

    # Camera 0: Safety, Spatial Boundaries & Dwell Time
    # Using 'zone_points' and 'threshold' as defined in your class
    safety_zone = [(100, 100), (540, 100), (540, 400), (100, 400)]
    cam0_spatial = ZoneOccupancyAnalyzer(zone_points=safety_zone, threshold=2)
    cam0_temporal = QueueMonitor(zone_points=safety_zone, wait_threshold_seconds=5)

    # Camera 1: Logistics, Velocity & Throughput Tripwires
    # Using 'pixels_per_meter' and 'tripwire_y' as defined in your classes
    cam1_kinetic = SpeedTracker(pixels_per_meter=150, speed_limit_kmh=5.0)
    cam1_flow = LineCrossingAnalyzer(tripwire_y=240)

    # 4. Spin up background hardware worker threads for each camera.
    # Each camera has its own thread, so capture latency does not stall the main
    # analytics loop.
    cam0 = ThreadedCamera(src=0, name="Cam 0 (Safety/Temporal)").start()
    cam1 = ThreadedCamera(src=1, name="Cam 1 (Logistics/Flow)").start()

    print("[SYSTEM] Streams active. Press 'q' in any window to exit.")

    while True:
        # Retrieve the freshest available frames from each camera worker.
        # The main loop is now decoupled from camera I/O and only performs
        # inference and analytics on cached frame data.
        grabbed0, frame0 = cam0.read()
        
        grabbed1, frame1 = cam1.read()

        # ----------------------------------------------------
        # PROCESSING PIPELINE: CAMERA 0 (Spatial + Temporal)
        # ----------------------------------------------------
        if grabbed0 and frame0 is not None:
            # OPTIMIZED INFERENCE: 320px resolution, ByteTrack, and 35% confidence.
            # This configuration keeps inference efficient while still producing
            # reliable person tracking for analytics.
            results0 = yolo_model.track(
                frame0, 
                classes=[0], 
                persist=True, 
                verbose=False,
                imgsz=320,
                tracker="bytetrack.yaml",
                conf=0.35
            )

            if results0[0].boxes.id is not None:
                boxes0 = results0[0].boxes.xyxy.cpu().numpy()
                track_ids0 = results0[0].boxes.id.int().cpu().tolist()
                
                # Build the tuple list used by the analytics modules.
                tracked_objects0 = []
                for box, track_id in zip(boxes0, track_ids0):
                    tracked_objects0.append((track_id, int(box[0]), int(box[1]), int(box[2]), int(box[3])))

                # Pass tracked objects into the spatial and temporal analytics modules.
                frame0 = cam0_spatial.update(frame0, tracked_objects0)
                frame0 = cam0_temporal.update(frame0, tracked_objects0)

                # Check module state for local safety and congestion conditions.
                if cam0_spatial.current_occupancy >= cam0_spatial.threshold:
                    alert_system.trigger_alert(
                        event_type="congestion_cam0", 
                        title="⚠️ Cam 0: Congestion", 
                        message=f"Zone capacity exceeded! ({cam0_spatial.current_occupancy}/{cam0_spatial.threshold})"
                    )

                if len(cam0_temporal.flagged_ids) > 0:
                    alert_system.trigger_alert(
                        event_type="queue_wait_cam0", 
                        title="⏱️ Cam 0: Queue Alert", 
                        message=f"{len(cam0_temporal.flagged_ids)} person(s) exceeded max wait time."
                    )

            annotated_frame0 = cv2.resize(frame0, (640, 480))
            cv2.imshow("Stream 0: Safety & Temporal", annotated_frame0)

        # ----------------------------------------------------
        # PROCESSING PIPELINE: CAMERA 1 (Kinetic + Flow)
        # ----------------------------------------------------
        if grabbed1 and frame1 is not None:
            # OPTIMIZED INFERENCE: 320px resolution, ByteTrack, and 35% confidence.
            # I reuse the same detection and tracker settings for both cameras so
            # the system remains consistent and lightweight.
            results1 = yolo_model.track(
                frame1, 
                classes=[0], 
                persist=True, 
                verbose=False,
                imgsz=320,
                tracker="bytetrack.yaml",
                conf=0.35
            )

            if results1[0].boxes.id is not None:
                boxes1 = results1[0].boxes.xyxy.cpu().numpy()
                track_ids1 = results1[0].boxes.id.int().cpu().tolist()
                
                # Build the tuple list used by the analytics modules.
                tracked_objects1 = []
                for box, track_id in zip(boxes1, track_ids1):
                    tracked_objects1.append((track_id, int(box[0]), int(box[1]), int(box[2]), int(box[3])))

                # Pass tracked objects into the kinetic and flow analytics modules.
                frame1 = cam1_kinetic.update(frame1, tracked_objects1)
                frame1 = cam1_flow.update(frame1, tracked_objects1)

                
                if len(cam1_kinetic.flagged_ids) > 0:
                    alert_system.trigger_alert(
                        event_type="speeding_cam1", 
                        title="⚡ Cam 1: Speed Alert", 
                        message="Speed limit violation detected."
                    )

            annotated_frame1 = cv2.resize(frame1, (640, 480))
            cv2.imshow("Stream 1: Logistics & Flow", annotated_frame1)

        # 5. Global Break Condition
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Clean Teardown Protocol
    print("[SYSTEM] Releasing multi-camera hardware pipelines safely...")
    cam0.stop()
    cam1.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()