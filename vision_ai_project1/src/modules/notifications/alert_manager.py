"""
VisionAI Alert Manager
---------------------
Desktop notification gateway that prevents alert spam with cooldown tracking.
"""

# vision_ai_project1/src/modules/notifications/alert_manager.py
from plyer import notification
import time

class AlertManager:
    def __init__(self, cooldown_seconds=30):
        print(f"[MODULE] AlertManager Online. Cooldown: {cooldown_seconds}s")
        self.cooldown_seconds = cooldown_seconds
        
        # Track when the last alert was sent for each type to prevent spam
        self.last_alert_times = {}

    def trigger_alert(self, event_type, title, message):
        current_time = time.time()
        last_time = self.last_alert_times.get(event_type, 0)

        # Check if the cooldown period has passed
        if current_time - last_time > self.cooldown_seconds:
            try:
                # Trigger Native OS Desktop Notification
                notification.notify(
                    title=title,
                    message=message,
                    app_name="VisionAI Project1",
                    timeout=5 # Notification stays on screen for 5 seconds
                )
                print(f"[ALERT TRIGGERED] {title}: {message}")
                
                # Reset the cooldown timer for this specific event
                self.last_alert_times[event_type] = current_time
                
            except Exception as e:
                print(f"[ALERT ERROR] Could not send desktop notification: {e}")