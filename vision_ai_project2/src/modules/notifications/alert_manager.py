"""
VisionAI Alert Manager
---------------------
Windows native toast notifications with cooldown tracking to prevent spam.
"""

import time
from datetime import datetime

try:
    from win10toast import ToastNotifier
    WINDOWS_NOTIFICATIONS_AVAILABLE = True
except ImportError:
    WINDOWS_NOTIFICATIONS_AVAILABLE = False
    print("[WARNING] win10toast not installed. Install with: pip install win10toast")

class AlertManager:
    def __init__(self, cooldown_seconds=30):
        print(f"[MODULE] AlertManager Online. Cooldown: {cooldown_seconds}s")
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_times = {}
        self.alerts = []
        
        # Initialize Windows Toast Notifier
        if WINDOWS_NOTIFICATIONS_AVAILABLE:
            self.toaster = ToastNotifier()
            print("[MODULE] Windows toast notifications enabled")
        else:
            self.toaster = None
            print("[WARNING] Windows notifications disabled (win10toast not installed)") 

    def trigger_alert(self, event_type, title, message):
        """Trigger a managed alert and suppress repeated alert spam."""
        current_time = time.time()
        last_time = self.last_alert_times.get(event_type, 0)

        if current_time - last_time > self.cooldown_seconds:
            # Store the latest alert in a short-lived buffer for dashboard display.
            alert_entry = {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "title": title,
                "message": message
            }
            self.alerts.append(alert_entry)
            
            # 2. Keep the buffer clean (only last 10 alerts)
            if len(self.alerts) > 10:
                self.alerts.pop(0)

            # 3. Trigger Windows Toast Notification
            if self.toaster:
                try:
                    self.toaster.show_toast(
                        title=title,
                        msg=message,
                        duration=5,
                        threaded=True
                    )
                    print(f"[ALERT] {title}: {message}")
                except Exception as e:
                    print(f"[ALERT ERROR] {e}")
            else:
                print(f"[ALERT] {title}: {message}")
            
            self.last_alert_times[event_type] = current_time