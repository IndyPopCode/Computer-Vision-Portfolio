"""Detection module - YOLO-based object detection and tracking"""

from .yolo_camera import *
from .yolo_tracking import *
from .people_counter import *

__all__ = ["yolo_camera", "yolo_tracking", "people_counter"]
