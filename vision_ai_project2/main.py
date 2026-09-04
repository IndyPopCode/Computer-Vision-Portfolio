"""
VisionAIProject2 Program Launcher
-------------------------
Entrypoint for the VisionAI analytics system.
This script boots the core live-camera inference engine and provides a
single-file launch interface suitable for demonstration and deployment.
"""

# Top-level entrypoint for the system, keeping the root launcher simple.
from src.engine.live_camera import main

if __name__ == "__main__":
    main()