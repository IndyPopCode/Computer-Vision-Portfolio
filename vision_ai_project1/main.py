"""
VisionAI Program Launcher
-------------------------
Quick entrypoint that delegates execution to the core live camera analytics engine.
"""

# The absolute root entry point
from src.engine.live_camera import main

if __name__ == "__main__":
    main()