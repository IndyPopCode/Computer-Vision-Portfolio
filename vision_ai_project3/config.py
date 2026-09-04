# config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model Settings
MODEL_PATH = os.path.join(BASE_DIR, "weights", "best.pt")
CONFIDENCE_THRESHOLD = 0.50
VEST_CONFIDENCE_THRESHOLD = 0.45

# Server Settings
HOST = "127.0.0.1"
PORT = 8000