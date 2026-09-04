"""Simple activity visualization script.
Loads the main activity log CSV and plots active vs idle counters over time."""

# How this module works:
# - Load the primary activity log CSV from the logs folder.
# - Print the first rows for verification.
# - Plot active and idle person counts as time series.
# - Show the resulting chart in a matplotlib window.

import pandas as pd
import matplotlib.pyplot as plt
import os

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
log_file = os.path.join(project_root, 'logs', 'activity_log.csv')

# Load the main activity log CSV from the project logs folder.
df = pd.read_csv(log_file)

# Show the first few rows so the user can confirm the file loaded correctly.
print(df.head())

# Create a new figure for activity time series.
plt.figure(figsize=(12, 6))

# Plot the number of active people over time.
plt.plot(
    df["active_people"],
    label="Active People"
)

# Plot the number of idle people over time.
plt.plot(
    df["idle_people"],
    label="Idle People"
)

# Labels
plt.title("Activity Analytics Over Time")
plt.xlabel("Frame")
plt.ylabel("People Count")

# Legend
plt.legend()

# Show graph
plt.show()