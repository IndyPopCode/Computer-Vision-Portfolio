# 1. Start with a lightweight Linux image containing Python 3.11
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install essential C++ system libraries that OpenCV requires to run
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy your requirements file and install the Python packages

COPY requirements.txt .
RUN pip install --default-timeout=1000 --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 5. Copy the rest of your application code into the container
COPY . .

# 6. Expose the port that FastAPI uses to communicate
EXPOSE 8000

# 7. The ignition command to run when the container boots
CMD ["python", "main.py"]