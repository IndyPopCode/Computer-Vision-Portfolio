# My AI Computer Vision Roadmap: From Sandbox to Cloud MLOps

Welcome to my Computer Vision portfolio. This repository contains the complete engineering lifecycle of a multi-camera AI analytics platform. 

Rather than building disjointed applications, I structured my learning as a continuous roadmap—starting from basic object detection in a local sandbox and scaling up to a full-stack, Dockerized application deployed on Microsoft Azure.

## The Engineering Journey

| Phase | Project Folder | Core Technologies | Technical Milestone |
| :--- | :--- | :--- | :--- |
| **0. Foundation** | `vision_ai_sandbox_trainingV1` | YOLO, FastAI, OpenCV | Trained a custom AI model and built foundational detection, tracking, and dwell-time logic. |
| **1. Analytics** | `vision_ai_project1` | YOLOv8, Streamlit, Pandas | Built a real-time analytics pipeline with line-crossing, speed tracking, and automated alert cooldowns. |
| **2. Scaling** | `vision_ai_project2` | OpenCV, Multi-Threading | Scaled to multi-camera architecture. Engineered spatial heatmaps, trajectory tracing, and congestion analytics. |
| **3. Full-Stack** | `vision_ai_project3` | FastAPI, Uvicorn, HTML/JS | Shifted to full-stack development. Built a PPE compliance system with a live HTTP video stream and REST API polling. |
| **4. Cloud & MLOps** | `vision_ai_project4_docker` | Docker, Azure (ACR & ACI) | Packaged the inference engine into a Docker container and deployed it serverless to the Azure cloud. |

## Exploring the Portfolio
Each folder in this repository represents a standalone phase of the roadmap. 
1. Navigate to any project folder to view its source code.
2. Inside each folder, you will find a detailed **Deep Dive PDF** explaining the system architecture, core features, and engineering challenges solved during that phase.

## Global Environment
To run these projects locally, you will generally need:
* Python 3.9+
* `pip install ultralytics opencv-python streamlit fastapi uvicorn`
* Docker (For Phase 4 execution)

Created by Brandon Verwey