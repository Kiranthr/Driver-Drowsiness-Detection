<div align="center">

# 🚗 Driver Drowsiness Detection System

### Real-Time AI-Powered Driver Monitoring using Computer Vision & Deep Learning

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-FF6F00?style=for-the-badge&logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-4285F4?style=for-the-badge)

**An intelligent driver monitoring system that detects drowsiness in real time using facial landmarks, deep learning, and head pose estimation.**

</div>

---

# 🌟 Project Overview

Road accidents caused by driver fatigue are one of the leading causes of traffic fatalities worldwide.

This project uses **Computer Vision**, **Deep Learning**, and **FastAPI** to continuously monitor a driver's facial features through a webcam and estimate drowsiness levels in real time.

The application analyzes multiple physiological indicators instead of relying on a single feature, making detection more reliable.

---

# ✨ Key Features

✅ Live Webcam Streaming

✅ CNN-based Eye State Classification

✅ Eye Aspect Ratio (EAR)

✅ Mouth Aspect Ratio (MAR)

✅ Head Pose Estimation

✅ Real-Time Drowsiness Score

✅ Continuous Eye Closure Detection

✅ Automatic Alarm System

✅ FastAPI Dashboard

✅ Live Metrics Monitoring

✅ Docker Ready

---

# 🏗 System Architecture

<img width="1536" height="1024" alt="image" src="https://github.com/user-attachments/assets/68ea6d81-0fe4-4c97-bcf2-65ed71e34f1c" />


# 🚀 Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Backend | FastAPI |
| Computer Vision | OpenCV, MediaPipe |
| Deep Learning | TensorFlow, Keras |
| Frontend | HTML, CSS, JavaScript |
| API | REST API |
| Deployment | Docker |

---

# 📊 Detection Parameters

The model combines multiple indicators instead of relying on a single metric.

| Parameter | Purpose |
|-----------|---------|
| EAR | Detects eye closure |
| MAR | Detects yawning |
| CNN Eye Model | Classifies eye state |
| Head Pose | Detects distraction |
| Eye Closure Timer | Measures prolonged closure |
| Drowsiness Score | Final fatigue estimation |

---

# 📷 Dashboard
<img width="1917" height="897" alt="Screenshot 2026-07-20 200623" src="https://github.com/user-attachments/assets/0e6daddc-8e99-4fde-a60f-1eb49eb3219d" />



The FastAPI dashboard displays:

- 🎥 Live webcam feed
- 🚦 Driver status
- 👁 Eye Aspect Ratio
- 😮 Mouth Aspect Ratio
- 💤 Sleepy eye count
- 📈 Drowsiness score
- 🎯 Head pose angles
- ⏱ Eye closure duration

---

# 📂 Project Structure

```text
Driver-Drowsiness-Detection
│
├── api/
│   └── main.py
│
├── src/
│   ├── detector.py
│   ├── webcam.py
│   ├── ear.py
│   ├── mar.py
│   ├── eye_detector.py
│   ├── drowsiness_score.py
│   ├── head_pose.py
│   └── alarm.py
│
├── static/
│
├── templates/
│
├── models/
│
├── Dockerfile
│
├── docker-compose.yaml
│
├── requirements.txt
│
└── README.md
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/Nan2006-ditha/Driver-Drowsiness-Detection.git
```

Move into the project

```bash
cd Driver-Drowsiness-Detection
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Run the Application

```bash
uvicorn api.main:app --reload
```

Open

```
http://127.0.0.1:8000
```

Swagger API Documentation

```
http://127.0.0.1:8000/docs
```

---

# 🐳 Docker

Build

```bash
docker build -t driver-drowsiness .
```

Run

```bash
docker run -p 8000:8000 driver-drowsiness
```

---

# 📡 REST API

| Endpoint | Description |
|-----------|-------------|
| GET / | Dashboard |
| GET /health | Health Check |
| GET /metrics | Live Metrics |
| POST /start | Start Detection |
| POST /stop | Stop Detection |
| GET /info | Project Information |
| GET /docs | Swagger UI |

---

# 🎯 Skills Demonstrated

- Computer Vision
- Deep Learning
- CNN Model Integration
- MediaPipe Face Mesh
- OpenCV Image Processing
- FastAPI Development
- REST APIs
- Real-Time Video Processing
- Docker Containerization
- Frontend Integration

---

# 📌 Future Improvements

- Multi-driver monitoring
- Driver authentication
- Night vision support
- Email/SMS alerts
- Cloud deployment
- Mobile application
- Performance optimization
- Analytics dashboard

---



---

# 👩‍💻 Author

## **Nandhitha Sri Maraka**

**Aspiring AI Engineer | Machine Learning & Computer Vision Enthusiast**

- GitHub: https://github.com/Nan2006-ditha
- LinkedIn: https://www.linkedin.com/in/nandhitha-maraka-905678293/

---

<div align="center">

### ⭐ If you found this project useful, consider giving it a star!

It motivates further development and helps others discover the project.

</div>
