# VisionAI – Real-Time Object Detection

**VisionAI** is a real-time computer vision application developed using Python, YOLO (You Only Look Once), and OpenCV. It detects and identifies multiple objects directly from a webcam feed and displays the results through a modern, interactive desktop dashboard built with Tkinter.

The application provides live object detection, bounding box visualization, confidence scores, configurable YOLO models, and real-time detection statistics.

## 🚀 Features

- **Real-Time Object Detection:** Detect objects continuously using a live webcam feed.
- **YOLO Integration:** Supports YOLOv8 Nano, YOLOv8 Small, and YOLO11 Nano model selection.
- **Bounding Box Visualization:** Highlights detected objects with bounding boxes and labels.
- **Confidence Scores:** Displays the confidence percentage for detected objects.
- **Adjustable Confidence Threshold:** Customize detection sensitivity.
- **Live Object Statistics:** Displays detected object categories and their counts.
- **FPS Monitoring:** Shows real-time processing performance.
- **Interactive Dashboard:** Modern dark-themed graphical user interface.
- **Camera Controls:** Easily start and stop webcam detection.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 / YOLO11 | Object detection |
| OpenCV | Webcam access and image processing |
| Tkinter | Desktop graphical interface |
| Pillow (PIL) | Image processing and display |
| Threading | Background detection processing |

## 📂 Project Structure

```text
VisionAI/
│
├── object_detection.py   # Basic object detection application
├── visionai_app.py       # Advanced VisionAI dashboard
│
├── yolov8n.pt            # YOLOv8 Nano model
├── yolov8s.pt            # YOLOv8 Small model
│
├── README.md             # Project documentation
└── requirements.txt      # Project dependencies
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/VisionAI.git
```

### 2. Navigate to the project directory

```bash
cd VisionAI
```

### 3. Install dependencies

```bash
pip install opencv-python ultralytics pillow
```

Alternatively, create a `requirements.txt` file:

```text
opencv-python
ultralytics
pillow
```

Install using:

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

Launch the advanced VisionAI application:

```bash
python visionai_app.py
```

Alternatively, run the basic application:

```bash
python object_detection.py
```

## 📸 How It Works

1. Launch the VisionAI desktop application.
2. Select the desired YOLO detection model.
3. Adjust the confidence threshold.
4. Click **Start Camera**.
5. The application accesses the webcam and processes live video frames.
6. YOLO identifies objects and generates bounding boxes.
7. Detected object names, confidence scores, and counts appear in the dashboard.
8. Click **Stop Camera** to end detection.

## 🧠 Supported Models

| Model | Description |
|---|---|
| YOLOv8n | Nano model optimized for faster inference |
| YOLOv8s | Small model offering a different speed and accuracy balance |
| YOLO11n | Compact model from the YOLO11 generation |

## 💡 Applications

- Smart surveillance systems
- Real-time video analytics
- Computer vision learning
- Automated object recognition
- AI-powered monitoring systems
- Educational and research projects

## 🔮 Future Improvements

- Object tracking across video frames.
- Detection history and analytics.
- Support for video file uploads.
- Object detection screenshots and recording.
- Custom-trained YOLO models.
- GPU acceleration support.

## 👨‍💻 Author

**Your Name**

GitHub: [Your GitHub Profile](https://github.com/your-username)

## 📄 License

This project is available for educational and development purposes. Add an appropriate open-source license before redistributing it.
