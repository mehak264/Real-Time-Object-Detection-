# Real-Time Object Detection

This project implements a real-time object detection system using **OpenCV DNN** and a pretrained **MobileNet-SSD (Caffe) model**. It supports detection from webcam, images, and video files, drawing bounding boxes and confidence scores on detected objects.

---

## 🚀 Features
- ✔ Real-time detection using webcam  
- ✔ Image & video detection support  
- ✔ Lightweight MobileNet-SSD model  
- ✔ Bounding boxes + confidence labels  
- ✔ FPS counter for live detection  
- ✔ Simple Python script — easy to run  

---

## 🧠 Model
This project uses the pretrained **MobileNet-SSD Caffe model** trained on the VOC dataset.

Detected classes include:  
`person, dog, cat, car, bus, bicycle, tv, chair, train, bottle, and more`

---

## 📂 Project Structure
object-detection
┣ models
┃ ┣ deploy.prototxt
┃ ┗ mobilenet_iter_73000.caffemodel
┣ object_detection.py
┗ README.md


---

## 📦 Installation

Install dependencies:
```bash
pip install opencv-python numpy imutils

▶️ Run the Program
python object_detection.py

Then choose:
1 → Webcam
2 → Image
3 → Video

🎯 Output

Bounding boxes drawn on detected objects

Confidence % displayed

Smooth video rendering

Press q to exit.

🛠 Tech Stack

Python

OpenCV DNN

MobileNet-SSD (Caffe)

NumPy

📌 Use Cases

Smart surveillance

ML learning projects

Real-time vision applications

✨ Author

Developed by Sehar Mehak Shariff A

