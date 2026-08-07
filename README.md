# 📸 Smart Face Attendance System using MTCNN + FaceNet

A Smart Face Attendance System built with **Python**, **Streamlit**, **MTCNN**, and **face_recognition (FaceNet-based embeddings)**. The system detects and recognizes faces in real-time through a webcam or uploaded images and automatically marks attendance in CSV format.

---

# 🚀 Features

- ✅ Face Registration using Webcam
- ✅ Collects 100 face embeddings for better accuracy
- ✅ Face Detection using MTCNN
- ✅ Face Recognition using FaceNet Embeddings (`face_recognition`)
- ✅ Real-time Attendance through Webcam
- ✅ Attendance from Uploaded Group Photos
- ✅ Automatic CSV Attendance Generation
- ✅ View and Download Attendance Records
- ✅ Adjustable Face Matching Threshold

---

# 📂 Project Structure

```
Smart-Face-Attendance/
│
├── app.py
├── README.md
│
├── data/
│   ├── face_encodings.pkl
│   └── names.pkl
│
├── Attendance/
│   ├── Attendance_01-01-2026.csv
│   └── Attendance_02-01-2026.csv
│
└── requirements.txt
```

---

# 🛠 Technologies Used

- Python 3.10+
- Streamlit
- OpenCV
- NumPy
- face_recognition
- dlib
- MTCNN
- Pickle
- CSV

---

# 📦 Installation

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/Smart-Face-Attendance.git

cd Smart-Face-Attendance
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is unavailable:

```bash
pip install streamlit
pip install opencv-python
pip install numpy
pip install mtcnn
pip install face_recognition
```

---

# ▶️ Run the Project

```bash
streamlit run app.py
```

The application will open automatically in your browser.

Usually at:

```
http://localhost:8501
```

---

# 📖 How It Works

## Step 1 – Add Face

- Enter your name.
- Click **Capture Face**.
- Webcam opens.
- System collects **100 face encodings**.
- Encodings are stored inside

```
data/face_encodings.pkl
```

Names are stored inside

```
data/names.pkl
```

---

## Step 2 – Mark Attendance

Click

```
Start Attendance
```

The webcam detects faces in real time.

For each detected face:

- Face Detection → MTCNN
- Face Encoding → FaceNet (`face_recognition`)
- Compare with stored embeddings
- If matched:
  - Name displayed
  - Attendance saved

Attendance is recorded only once per session.

---

## Step 3 – Upload Group Photo

Instead of using a webcam:

- Upload a JPG/PNG image
- Detect all faces
- Recognize known faces
- Automatically mark attendance

---

## Step 4 – View Attendance

Select any attendance CSV.

Features:

- View Attendance Table
- Download CSV

---

# 📊 Attendance Format

Example CSV

| NAME | DATE | TIME |
|------|------|------|
| John | 02-07-2026 | 10:21:11 |
| Alice | 02-07-2026 | 10:22:08 |

---

# 🧠 Face Recognition Pipeline

```
Input Image
      │
      ▼
MTCNN Face Detection
      │
      ▼
Face Cropping
      │
      ▼
Face Encoding (FaceNet)
      │
      ▼
Distance Comparison
      │
      ▼
Known ?
   │       │
 Yes      No
 │         │
 ▼         ▼
Attendance Unknown
```

---

# 📁 Generated Files

## Face Database

```
data/
```

Contains

```
face_encodings.pkl
names.pkl
```

---

## Attendance Records

```
Attendance/
```

Example

```
Attendance_05-08-2026.csv
Attendance_06-08-2026.csv
```

---

# ⚙ Adjustable Threshold

The sidebar provides a threshold slider.

Default:

```
0.5
```

Lower value:

- More strict
- Fewer false positives

Higher value:

- More flexible
- May increase false matches

---

# 💡 Advantages

- Fast face detection
- High recognition accuracy
- No manual attendance
- Supports multiple people
- CSV export
- Easy-to-use Streamlit interface
- Lightweight implementation

---

# ⚠ Limitations

- Requires good lighting.
- Performance may decrease with low-resolution images.
- Recognition accuracy depends on the quality of stored face embeddings.
- Attendance is stored locally.

---

# 🔮 Future Enhancements

- Face Anti-Spoofing
- Liveness Detection
- Masked Face Recognition
- Database (MySQL/PostgreSQL)
- Cloud Storage
- Email Attendance Reports
- SMS Notifications
- QR + Face Hybrid Attendance
- Multi-Camera Support
- Admin Login
- Student Dashboard

---

# 📷 Application Modules

- Add Face
- Mark Attendance
- Upload Photo & Mark Attendance
- View Attendance

---

# 📚 Dependencies

```
streamlit
opencv-python
numpy
face_recognition
mtcnn
dlib
pickle
csv
datetime
```

---

# 👨‍💻 Author

**Mohit Patidar**

Artificial Intelligence & Machine Learning

---
