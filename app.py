# Smart Face Attendance
# Face detection : MTCNN (falls back to dlib HOG detector if TensorFlow/MTCNN is not installed)
# Face embedding : face_recognition (dlib ResNet, 128-d encodings)
# UI             : Streamlit
import csv
import os
import pickle
from datetime import datetime

import cv2
import face_recognition
import numpy as np
import streamlit as st

try:
    from mtcnn import MTCNN

    HAS_MTCNN = True
except Exception:  # TensorFlow / mtcnn not installed or broken
    HAS_MTCNN = False

DATA_FILE = "data/faces.pkl"
ATT_DIR = "Attendance"
os.makedirs("data", exist_ok=True)
os.makedirs(ATT_DIR, exist_ok=True)

st.set_page_config(page_title="Smart Face Attendance", layout="centered")
st.title("📸 Smart Face Attendance System")


# ------------------ HELPERS ------------------
@st.cache_resource
def get_detector():
    """Load MTCNN once (reloading it on every Streamlit rerun is very slow)."""
    return MTCNN() if HAS_MTCNN else None


detector = get_detector()
st.sidebar.caption("Detector: " + ("MTCNN" if HAS_MTCNN else "HOG (MTCNN not installed)"))

mode = st.sidebar.selectbox(
    "Select Mode",
    ["Add Face", "Mark Attendance", "Upload Photo & Mark Attendance", "View Attendance"],
)
threshold = st.sidebar.slider("Face Match Threshold (lower = stricter)", 0.3, 0.6, 0.45)


def detect_faces(rgb):
    """Return a list of (top, right, bottom, left) boxes, clamped to the image."""
    h, w = rgb.shape[:2]
    boxes = []
    if detector is not None:
        for det in detector.detect_faces(rgb):
            if det["confidence"] < 0.90:
                continue
            x, y, bw, bh = det["box"]
            top, left = max(0, y), max(0, x)  # MTCNN can return negative coords
            bottom, right = min(h, y + bh), min(w, x + bw)
            if bottom > top and right > left:
                boxes.append((top, right, bottom, left))
    else:
        boxes = face_recognition.face_locations(rgb)
    return boxes


def load_db():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "rb") as f:
            return pickle.load(f)
    return {"encodings": [], "names": []}


def save_db(db):
    with open(DATA_FILE, "wb") as f:
        pickle.dump(db, f)


def open_camera():
    # CAP_DSHOW avoids slow startup / MSMF errors on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def attendance_path(now):
    return f"{ATT_DIR}/Attendance_{now.strftime('%d-%m-%Y')}.csv"


def marked_today(now):
    path = attendance_path(now)
    if not os.path.isfile(path):
        return set()
    with open(path, newline="") as f:
        return {row["NAME"] for row in csv.DictReader(f)}


def mark(name, now):
    path = attendance_path(now)
    exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["NAME", "DATE", "TIME"])
        writer.writerow([name, now.strftime("%d-%m-%Y"), now.strftime("%H:%M:%S")])


def recognize(rgb, box, db):
    """Return (name, distance) for one face box."""
    enc = face_recognition.face_encodings(rgb, known_face_locations=[box])
    if not enc:
        return None, None
    distances = face_recognition.face_distance(np.array(db["encodings"]), enc[0])
    idx = int(np.argmin(distances))
    dist = float(distances[idx])
    return (db["names"][idx] if dist < threshold else "Unknown"), dist


def draw(frame, box, label):
    top, right, bottom, left = box
    color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    cv2.putText(frame, label, (left, max(20, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


# ------------------ ADD FACE ------------------
if mode == "Add Face":
    name = st.text_input("Enter Your Name").strip()
    samples = st.number_input("Number of samples", min_value=10, max_value=100, value=30, step=5)

    if st.button("Capture Face"):
        if not name:
            st.warning("Please enter a name first.")
        else:
            st.info("Look at the camera. Move your head slightly for better accuracy.")
            cap = open_camera()
            if not cap.isOpened():
                st.error("❌ Could not open the camera. Close other apps using it and try again.")
            else:
                encodings, frames_read = [], 0
                placeholder = st.empty()
                progress = st.progress(0)
                try:
                    while len(encodings) < samples and frames_read < 600:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frames_read += 1
                        if frames_read % 2:  # use every 2nd frame (less duplicates, faster)
                            continue
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        boxes = detect_faces(rgb)
                        if boxes:
                            # use only the largest face so nobody else gets enrolled
                            box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
                            enc = face_recognition.face_encodings(rgb, known_face_locations=[box])
                            if enc:
                                encodings.append(enc[0])
                                draw(frame, box, f"Collected: {len(encodings)}/{samples}")
                                progress.progress(len(encodings) / samples)
                        placeholder.image(frame, channels="BGR")
                finally:
                    cap.release()

                if encodings:
                    db = load_db()
                    db["encodings"].extend(encodings)
                    db["names"].extend([name] * len(encodings))
                    save_db(db)
                    st.success(f"✅ Saved {len(encodings)} face samples for {name}.")
                else:
                    st.error("❌ No face detected. Check lighting and camera position.")

    db = load_db()
    if db["names"]:
        st.caption("Registered: " + ", ".join(sorted(set(db["names"]))))

# ------------------ MARK ATTENDANCE (LIVE CAMERA) ------------------
elif mode == "Mark Attendance":
    db = load_db()
    if not db["names"]:
        st.error("❌ No face data found. Please add faces first.")
    else:
        run = st.checkbox("▶ Start camera (untick to stop)")
        status = st.empty()
        placeholder = st.empty()
        if run:
            cap = open_camera()
            if not cap.isOpened():
                st.error("❌ Could not open the camera. Close other apps using it and try again.")
            else:
                present = marked_today(datetime.now())
                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        now = datetime.now()

                        for box in detect_faces(rgb):
                            name, dist = recognize(rgb, box, db)
                            if name is None:
                                continue
                            if name != "Unknown" and name not in present:
                                present.add(name)
                                mark(name, now)
                            draw(frame, box, name if dist is None else f"{name} ({dist:.2f})")

                        placeholder.image(frame, channels="BGR")
                        status.write("### 🟢 Present today: " + (", ".join(sorted(present)) or "—"))
                finally:
                    cap.release()  # runs even when Streamlit stops the script on untick

# ------------------ UPLOAD PHOTO ------------------
elif mode == "Upload Photo & Mark Attendance":
    st.info("Upload a group photo to mark attendance.")
    db = load_db()
    image_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if image_file:
        if not db["names"]:
            st.error("❌ No face data found. Please add faces first.")
        else:
            file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if frame is None:
                st.error("Could not read that image.")
            else:
                if frame.shape[1] > 1280:  # shrink big photos so detection stays fast
                    scale = 1280 / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                now = datetime.now()
                already = marked_today(now)
                present = set()
                boxes = detect_faces(rgb)
                for box in boxes:
                    name, dist = recognize(rgb, box, db)
                    if name is None:
                        continue
                    if name != "Unknown":
                        present.add(name)
                        if name not in already:
                            mark(name, now)
                            already.add(name)
                    draw(frame, box, name)

                st.image(frame, channels="BGR")
                st.write(f"Faces detected: {len(boxes)}")
                if present:
                    st.success("✅ Attendance marked.")
                    st.write("### Present: " + ", ".join(sorted(present)))
                else:
                    st.warning("No registered faces recognised in this photo.")

# ------------------ VIEW ATTENDANCE ------------------
elif mode == "View Attendance":
    files = sorted([f for f in os.listdir(ATT_DIR) if f.endswith(".csv")], reverse=True)
    if files:
        selected = st.selectbox("Select Date", files)
        path = f"{ATT_DIR}/{selected}"
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        with open(path, "r") as f:
            st.download_button("📥 Download Attendance CSV", data=f.read(), file_name=selected, mime="text/csv")
        st.table(rows)
    else:
        st.info("No attendance records found.")
