import time
import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from gtts import gTTS

st.set_page_config(page_title="AI Vision Assistant", layout="centered")
st.title("AI Vision Assistant")

KNOWN_WIDTH = 50.0      # cm (ଆବଶ୍ୟକ ଅନୁସାରେ ବଦଳାଇବେ)
KNOWN_DISTANCE = 100.0  # cm

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

def detect_road_directions(frame):
    h, w, _ = frame.shape
    roi = frame[int(h * 0.70):h, 0:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 50, 150)

    third = w // 3
    left_edge = np.mean(edges[:, 0:third] > 0)
    center_edge = np.mean(edges[:, third:2*third] > 0)
    right_edge = np.mean(edges[:, 2*third:w] > 0)

    threshold = 0.14
    open_dirs = []
    if left_edge < threshold:
        open_dirs.append("left")
    if center_edge < threshold:
        open_dirs.append("straight")
    if right_edge < threshold:
        open_dirs.append("right")

    if not open_dirs:
        return "No clear road ahead"
    if len(open_dirs) == 1:
        if open_dirs[0] == "straight":
            return "Road is straight ahead"
        return f"Road is to the {open_dirs[0]}"
    if len(open_dirs) == 2:
        return f"Road goes {open_dirs[0]} and {open_dirs[1]}"
    return "Road goes straight, left, and right"

def speak_text(text, lang="en"):
    tts = gTTS(text=text, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    st.audio(buf, format="audio/mp3", autoplay=True)

camera_photo = st.camera_input("Camera")

if camera_photo is not None:
    pil_img = Image.open(camera_photo).convert("RGB")
    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    results = model(frame)
    annotated_frame = results[0].plot()

    detected_items = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w_box = x2 - x1
            if w_box > 0:
                focal_length = (KNOWN_DISTANCE * KNOWN_WIDTH) / KNOWN_WIDTH
                distance = (KNOWN_WIDTH * focal_length) / w_box
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                detected_items.append(f"{label} at {int(distance)} cm")
                cv2.putText(
                    annotated_frame,
                    f"{label}: {int(distance)} cm",
                    (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

    road_info = detect_road_directions(frame)

    st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
    st.write("**Road:**", road_info)
    if detected_items:
        st.write("**Objects:**", ", ".join(detected_items))

    message = road_info
    if detected_items:
        message += ". " + ", ".join(detected_items[:3])

    # ୧ ସେକେଣ୍ଡ୍ ଗ୍ୟାପ୍
    time.sleep(1)
    speak_text(message, lang="en")
