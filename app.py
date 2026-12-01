import io
import time
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO
from gtts import gTTS

st.set_page_config(page_title="AI Vision Assistant", layout="centered")

KNOWN_WIDTH = 50.0      # cm
KNOWN_DISTANCE = 100.0  # cm

# ଭାଷା ଅନୁସାରେ ଲେଖା ଓ ସୁରକ୍ଷିତ gTTS language code
TRANSLATIONS = {
    "ଓଡ଼ିଆ": {
        "title": "AI ଦୃଷ୍ଟି ସହାୟକ (AI Vision Assistant)",
        "guide": "କ୍ୟାମେରା ଖୋଲି ଫଟୋ ନିଅନ୍ତୁ। ୧ ସେକେଣ୍ଡ୍ ପରେ ସ୍ପଷ୍ଟ ଭଏସ୍‌ରେ ସୂଚନା ଆସିବ ଏବଂ ୧୦ ସେକେଣ୍ଡ୍ ପରେ ପେଜ୍ ରିଫ୍ରେଶ୍ ହେବ।",
        "camera_label": "କ୍ୟାମେରା - ଫଟୋ ନେବା ପାଇଁ କ୍ଲିକ୍ କରନ୍ତୁ",
        "gtts_lang": "hi",
        "no_road": "ଆଗରେ ସ୍ପଷ୍ଟ ରାସ୍ତା ନାହିଁ",
        "straight": "ଆଗରେ ସିଧା ରାସ୍ତା ଅଛି",
        "single_dir": "ରାସ୍ତା {d1} ପଟକୁ ଅଛି",
        "two_dir": "ରାସ୍ତା {d1} ଓ {d2} ପଟକୁ ଯାଇଛି",
        "all_dir": "ରାସ୍ତା ସିଧା, ବାମ ଓ ଡାହାଣ ପଟକୁ ଯାଇଛି",
        "dir_names": {"left": "ବାମ", "straight": "ସିଧା", "right": "ଡାହାଣ"},
        "object_fmt": "{obj} {dist} ସେଣ୍ଟିମିଟର ଦୂରରେ ଅଛି",
        "road_label": "ରାସ୍ତା:",
        "objects_label": "ଜିନିଷ:",
    },
    "English": {
        "title": "AI Vision Assistant",
        "guide": "Open the camera and take a photo. Voice guidance plays after 1 second, and the page refreshes after 10 seconds.",
        "camera_label": "Camera - Click to Take Photo",
        "gtts_lang": "en",
        "no_road": "No clear road ahead",
        "straight": "Road is straight ahead",
        "single_dir": "Road is to the {d1}",
        "two_dir": "Road goes {d1} and {d2}",
        "all_dir": "Road goes straight, left, and right",
        "dir_names": {"left": "left", "straight": "straight", "right": "right"},
        "object_fmt": "{obj} at {dist} cm",
        "road_label": "Road:",
        "objects_label": "Objects:",
    },
    "हिन्दी": {
        "title": "AI दृष्टि सहायक (AI Vision Assistant)",
        "guide": "कैमरा खोलकर फोटो लें। 1 सेकंड बाद स्पष्ट आवाज सुनाई देगी और 10 सेकंड बाद पेज रिफ्रेश होगा।",
        "camera_label": "कैमरा - फोटो लेने के लिए क्लिक करें",
        "gtts_lang": "hi",
        "no_road": "आगे साफ रास्ता नहीं है",
        "straight": "आगे सीधा रास्ता है",
        "single_dir": "रास्ता {d1} की तरफ है",
        "two_dir": "रास्ता {d1} और {d2} की तरफ जाता है",
        "all_dir": "रास्ता सीधा, बाएं और दाएं जाता है",
        "dir_names": {"left": "बाएं", "straight": "सीधा", "right": "दाएं"},
        "object_fmt": "{obj} {dist} सेंटीमीटर दूर है",
        "road_label": "रास्ता:",
        "objects_label": "वस्तुएं:",
    },
}

OBJECT_NAMES = {
    "person": {"English": "person", "ଓଡ଼ିଆ": "ବ୍ୟକ୍ତି", "हिन्दी": "व्यक्ति"},
    "car": {"English": "car", "ଓଡ଼ିଆ": "କାର୍", "हिन्दी": "कार"},
    "motorcycle": {"English": "motorcycle", "ଓଡ଼ିଆ": "ବାଇକ୍", "हिन्दी": "बाइक"},
    "bicycle": {"English": "bicycle", "ଓଡ଼ିଆ": "ସାଇକେଲ୍", "हिन्दी": "साइकिल"},
    "bus": {"English": "bus", "ଓଡ଼ିଆ": "ବସ୍", "हिन्दी": "बस"},
    "truck": {"English": "truck", "ଓଡ଼ିଆ": "ଟ୍ରକ୍", "हिन्दी": "ट्रक"},
    "dog": {"English": "dog", "ଓଡ଼ିଆ": "କୁକୁର", "हिन्दी": "कुत्ता"},
    "cat": {"English": "cat", "ଓଡ଼ିଆ": "ବିଲେଇ", "हिन्दी": "बिल्ली"},
    "chair": {"English": "chair", "ଓଡ଼ିଆ": "ଚେୟାର୍", "हिन्दी": "कुर्सी"},
    "table": {"English": "table", "ଓଡ଼ିଆ": "ଟେବୁଲ୍", "हिन्दी": "मेज"},
    "bottle": {"English": "bottle", "ଓଡ଼ିଆ": "ବୋତଲ୍", "हिन्दी": "बोतल"},
    "cell phone": {"English": "cell phone", "ଓଡ଼ିଆ": "ମୋବାଇଲ୍", "हिन्दी": "मोबाइल"},
}


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()

selected_lang = st.selectbox(
    "Language / ଭାଷା / भाषा",
    ["ଓଡ଼ିଆ", "English", "हिन्दी"],
    key="language_selector",
)
t = TRANSLATIONS[selected_lang]

st.title(t["title"])
st.caption(t["guide"])


def get_localized_object_name(label, lang):
    if label in OBJECT_NAMES:
        return OBJECT_NAMES[label].get(lang, label)
    return label


def detect_road_directions(frame, lang_pack):
    h, w, _ = frame.shape
    roi = frame[int(h * 0.70):h, 0:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 50, 150)

    third = w // 3
    left_edge = np.mean(edges[:, 0:third] > 0)
    center_edge = np.mean(edges[:, third:2 * third] > 0)
    right_edge = np.mean(edges[:, 2 * third:w] > 0)

    threshold = 0.14
    open_dirs = []
    if left_edge < threshold:
        open_dirs.append("left")
    if center_edge < threshold:
        open_dirs.append("straight")
    if right_edge < threshold:
        open_dirs.append("right")

    d_names = lang_pack["dir_names"]
    if not open_dirs:
        return lang_pack["no_road"]
    if len(open_dirs) == 1:
        if open_dirs[0] == "straight":
            return lang_pack["straight"]
        return lang_pack["single_dir"].format(d1=d_names[open_dirs[0]])
    if len(open_dirs) == 2:
        return lang_pack["two_dir"].format(
            d1=d_names[open_dirs[0]],
            d2=d_names[open_dirs[1]],
        )
    return lang_pack["all_dir"]


def speak_text(text, gtts_lang):
    tts = gTTS(text=text, lang=gtts_lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    st.audio(buf, format="audio/mp3", autoplay=True)


# କେବଳ ଗୋଟିଏ camera widget ଓ unique key
camera_photo = st.camera_input(t["camera_label"], key="vision_camera_input")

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
                raw_label = model.names[cls_id]
                shown_obj = get_localized_object_name(raw_label, selected_lang)
                dist_int = int(distance)
                detected_items.append(
                    t["object_fmt"].format(obj=shown_obj, dist=dist_int)
                )
                cv2.putText(
                    annotated_frame,
                    f"{raw_label}: {dist_int} cm",
                    (int(x1), max(20, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

    road_info = detect_road_directions(frame, t)

    st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
    st.write(f"**{t['road_label']}** {road_info}")
    if detected_items:
        st.write(f"**{t['objects_label']}** {', '.join(detected_items)}")

    # ସ୍ପଷ୍ଟ ଭଏସ୍ ପାଇଁ ବିରାମ (pause) ସହିତ ସନ୍ଦେଶ
    spoken_parts = [road_info] + detected_items[:3]
    message = ". ".join(spoken_parts)

    # ୧ ସେକେଣ୍ଡ୍ ଗ୍ୟାପ୍
    time.sleep(1)
    speak_text(message, t["gtts_lang"])

    # ୧୦ ସେକେଣ୍ଡ୍ (10000 ms) ପରେ ପେଜ୍ ରିଫ୍ରେଶ୍ ହେବ
    components.html(
        """
        <script>
            setTimeout(function() {
                try {
                    window.parent.location.reload();
                } catch (e) {
                    window.location.reload();
                }
            }, 10000);
        </script>
        """,
        height=0,
    )
