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

KNOWN_WIDTH = 50.0        # cm
KNOWN_DISTANCE = 100.0    # cm
CLOSE_ALERT_CM = 60       # 60 cm ରୁ କମ୍ ଦୂରତା ଥିଲେ ସତର୍କତା

TRANSLATIONS = {
    "ଓଡ଼ିଆ": {
        "title": "AI ଦୃଷ୍ଟି ସହାୟକ (AI Vision Assistant)",
        "guide": "ଫୋନ୍‌ରେ କ୍ୟାମେରା ଖୋଲି Back Camera ଚୟନ କରନ୍ତୁ ଓ ଫଟୋ ନିଅନ୍ତୁ। ୧ ସେକେଣ୍ଡ୍ ପରେ ସ୍ପଷ୍ଟ ଭଏସ୍‌ରେ ରାସ୍ତା ଓ ଜିନିଷର ସୂଚନା ଆସିବ।",
        "camera_label": "କ୍ୟାମେରା - ଫଟୋ ନେବା ପାଇଁ କ୍ଲିକ୍ କରନ୍ତୁ",
        "gtts_lang": "hi",
        "no_road": "ଆଗରେ ସ୍ପଷ୍ଟ ରାସ୍ତା ନାହିଁ",
        "straight": "ଆଗରେ ସିଧା ରାସ୍ତା ଅଛି",
        "single_dir": "ରାସ୍ତା {d1} ପଟକୁ ଅଛି",
        "two_dir": "ରାସ୍ତା {d1} ଓ {d2} ପଟକୁ ଯାଇଛି",
        "all_dir": "ରାସ୍ତା ସିଧା, ବାମ ଓ ଡାହାଣ ପଟକୁ ଯାଇଛି",
        "dir_names": {"left": "ବାମ", "straight": "ସିଧା", "right": "ଡାହାଣ"},
        "object_fmt": "{obj} {dist} ସେଣ୍ଟିମିଟର ଦୂରରେ ଅଛି",
        "close_warn": "ସାବଧାନ! {obj} ବହୁତ ପାଖରେ {dist} ସେଣ୍ଟିମିଟର ଦୂରରେ ଅଛି",
        "road_label": "ଦିଗ / ରାସ୍ତା",
        "objects_label": "ଚିହ୍ନଟ ଜିନିଷ",
        "nearest_label": "ସବୁଠାରୁ ପାଖ",
        "no_objects": "ଆଗରେ କୌଣସି ଜିନିଷ ଚିହ୍ନଟ ହୋଇନାହିଁ",
        "gps_expander": "📍 Live GPS Location ଓ Emergency SOS",
        "reset_btn": "🔄 ନୂଆ ଫଟୋ / Clear Photo",
    },
    "English": {
        "title": "AI Vision Assistant",
        "guide": "Open the camera, switch to Back Camera on your phone, and take a photo. Voice guidance plays after 1 second.",
        "camera_label": "Camera - Click to Take Photo",
        "gtts_lang": "en",
        "no_road": "No clear road ahead",
        "straight": "Road is straight ahead",
        "single_dir": "Road is to the {d1}",
        "two_dir": "Road goes {d1} and {d2}",
        "all_dir": "Road goes straight, left, and right",
        "dir_names": {"left": "left", "straight": "straight", "right": "right"},
        "object_fmt": "{obj} at {dist} cm",
        "close_warn": "Alert! {obj} is very close at {dist} cm",
        "road_label": "Path / Direction",
        "objects_label": "Detected Objects",
        "nearest_label": "Nearest Object",
        "no_objects": "No objects detected ahead",
        "gps_expander": "📍 Live GPS Location & Emergency SOS",
        "reset_btn": "🔄 Take New Photo / Clear Photo",
    },
    "हिन्दी": {
        "title": "AI दृष्टि सहायक (AI Vision Assistant)",
        "guide": "फोन में कैमरा खोलकर Back Camera चुनें और फोटो लें। 1 सेकंड बाद रास्ता और वस्तुओं की स्पष्ट आवाज सुनाई देगी।",
        "camera_label": "कैमरा - फोटो लेने के लिए क्लिक करें",
        "gtts_lang": "hi",
        "no_road": "आगे साफ रास्ता नहीं है",
        "straight": "आगे सीधा रास्ता है",
        "single_dir": "रास्ता {d1} की तरफ है",
        "two_dir": "रास्ता {d1} और {d2} की तरफ जाता है",
        "all_dir": "रास्ता सीधा, बाएं और दाएं जाता है",
        "dir_names": {"left": "बाएं", "straight": "सीधा", "right": "दाएं"},
        "object_fmt": "{obj} {dist} सेंटीमीटर दूर है",
        "close_warn": "सावधान! {obj} बहुत पास {dist} सेंटीमीटर दूर है",
        "road_label": "दिशा / रास्ता",
        "objects_label": "पहचानी गई वस्तुएं",
        "nearest_label": "सबसे पास",
        "no_objects": "आगे कोई वस्तु नहीं मिली",
        "gps_expander": "📍 Live GPS Location और Emergency SOS",
        "reset_btn": "🔄 नई फोटो / Clear Photo",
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

# GPS ଓ Emergency SOS Section
with st.expander(t["gps_expander"], expanded=False):
    components.html(
        """
        <div style="font-family: sans-serif; padding: 10px; border-radius: 8px; background: #1e293b; color: white;">
            <button onclick="getLocation()" style="padding: 8px 14px; background: #2563eb; color: white; border: none; border-radius: 6px; cursor: pointer; font-weight: bold;">
                📍 Get Current GPS Location
            </button>
            <p id="loc_status" style="margin-top: 8px; font-size: 14px;">Click button to fetch live GPS coordinates.</p>
            <a id="sos_link" href="#" target="_blank" style="display: none; padding: 8px 14px; background: #dc2626; color: white; text-decoration: none; border-radius: 6px; font-weight: bold; margin-top: 6px;">
                🚨 Send SOS Location on WhatsApp
            </a>
        </div>

        <script>
        function getLocation() {
            const status = document.getElementById("loc_status");
            const sosLink = document.getElementById("sos_link");
            if (!navigator.geolocation) {
                status.innerText = "GPS is not supported by this browser.";
                return;
            }
            status.innerText = "Fetching GPS location...";
            navigator.geolocation.getCurrentPosition(
                function(position) {
                    const lat = position.coords.latitude.toFixed(6);
                    const lon = position.coords.longitude.toFixed(6);
                    const mapsUrl = `https://www.google.com/maps?q=${lat},${lon}`;
                    status.innerHTML = `Latitude: <b>${lat}</b>, Longitude: <b>${lon}</b><br><a href="${mapsUrl}" target="_blank" style="color: #38bdf8;">Open in Google Maps</a>`;
                    const msg = encodeURIComponent(`Emergency! I need help. My current location: ${mapsUrl}`);
                    sosLink.href = `https://wa.me/?text=${msg}`;
                    sosLink.style.display = "inline-block";
                },
                function(error) {
                    status.innerText = "Location permission denied or unavailable. Please allow Location access.";
                }
            );
        }
        </script>
        """,
        height=155,
    )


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

    threshold = 0.20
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


# ଗୋଟିଏ ସ୍ଥିର key ରଖିଲେ ଫୋନ୍‌ରେ କ୍ୟାମେରା ବାରମ୍ବାର ରିସେଟ୍ ହୋଇ front camera କୁ ଯିବ ନାହିଁ
camera_photo = st.camera_input(t["camera_label"], key="vision_camera_main")

if camera_photo is not None:
    pil_img = Image.open(camera_photo).convert("RGB")
    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    results = model(frame, conf=0.45)
    annotated_frame = results[0].plot()

    raw_detections = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w_box = x2 - x1
            if w_box > 0:
                focal_length = (KNOWN_DISTANCE * KNOWN_WIDTH) / KNOWN_WIDTH
                distance = (KNOWN_WIDTH * focal_length) / w_box
                dist_int = max(1, int(distance))
                cls_id = int(box.cls[0])
                raw_label = model.names[cls_id]
                shown_obj = get_localized_object_name(raw_label, selected_lang)
                raw_detections.append((dist_int, shown_obj, raw_label))

    raw_detections.sort(key=lambda item: item[0])

    detected_items = [
        t["object_fmt"].format(obj=obj_name, dist=dist_val)
        for dist_val, obj_name, _ in raw_detections
    ]

    road_info = detect_road_directions(frame, t)

    st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label=t["objects_label"], value=len(raw_detections))
    with col2:
        nearest_text = (
            f"{raw_detections[0][1]} ({raw_detections[0][0]} cm)"
            if raw_detections
            else "-"
        )
        st.metric(label=t["nearest_label"], value=nearest_text)

    st.info(f"**{t['road_label']}:** {road_info}")

    if detected_items:
        st.success(f"**{t['objects_label']}:** " + ", ".join(detected_items))
    else:
        st.write(t["no_objects"])

    spoken_parts = [road_info]
    if raw_detections:
        closest_dist, closest_obj, _ = raw_detections[0]
        if closest_dist <= CLOSE_ALERT_CM:
            spoken_parts.append(
                t["close_warn"].format(obj=closest_obj, dist=closest_dist)
            )
        spoken_parts.extend(detected_items[:3])

    message = ". ".join(spoken_parts)

    time.sleep(1)
    speak_text(message, t["gtts_lang"])

    st.caption("ନୂଆ ଫଟୋ ନେବା ପାଇଁ କ୍ୟାମେରା ତଳେ ଥିବା 'Clear photo' ଉପରେ କ୍ଲିକ୍ କରନ୍ତୁ — ଏହାଦ୍ୱାରା ଆପଣଙ୍କ Back Camera ଚାଲୁ ରହିବ।")
