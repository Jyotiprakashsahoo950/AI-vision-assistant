import io
import json
import time
import urllib.parse
import urllib.request
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO
from gtts import gTTS

st.set_page_config(page_title="AI Vision Assistant", page_icon="👁️", layout="centered")

KNOWN_WIDTH = 50.0          # cm
KNOWN_DISTANCE = 100.0      # cm
CLOSE_ALERT_CM = 60         # 60 cm ରୁ କମ୍ ଥିଲେ ସତର୍କତା
AUTO_RESET_SECONDS = 12     # ଭଏସ୍ ସରିବା ପରେ କ୍ୟାମେରା auto-reset ସମୟ

# Premium / Expensive Dark Glass Look CSS
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #172554 0%, #090d16 48%, #05070d 100%);
            color: #f8fafc;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.78), rgba(15, 23, 42, 0.88));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(10px);
        }
        .hero-badge {
            display: inline-block;
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            color: #ffffff;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.6px;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 8px;
            text-transform: uppercase;
        }
        .hero-title {
            font-size: 28px;
            font-weight: 800;
            margin: 0 0 6px 0;
            color: #ffffff;
        }
        .hero-sub {
            font-size: 14px;
            color: #cbd5e1;
            margin: 0;
            line-height: 1.5;
        }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 12px 16px;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28);
        }
        .stButton > button {
            width: 100%;
            border-radius: 12px;
            border: 1px solid rgba(96, 165, 250, 0.45);
            background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
            color: #ffffff;
            font-weight: 700;
            padding: 10px 18px;
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 26px rgba(79, 70, 229, 0.48);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

TRANSLATIONS = {
    "ଓଡ଼ିଆ": {
        "badge": "Smart Assistive AI • Vision + GPS",
        "title": "AI ଦୃଷ୍ଟି ସହାୟକ",
        "guide": "କ୍ୟାମେରାରୁ କେବଳ ଆଗରେ ଥିବା ଜିନିଷ ଓ ଦୂରତା ଭଏସ୍‌ରେ କୁହାଯିବ। ଭଏସ୍ ସରିବା ପରେ କ୍ୟାମେରା ଆପେଆପ୍ ରିଫ୍ରେଶ୍ ହେବ।",
        "camera_label": "କ୍ୟାମେରା - ଆଗର ଜିନିଷ ଦେଖିବା ପାଇଁ ଫଟୋ ନିଅନ୍ତୁ",
        "gtts_lang": "hi",
        "object_fmt": "{obj} {dist} ସେଣ୍ଟିମିଟର ଦୂରରେ ଅଛି",
        "close_warn": "ସାବଧାନ! {obj} ବହୁତ ପାଖରେ {dist} ସେଣ୍ଟିମିଟର ଦୂରରେ ଅଛି",
        "no_objects": "ଆଗରେ କୌଣସି ଜିନିଷ ଚିହ୍ନଟ ହୋଇନାହିଁ",
        "clear_voice_no_obj": "ଆଗରେ କୌଣସି ଜିନିଷ ନାହିଁ",
        "objects_label": "ଆଗରେ ଥିବା ଜିନିଷ",
        "nearest_label": "ସବୁଠାରୁ ପାଖ ଜିନିଷ",
        "gps_section": "📍 GPS / Map Location Voice & SOS",
        "gps_btn": "🗺️ Map ରୁ ସ୍ଥାନ ଓ ରାସ୍ତା ସୂଚନା ଭଏସ୍‌ରେ କୁହନ୍ତୁ",
        "gps_fetching": "GPS location ଓ map ସୂଚନା ଅଣାଯାଉଛି...",
        "gps_no_coord": "ପ୍ରଥମେ ତଳୁ Live GPS Location fetch କରନ୍ତୁ, ତା’ପରେ ଏହି ବଟନ୍ ଦବାନ୍ତୁ।",
        "gps_voice_fmt": "ଆପଣ ବର୍ତ୍ତମାନ {place} ପାଖରେ ଅଛନ୍ତି। ଅକ୍ଷାଂଶ {lat}, ଦ୍ରାଘିମା {lon}",
        "gps_voice_no_place": "ଆପଣଙ୍କ ବର୍ତ୍ତମାନର GPS ସ୍ଥାନ ମିଳିଛି। ଅକ୍ଷାଂଶ {lat}, ଦ୍ରାଘିମା {lon}",
        "resetting_note": "ଭଏସ୍ ସରିବା ପରେ କ୍ୟାମେରା ଆପେଆପ୍ ନୂଆ ଫଟୋ ପାଇଁ ପ୍ରସ୍ତୁତ ହେଉଛି...",
    },
    "English": {
        "badge": "Smart Assistive AI • Vision + GPS",
        "title": "AI Vision Assistant",
        "guide": "Camera announces only objects and distances ahead via voice. Camera auto-resets after voice finishes.",
        "camera_label": "Camera - Capture Photo to Detect Objects Ahead",
        "gtts_lang": "en",
        "object_fmt": "{obj} at {dist} cm",
        "close_warn": "Alert! {obj} is very close at {dist} cm",
        "no_objects": "No objects detected ahead",
        "clear_voice_no_obj": "No objects detected ahead",
        "objects_label": "Objects Ahead",
        "nearest_label": "Nearest Object",
        "gps_section": "📍 GPS / Map Location Voice & SOS",
        "gps_btn": "🗺️ Speak Location & Road Info from Map",
        "gps_fetching": "Fetching GPS location and map details...",
        "gps_no_coord": "Please fetch Live GPS Location below first, then press this button.",
        "gps_voice_fmt": "You are currently near {place}. Latitude {lat}, Longitude {lon}",
        "gps_voice_no_place": "Your current GPS location is found. Latitude {lat}, Longitude {lon}",
        "resetting_note": "Auto-resetting camera after voice output...",
    },
    "हिन्दी": {
        "badge": "Smart Assistive AI • Vision + GPS",
        "title": "AI दृष्टि सहायक",
        "guide": "कैमरा केवल आगे मौजूद वस्तुओं और दूरी को आवाज में बताता है। आवाज के बाद कैमरा अपने आप रीसेट होगा।",
        "camera_label": "कैमरा - आगे की वस्तु देखने के लिए फोटो लें",
        "gtts_lang": "hi",
        "object_fmt": "{obj} {dist} सेंटीमीटर दूर है",
        "close_warn": "सावधान! {obj} बहुत पास {dist} सेंटीमीटर दूर है",
        "no_objects": "आगे कोई वस्तु नहीं मिली",
        "clear_voice_no_obj": "आगे कोई वस्तु नहीं है",
        "objects_label": "आगे की वस्तुएं",
        "nearest_label": "सबसे पास की वस्तु",
        "gps_section": "📍 GPS / Map Location Voice & SOS",
        "gps_btn": "🗺️ Map से स्थान और रास्ता आवाज में बताएं",
        "gps_fetching": "GPS लोकेशन और मैप जानकारी ली जा रही है...",
        "gps_no_coord": "पहले नीचे Live GPS Location लें, फिर यह बटन दबाएं।",
        "gps_voice_fmt": "आप अभी {place} के पास हैं। अक्षांश {lat}, देशांतर {lon}",
        "gps_voice_no_place": "आपकी वर्तमान GPS लोकेशन मिल गई है। अक्षांश {lat}, देशांतर {lon}",
        "resetting_note": "आवाज के बाद कैमरा अपने आप रीसेट हो रहा है...",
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

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">{t["badge"]}</div>
        <h1 class="hero-title">{t["title"]}</h1>
        <p class="hero-sub">{t["guide"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def get_localized_object_name(label, lang):
    if label in OBJECT_NAMES:
        return OBJECT_NAMES[label].get(lang, label)
    return label


def speak_text(text, gtts_lang):
    tts = gTTS(text=text, lang=gtts_lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    st.audio(buf, format="audio/mp3", autoplay=True)


def reverse_geocode_place(lat, lon):
    try:
        params = urllib.parse.urlencode(
            {
                "lat": lat,
                "lon": lon,
                "format": "json",
                "zoom": 17,
                "addressdetails": 1,
            }
        )
        url = f"https://nominatim.openstreetmap.org/reverse?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AIVisionAssistantApp/1.0"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            addr = data.get("address", {})
            parts = []
            for key in ["road", "suburb", "neighbourhood", "village", "town", "city", "county"]:
                val = addr.get(key)
                if val and val not in parts:
                    parts.append(val)
            if parts:
                return ", ".join(parts[:3])
            display_name = data.get("display_name", "")
            if display_name:
                return ", ".join([p.strip() for p in display_name.split(",")[:3]])
    except Exception:
        pass
    return ""


# GPS Coordinates Store
if "gps_lat" not in st.session_state:
    st.session_state.gps_lat = None
if "gps_lon" not in st.session_state:
    st.session_state.gps_lon = None

query_params = st.query_params
if "lat" in query_params and "lon" in query_params:
    try:
        st.session_state.gps_lat = float(query_params["lat"])
        st.session_state.gps_lon = float(query_params["lon"])
    except ValueError:
        pass

with st.expander(t["gps_section"], expanded=False):
    components.html(
        """
        <div style="font-family: sans-serif; padding: 12px; border-radius: 12px; background: rgba(15, 23, 42, 0.92); color: #f8fafc; border: 1px solid rgba(148,163,184,0.25);">
            <button onclick="fetchGpsToApp()" style="padding: 9px 15px; background: linear-gradient(90deg, #0ea5e9, #2563eb); color: white; border: none; border-radius: 8px; cursor: pointer; font-weight: 700;">
                📍 Fetch Live GPS Location
            </button>
            <p id="gps_msg" style="margin-top: 8px; font-size: 13px; color: #cbd5e1;">Tap to capture current GPS coordinates.</p>
            <a id="wa_sos_btn" href="#" target="_blank" style="display: none; padding: 8px 14px; background: #dc2626; color: white; text-decoration: none; border-radius: 8px; font-weight: 700; margin-top: 6px; font-size: 13px;">
                🚨 Send SOS Location on WhatsApp
            </a>
        </div>

        <script>
        function fetchGpsToApp() {
            const msgEl = document.getElementById("gps_msg");
            const sosEl = document.getElementById("wa_sos_btn");
            if (!navigator.geolocation) {
                msgEl.innerText = "Geolocation is not supported by this browser.";
                return;
            }
            msgEl.innerText = "Getting GPS location...";
            navigator.geolocation.getCurrentPosition(
                function(pos) {
                    const lat = pos.coords.latitude.toFixed(6);
                    const lon = pos.coords.longitude.toFixed(6);
                    const mapUrl = `https://www.google.com/maps?q=${lat},${lon}`;
                    msgEl.innerHTML = `Lat: <b>${lat}</b>, Lon: <b>${lon}</b> • <a href="${mapUrl}" target="_blank" style="color:#38bdf8;">Open Map</a>`;
                    const sosText = encodeURIComponent(`Emergency! Need help. Live location: ${mapUrl}`);
                    sosEl.href = `https://wa.me/?text=${sosText}`;
                    sosEl.style.display = "inline-block";

                    try {
                        const parentUrl = new URL(window.parent.location.href);
                        parentUrl.searchParams.set("lat", lat);
                        parentUrl.searchParams.set("lon", lon);
                        window.parent.location.href = parentUrl.toString();
                    } catch (e) {}
                },
                function() {
                    msgEl.innerText = "Location permission denied. Please allow GPS access.";
                },
                { enableHighAccuracy: true, timeout: 10000 }
            );
        }
        </script>
        """,
        height=150,
    )

    if st.session_state.gps_lat is not None and st.session_state.gps_lon is not None:
        lat_val = st.session_state.gps_lat
        lon_val = st.session_state.gps_lon
        st.caption(f"Saved GPS: `{lat_val:.6f}, {lon_val:.6f}`")
        if st.button(t["gps_btn"], key="speak_gps_map_btn"):
            with st.spinner(t["gps_fetching"]):
                place_name = reverse_geocode_place(lat_val, lon_val)
            if place_name:
                gps_speech = t["gps_voice_fmt"].format(
                    place=place_name,
                    lat=f"{lat_val:.4f}",
                    lon=f"{lon_val:.4f}",
                )
            else:
                gps_speech = t["gps_voice_no_place"].format(
                    lat=f"{lat_val:.4f}",
                    lon=f"{lon_val:.4f}",
                )
            st.info(gps_speech)
            time.sleep(0.5)
            speak_text(gps_speech, t["gtts_lang"])
    else:
        if st.button(t["gps_btn"], key="speak_gps_map_disabled_btn"):
            st.warning(t["gps_no_coord"])


# Camera Section: କେବଳ ଆଗରେ ଥିବା ଜିନିଷ ଓ ଦୂରତା କହିବ
if "camera_key_id" not in st.session_state:
    st.session_state.camera_key_id = 0

camera_key = f"vision_camera_input_{st.session_state.camera_key_id}"
camera_photo = st.camera_input(t["camera_label"], key=camera_key)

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

    if detected_items:
        st.success(f"**{t['objects_label']}:** " + ", ".join(detected_items))
        spoken_parts = []
        closest_dist, closest_obj, _ = raw_detections[0]
        if closest_dist <= CLOSE_ALERT_CM:
            spoken_parts.append(
                t["close_warn"].format(obj=closest_obj, dist=closest_dist)
            )
        spoken_parts.extend(detected_items[:3])
        message = ". ".join(spoken_parts)
    else:
        st.write(t["no_objects"])
        message = t["clear_voice_no_obj"]

    time.sleep(1)
    speak_text(message, t["gtts_lang"])

    st.caption(t["resetting_note"])
    time.sleep(AUTO_RESET_SECONDS)
    st.session_state.camera_key_id += 1
    st.rerun()
