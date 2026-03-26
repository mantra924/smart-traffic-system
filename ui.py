import streamlit as st
import pandas as pd
import numpy as np
import cv2
import time
import os
import sys
import random
import glob
import re


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controller import calculate_signal_time, select_lane

st.set_page_config(page_title="Smart Traffic System", layout="wide", page_icon="🚦")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');
    html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; }
    h1, h2, h3 { font-family: 'Syne', sans-serif !important; }
    .stApp { background: #0d0d0d; color: #f0f0f0; }
    .metric-card {
        background: #1a1a1a; border: 1px solid #2a2a2a;
        border-radius: 12px; padding: 20px; text-align: center;
    }
    .metric-card.active { border-color: #00ff88; box-shadow: 0 0 20px rgba(0,255,136,0.2); }
    .lane-label { font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 2px; }
    .lane-count { font-size: 2.5rem; font-weight: 700; color: #f0f0f0; }
    .lane-count.active { color: #00ff88; }
    .signal-box {
        background: #1a1a1a; border: 2px solid #00ff88;
        border-radius: 16px; padding: 28px; text-align: center;
        box-shadow: 0 0 30px rgba(0,255,136,0.15);
    }
    .signal-lane { font-size: 2rem; font-weight: 800; color: #00ff88; }
    .signal-time { font-size: 3.5rem; font-weight: 700; color: #fff; }
    .feed-label {
        background: #1a1a1a; border: 1px solid #2a2a2a;
        border-radius: 8px; padding: 6px 12px;
        font-size: 0.75rem; color: #888;
        text-transform: uppercase; letter-spacing: 2px;
        text-align: center; margin-bottom: 4px;
    }
    .feed-label.active { border-color: #00ff88; color: #00ff88; }
    .badge {
        display: inline-block; padding: 2px 8px;
        border-radius: 4px; font-size: 0.7rem;
        font-weight: 700; letter-spacing: 1px;
    }
    .badge-video  { background: #1a3a2a; color: #00ff88; border: 1px solid #00ff88; }
    .badge-webcam { background: #1a2a3a; color: #00aaff; border: 1px solid #00aaff; }
    .badge-cctv   { background: #3a2a1a; color: #ffaa00; border: 1px solid #ffaa00; }
    .badge-yt     { background: #3a1a1a; color: #ff4444; border: 1px solid #ff4444; }
    .yt-selected {
        background: #1a1a1a; border: 2px solid #ff4444;
        border-radius: 10px; padding: 10px 14px;
        font-size: 0.8rem; color: #f0f0f0; margin-top: 8px;
    }
    iframe { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── YOLO loader ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading YOLO model...")
def load_yolo():
    weights = os.path.join(BASE_DIR, "yolov3.weights")
    cfg     = os.path.join(BASE_DIR, "yolov3.cfg")
    names   = os.path.join(BASE_DIR, "coco.names")
    if not os.path.exists(weights):
        return None, None, None
    net = cv2.dnn.readNet(weights, cfg)
    with open(names) as f:
        classes = f.read().strip().split("\n")
    layer_names   = net.getLayerNames()
    output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers()]
    return net, classes, output_layers

VEHICLE_CLASSES = ["car", "bus", "truck", "motorbike"]
LANE_COLORS = {
    "North": (0, 255, 136),
    "South": (0, 180, 255),
    "East":  (255, 180, 0),
    "West":  (255, 80,  80),
}
VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"]


# ── YouTube helpers ───────────────────────────────────────────────────────────
def extract_video_id(url):
    patterns = [
        r"(?:v=|youtu\.be/|embed/|shorts/|live/)([a-zA-Z0-9_-]{11})"
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

def get_youtube_stream_url(youtube_url):
    """Extract direct stream URL using yt-dlp."""
    try:
        import yt_dlp
        ydl_opts = {
            "format":      "best[ext=mp4]/best",
            "quiet":       True,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            return info.get("url"), info.get("title", "YouTube stream")
    except ImportError:
        return None, "yt-dlp not installed — run: pip install yt-dlp"
    except Exception as e:
        return None, str(e)


# ── Source helpers ────────────────────────────────────────────────────────────
def find_video_files(folder):
    files = []
    if not os.path.exists(folder):
        return files
    for ext in VIDEO_EXTS:
        files += glob.glob(os.path.join(folder, f"*{ext}"))
        files += glob.glob(os.path.join(folder, f"*{ext.upper()}"))
    return sorted(set(files))


def detect_webcams(max_check=5):
    available = []
    for i in range(max_check):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
        cap.release()
    return available


def detect_cctv_streams(rtsp_list):
    available = []
    for name, url in rtsp_list.items():
        if not url or url == "rtsp://":
            continue
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append((name, url))
        cap.release()
    return available


# ── Detection helpers ─────────────────────────────────────────────────────────
def detect_on_frame(frame, net, classes, output_layers, lane=""):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True)
    net.setInput(blob)
    outputs = net.forward(output_layers)
    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            scores     = detection[5:]
            class_id   = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > 0.3 and classes[class_id] in VEHICLE_CLASSES:
                cx=int(detection[0]*w); cy=int(detection[1]*h)
                bw=int(detection[2]*w); bh=int(detection[3]*h)
                boxes.append([cx-bw//2, cy-bh//2, bw, bh])
                confidences.append(confidence)
                class_ids.append(class_id)
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)
    count = 0
    color = LANE_COLORS.get(lane, (0,255,136))
    if len(indices) > 0:
        for i in indices.flatten():
            x,y,bw,bh = boxes[i]
            label = classes[class_ids[i]]
            count += 1
            cv2.rectangle(frame,(x,y),(x+bw,y+bh),color,2)
            cv2.putText(frame,f"{label} {confidences[i]:.2f}",
                        (x,max(y-6,10)),cv2.FONT_HERSHEY_SIMPLEX,0.45,color,1)
    return frame, count


def draw_quadrants_on_frame(frame, quadrants, active_lane):
    overlay = frame.copy()
    h, w    = frame.shape[:2]
    for lane,(x1,y1,x2,y2) in quadrants.items():
        x1c=max(0,min(x1,w-1)); y1c=max(0,min(y1,h-1))
        x2c=max(0,min(x2,w));   y2c=max(0,min(y2,h))
        color     = LANE_COLORS[lane]
        thickness = 3 if lane==active_lane else 1
        if lane==active_lane:
            cv2.rectangle(overlay,(x1c,y1c),(x2c,y2c),color,-1)
        cv2.rectangle(frame,(x1c,y1c),(x2c,y2c),color,thickness)
        cv2.putText(frame,lane,(x1c+8,y1c+22),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)
    cv2.addWeighted(overlay,0.07,frame,0.93,0,frame)
    return frame


def get_quadrants(frame, manual, sliders=None):
    h, w = frame.shape[:2]
    if not manual or sliders is None:
        mh, mw = h//2, w//2
        return {"North":(0,0,mw,mh),"South":(0,mh,mw,h),
                "East":(mw,0,w,mh),"West":(mw,mh,w,h)}
    def pct(v,total): return int(v*total/100)
    s = sliders
    return {
        "North":(pct(s["n_x1"],w),pct(s["n_y1"],h),pct(s["n_x2"],w),pct(s["n_y2"],h)),
        "South":(pct(s["s_x1"],w),pct(s["s_y1"],h),pct(s["s_x2"],w),pct(s["s_y2"],h)),
        "East": (pct(s["e_x1"],w),pct(s["e_y1"],h),pct(s["e_x2"],w),pct(s["e_y2"],h)),
        "West": (pct(s["w_x1"],w),pct(s["w_y1"],h),pct(s["w_x2"],w),pct(s["w_y2"],h)),
    }


def process_source(source, net, classes, output_layers, manual, sliders):
    cap = cv2.VideoCapture(source)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        blank = np.zeros((432,768,3),dtype=np.uint8)
        cv2.putText(blank,"Cannot read source",(200,216),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,136),2)
        return {"North":0,"South":0,"East":0,"West":0}, blank, {}
    quadrants   = get_quadrants(frame, manual, sliders)
    counts      = {}
    quad_frames = {}
    h, w        = frame.shape[:2]
    for lane,(x1,y1,x2,y2) in quadrants.items():
        x1c=max(0,min(x1,w-1)); y1c=max(0,min(y1,h-1))
        x2c=max(0,min(x2,w));   y2c=max(0,min(y2,h))
        if x2c<=x1c or y2c<=y1c:
            counts[lane]=0; quad_frames[lane]=np.zeros((100,100,3),dtype=np.uint8); continue
        region=frame[y1c:y2c,x1c:x2c].copy()
        ann,count=detect_on_frame(region,net,classes,output_layers,lane)
        counts[lane]=count; quad_frames[lane]=ann
        frame[y1c:y2c,x1c:x2c]=ann
    active = select_lane(counts)
    full   = draw_quadrants_on_frame(frame, quadrants, active)
    return counts, full, quad_frames


def get_sim_data(manual, sliders):
    counts    = {l: random.randint(0,40) for l in ["North","South","East","West"]}
    frame     = np.zeros((432,768,3),dtype=np.uint8)
    quadrants = get_quadrants(frame, manual, sliders)
    active    = select_lane(counts)
    h, w      = frame.shape[:2]
    for lane,(x1,y1,x2,y2) in quadrants.items():
        x1c=max(0,min(x1,w-1)); y1c=max(0,min(y1,h-1))
        x2c=max(0,min(x2,w));   y2c=max(0,min(y2,h))
        if x2c<=x1c or y2c<=y1c: continue
        col=LANE_COLORS[lane]; count=counts[lane]
        for _ in range(min(count,12)):
            rx=x1c+random.randint(5,max(6,x2c-x1c-55))
            ry=y1c+random.randint(5,max(6,y2c-y1c-30))
            cv2.rectangle(frame,(rx,ry),(rx+random.randint(20,50),ry+random.randint(12,25)),col,-1)
        cv2.putText(frame,f"{lane}: {count}",(x1c+6,y1c+20),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)
    frame = draw_quadrants_on_frame(frame, quadrants, active)
    return counts, frame


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## Detection Mode")
    mode     = st.radio("", ["Simulator", "Real AI"])
    use_real = mode == "Real AI"

    selected_source = None

    if use_real:
        st.markdown("---")
        st.markdown("## Video Source")
        source_type = st.radio("Source type",
                               ["Video File", "Webcam", "CCTV / RTSP", "YouTube"])

        # ── VIDEO FILE ────────────────────────────────────────────────
        if source_type == "Video File":
            st.markdown("#### Video folder")
            video_folder = st.text_input("Folder path", value=BASE_DIR)
            video_files  = find_video_files(video_folder)
            if video_files:
                st.success(f"{len(video_files)} video(s) found")
                file_names  = [os.path.basename(f) for f in video_files]
                chosen_name = st.selectbox("Select video", file_names)
                selected_source = video_files[file_names.index(chosen_name)]
                cap = cv2.VideoCapture(selected_source)
                ret, thumb = cap.read()
                fps    = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if ret:
                    dur = frames/fps if fps > 0 else 0
                    st.image(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB),
                             caption=f"{chosen_name} — {dur:.0f}s",
                             use_container_width=True)
            else:
                st.warning("No video files found.")
                st.info("Drop video files into your project folder.")

        # ── WEBCAM ────────────────────────────────────────────────────
        elif source_type == "Webcam":
            st.markdown("#### Available webcams")
            with st.spinner("Scanning webcams..."):
                webcams = detect_webcams(max_check=5)
            if webcams:
                st.success(f"{len(webcams)} webcam(s) found")
                cam_labels  = [f"Webcam {i}" for i in webcams]
                chosen_cam  = st.selectbox("Select webcam", cam_labels)
                cam_index   = webcams[cam_labels.index(chosen_cam)]
                selected_source = cam_index
                cap = cv2.VideoCapture(cam_index)
                ret, preview = cap.read()
                cap.release()
                if ret:
                    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                             caption=f"Webcam {cam_index} preview",
                             use_container_width=True)
            else:
                st.warning("No webcams detected.")

        # ── CCTV / RTSP ───────────────────────────────────────────────
        elif source_type == "CCTV / RTSP":
            st.markdown("#### CCTV / RTSP streams")
            if "cctv_list" not in st.session_state:
                st.session_state.cctv_list = {"CCTV 1":"rtsp://","CCTV 2":"rtsp://"}
            updated = {}
            for name, url in st.session_state.cctv_list.items():
                c1, c2 = st.columns([1,2])
                with c1: new_name = st.text_input("Name", value=name, key=f"n_{name}")
                with c2: new_url  = st.text_input("URL",  value=url,  key=f"u_{name}")
                updated[new_name] = new_url
            st.session_state.cctv_list = updated
            if st.button("+ Add CCTV"):
                n = len(st.session_state.cctv_list)+1
                st.session_state.cctv_list[f"CCTV {n}"] = "rtsp://"
                st.rerun()
            if st.button("Test connections"):
                with st.spinner("Testing..."):
                    available = detect_cctv_streams(st.session_state.cctv_list)
                if available:
                    chosen = st.selectbox("Select stream", [n for n,_ in available])
                    selected_source = dict(available)[chosen]
                else:
                    st.error("No streams reachable.")

        # ── YOUTUBE ───────────────────────────────────────────────────
        elif source_type == "YouTube":
            st.markdown("#### YouTube stream picker")

            # Search bar
            search_query = st.text_input(
                "Search YouTube",
                placeholder="e.g. traffic camera live India",
                help="Type keywords and click Search to open YouTube"
            )

            if search_query:
                encoded = search_query.replace(" ", "+")
                search_url = f"https://www.youtube.com/results?search_query={encoded}&sp=EgJAAQ%253D%253D"
                st.markdown(f"""
                <a href="{search_url}" target="_blank"
                   style="display:block; background:#ff4444; color:white;
                          padding:10px; border-radius:8px; text-align:center;
                          text-decoration:none; font-weight:700; font-size:0.85rem;
                          margin:6px 0;">
                    Open YouTube Search Results
                </a>
                """, unsafe_allow_html=True)
                st.caption("Filter is set to Live only. Copy the URL of the video you want.")

            st.markdown("---")

            # URL paste box
            yt_url = st.text_input(
                "Paste YouTube URL here",
                placeholder="https://www.youtube.com/watch?v=...",
                value=st.session_state.get("yt_url", "")
            )

            if yt_url:
                st.session_state.yt_url = yt_url
                video_id = extract_video_id(yt_url)

                if video_id:
                    # Show embedded preview
                    st.markdown("**Preview:**")
                    st.components.v1.iframe(
                        f"https://www.youtube.com/embed/{video_id}?autoplay=0&mute=1",
                        height=160
                    )

                    if st.button("Use this stream for detection"):
                        with st.spinner("Extracting stream..."):
                            stream_url, title = get_youtube_stream_url(yt_url)
                        if stream_url:
                            st.session_state.yt_stream_url   = stream_url
                            st.session_state.yt_stream_title = title
                            st.success(f"Ready: {title[:40]}")
                        else:
                            st.error(f"Failed: {title}")
                            st.code("pip install yt-dlp")
                else:
                    nst.waring("Invalid YouTube URL. Make sure it contains ?v=...")

            # Show currently selected stream
            if "yt_stream_url" in st.session_state:
                selected_source = st.session_state.yt_stream_url
                st.markdown(f"""
                <div class="yt-selected">
                    <span class="badge badge-yt">LIVE</span>
                    &nbsp; {st.session_state.get('yt_stream_title','YouTube stream')[:45]}
                </div>
                """, unsafe_allow_html=True)
                if st.button("Clear stream"):
                    del st.session_state.yt_stream_url
                    del st.session_state.yt_stream_title
                    st.rerun()

    st.markdown("---")

    # ── Quadrant Settings ─────────────────────────────────────────────
    st.markdown("## Quadrant Settings")
    quad_mode = st.radio("Mode", ["Auto (equal split)", "Manual (custom)"])
    manual    = quad_mode == "Manual (custom)"
    sliders   = None

    if manual:
        st.caption("Values are % of frame (0-100)")
        sliders = {}
        for lane, defaults in [("n",[0,0,50,50]),("s",[0,50,50,100]),
                                ("e",[50,0,100,50]),("w",[50,50,100,100])]:
            lname = {"n":"North","s":"South","e":"East","w":"West"}[lane]
            st.markdown(f"**{lname}**")
            c1, c2 = st.columns(2)
            with c1:
                sliders[f"{lane}_x1"]=st.slider("Left",  0,100,defaults[0],key=f"{lane}x1")
                sliders[f"{lane}_y1"]=st.slider("Top",   0,100,defaults[1],key=f"{lane}y1")
            with c2:
                sliders[f"{lane}_x2"]=st.slider("Right", 0,100,defaults[2],key=f"{lane}x2")
                sliders[f"{lane}_y2"]=st.slider("Bottom",0,100,defaults[3],key=f"{lane}y2")

    st.markdown("---")
    refresh_rate = st.slider("Refresh every (sec)", 2, 30, 5)
    show_feed    = st.toggle("Show live feed", value=True)
    if st.button("Refresh Now"):
        st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# Smart Traffic Control")
st.markdown("Real-time AI-powered signal management")
st.divider()

if use_real:
    net, classes, output_layers = load_yolo()
    if net is None:
        st.error("yolov3.weights not found! Switch to Simulator mode.")
        st.stop()
    if selected_source is None:
        st.warning("Please select a video source from the sidebar.")
        st.stop()

cards_ph  = st.empty()
signal_ph = st.empty()
feed_ph   = st.empty()
time_ph   = st.empty()

while True:
    if use_real:
        traffic_data, full_frame, quad_frames = process_source(
            selected_source, net, classes, output_layers, manual, sliders)
    else:
        traffic_data, full_frame = get_sim_data(manual, sliders)
        quad_frames = {}

    active_lane = select_lane(traffic_data)
    vehicles    = traffic_data[active_lane]
    green_time  = calculate_signal_time(vehicles)

    with cards_ph.container():
        cols = st.columns(4)
        for col, (lane, count) in zip(cols, traffic_data.items()):
            is_active = lane == active_lane
            with col:
                st.markdown(f"""
                <div class="metric-card {'active' if is_active else ''}">
                    <div class="lane-label">{'GREEN ' if is_active else 'RED '}{lane}</div>
                    <div class="lane-count {'active' if is_active else ''}">{count}</div>
                    <div class="lane-label">vehicles</div>
                </div>""", unsafe_allow_html=True)

    with signal_ph.container():
        st.markdown("<br>", unsafe_allow_html=True)
        left, right = st.columns([1,2])
        with left:
            st.markdown(f"""
            <div class="signal-box">
                <div class="lane-label">Active Signal</div>
                <div class="signal-lane">{active_lane}</div>
                <div class="signal-time">{green_time}s</div>
                <div class="lane-label">green time</div>
            </div>""", unsafe_allow_html=True)
        with right:
            st.markdown("#### Vehicle Distribution")
            df = pd.DataFrame(list(traffic_data.items()),
                              columns=["Direction","Vehicles"]).set_index("Direction")
            st.bar_chart(df, color="#00ff88", height=220)

    if show_feed:
        with feed_ph.container():
            st.markdown("<br>", unsafe_allow_html=True)
            mode_label = "Real YOLO" if use_real else "Simulator"
            quad_label = "Manual" if manual else "Auto"
            st.markdown(f"#### Live Feed — {mode_label} · {quad_label} quadrants")
            rgb = cv2.cvtColor(full_frame, cv2.COLOR_BGR2RGB)
            st.image(rgb,
                     caption="Colored borders = lane regions | Highlighted = active lane",
                     use_container_width=True)
            if quad_frames:
                st.markdown("**Individual lanes:**")
                q_cols = st.columns(4)
                for col, (lane, qframe) in zip(q_cols, quad_frames.items()):
                    is_active = lane == active_lane
                    with col:
                        st.markdown(f"""
                        <div class="feed-label {'active' if is_active else ''}">
                            {lane} — {traffic_data[lane]} vehicles
                        </div>""", unsafe_allow_html=True)
                        st.image(cv2.cvtColor(qframe, cv2.COLOR_BGR2RGB),
                                 use_container_width=True)

    time_ph.caption(
        f"Last updated: {time.strftime('%H:%M:%S')} "
        f"· refresh in {refresh_rate}s "
        f"· {mode_label} · {quad_label} quadrants"
    )
    time.sleep(refresh_rate)
    st.rerun()