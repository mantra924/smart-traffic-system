import cv2
import time
from detector import detect_vehicles, capture_lane_counts
from controller import calculate_signal_time, select_lane
from utils import countdown


# ─────────────────────────────────────────────
# CONFIGURATION
# Set each lane's video source:
#   - Integer (e.g. 0, 1) → webcam index
#   - String (e.g. "north.mp4") → video file path
#   - Set USE_SIMULATOR = True to use random fake data instead
# ─────────────────────────────────────────────
USE_SIMULATOR = False  # Set True to use fake data (no camera needed)

LANE_SOURCES = {
    "North": 0,           # webcam 0
    "South": "south.mp4", # video file
    "East":  "east.mp4",
    "West":  "west.mp4",
}

# If you only have ONE camera, use this single-camera mode instead:
SINGLE_CAMERA_MODE = True   # Uses one camera, splits frame into 4 quadrants
SINGLE_CAMERA_SOURCE = "traffic.mp4"   # webcam index or video file


def get_traffic_data_single_camera():
    """Capture one frame, split into 4 quadrants, count vehicles in each."""
    cap = cv2.VideoCapture(SINGLE_CAMERA_SOURCE)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("⚠️  Could not read from camera. Using zeros.")
        return {"North": 0, "South": 0, "East": 0, "West": 0}

    h, w, _ = frame.shape
    mid_h, mid_w = h // 2, w // 2

    quadrants = {
        "North": frame[0:mid_h,    0:mid_w],
        "South": frame[mid_h:h,    0:mid_w],
        "East":  frame[0:mid_h,    mid_w:w],
        "West":  frame[mid_h:h,    mid_w:w],
    }

    counts = {}
    for lane, region in quadrants.items():
        _, count = detect_vehicles(region)
        counts[lane] = count

    return counts


def run_traffic_system():
    print("🚦 Smart Traffic System Started...\n")

    while True:
        # ── Step 1: Get vehicle counts ────────────────────────────────
        if USE_SIMULATOR:
            from simulator import simulate_traffic
            traffic_data = simulate_traffic()
            print("⚠️  Using simulated data (no real camera)")
        elif SINGLE_CAMERA_MODE:
            traffic_data = get_traffic_data_single_camera()
        else:
            traffic_data = capture_lane_counts(LANE_SOURCES)

        print("\n📊 Traffic Data:", traffic_data)

        # ── Step 2: Select busiest lane ───────────────────────────────
        active_lane = select_lane(traffic_data)
        vehicles    = traffic_data[active_lane]

        # ── Step 3: Calculate green signal time ───────────────────────
        green_time = calculate_signal_time(vehicles)

        print(f"🟢 GREEN Signal : {active_lane}")
        print(f"🚗 Vehicles     : {vehicles}")
        print(f"⏱  Green Time   : {green_time} seconds")

        # ── Step 4: Countdown ─────────────────────────────────────────
        countdown(green_time)

        print("\n🔴 Signal switching...\n")
        time.sleep(2)


if __name__ == "__main__":
    run_traffic_system()