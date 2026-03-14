import modal
import json
import numpy as np
import cv2
import os
import traceback
import boto3
import tempfile
from datetime import datetime

# rtmlib imports
from rtmlib import BodyWithFeet, Wholebody, draw_skeleton

# -------------------------
# Timing constants (in frames)
# -------------------------
FRAMES_TD_TO_TOEOFF = 13
FRAMES_TOEOFF_TO_STRIKE = 5  # (No longer used for final detection, but kept for reference)
FRAMES_TOTAL_SEQUENCE = FRAMES_TD_TO_TOEOFF + FRAMES_TOEOFF_TO_STRIKE  # 18 now

# -------------------------
# Constants for RTM BodyWithFeet (HALPE-26)
# -------------------------
HALPE_NOSE = 0
HALPE_LEFT_EYE = 1
HALPE_RIGHT_EYE = 2
HALPE_LEFT_EAR = 3
HALPE_RIGHT_EAR = 4
HALPE_LEFT_SHOULDER = 5
HALPE_RIGHT_SHOULDER = 6
HALPE_LEFT_ELBOW = 7
HALPE_RIGHT_ELBOW = 8
HALPE_LEFT_WRIST = 9
HALPE_RIGHT_WRIST = 10
HALPE_LEFT_HIP = 11
HALPE_RIGHT_HIP = 12
HALPE_LEFT_KNEE = 13
HALPE_RIGHT_KNEE = 14
HALPE_LEFT_ANKLE = 15
HALPE_RIGHT_ANKLE = 16
HALPE_HEAD = 17
HALPE_NECK = 18
HALPE_HIP = 19
HALPE_LEFT_BIGTOE = 20
HALPE_RIGHT_BIGTOE = 21
HALPE_LEFT_SMALLTOE = 22
HALPE_RIGHT_SMALLTOE = 23
HALPE_LEFT_HEEL = 24
HALPE_RIGHT_HEEL = 25

# -------------------------
# Constants for RTM Wholebody (COCO + Extra)
# -------------------------
RTMW_NOSE = 0
RTMW_LEFT_EYE = 1
RTMW_RIGHT_EYE = 2
RTMW_LEFT_EAR = 3
RTMW_RIGHT_EAR = 4
RTMW_LEFT_SHOULDER = 5
RTMW_RIGHT_SHOULDER = 6
RTMW_LEFT_ELBOW = 7
RTMW_RIGHT_ELBOW = 8
RTMW_LEFT_WRIST = 9
RTMW_RIGHT_WRIST = 10
RTMW_LEFT_HIP = 11
RTMW_RIGHT_HIP = 12
RTMW_LEFT_KNEE = 13
RTMW_RIGHT_KNEE = 14
RTMW_LEFT_ANKLE = 15
RTMW_RIGHT_ANKLE = 16

# -------------------------
# Modal Volume & App
# -------------------------
volume = modal.Volume.from_name("model-cache", create_if_missing=True)
app = modal.App("pose-estimation-2000")

def get_image():
    """
    Build the docker image for Modal, with CUDA drivers + dependencies,
    installing rtmlib, onnx, etc.
    """
    cuda_version = "12.2.0"
    flavor = "devel"
    operating_sys = "ubuntu20.04"
    tag = f"{cuda_version}-{flavor}-{operating_sys}"
    return (
        modal.Image.from_registry(f"nvidia/cuda:{tag}", add_python="3.11")
        .env({"DEBIAN_FRONTEND": "noninteractive"})
        .run_commands(
            "apt-get update",
            "apt-get install -y software-properties-common",
            "add-apt-repository -y ppa:ubuntu-toolchain-r/test",
            "apt-get update",
            "apt-get install -y gcc-11 g++-11",
            "update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 60",
            "update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-11 60",
            "apt-get install -y libcudnn9-cuda-12",
            "apt-get install -y libgl1-mesa-dev mesa-utils xvfb libosmesa6-dev libgles2-mesa-dev",
            "apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 clang",
            "apt-get install -y python3-pip python3-dev build-essential cmake wget git curl",
            "apt-get install -y ninja-build"
        )
        .run_commands(
            "python -m pip install --upgrade pip setuptools wheel",
            'python -m pip install "numpy<2.0.0" matplotlib rtmlib tqdm onnxruntime-gpu boto3 opencv-python-headless'
        )
        .run_commands(
            "python -m pip install torch==2.2.1 torchvision --extra-index-url https://download.pytorch.org/whl/cu122"
        )
    )

image = get_image()

# ----------------------------------------------------------------
# Helper: angle calculations
# ----------------------------------------------------------------
def calculate_angle(p1, p2, p3):
    """
    Returns the angle formed at p2 by p1->p2->p3, in degrees.
    """
    import math
    a = np.array(p1[:2])
    b = np.array(p2[:2])
    c = np.array(p3[:2])
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-9:
        return 0.0
    cosine_angle = np.dot(ba, bc) / denom
    cosine_angle = max(min(cosine_angle, 1.0), -1.0)
    angle = np.arccos(cosine_angle)
    return math.degrees(angle)

def angle_with_horizontal(p1, p2):
    """
    Returns angle (in degrees) of the line from p1 to p2,
    relative to the horizontal axis.
    """
    import math
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.degrees(math.atan2(dy, dx))

# ----------------------------------------------------------------
# Improved Verification Functions
# ----------------------------------------------------------------
def flatten_reasons(*args):
    """Flatten a list of reason lists/strings into a single list."""
    reasons = []
    for arg in args:
        if isinstance(arg, list):
            reasons.extend(arg)
        elif arg:
            reasons.append(arg)
    return reasons

def verify_points(frame_idx, wholebody_keypoints, rtm_frames_data, is_right,
                  frame_width, frame_height, event_type="touchdown"):
    """
    Verification using:
      1. Unified keypoint confidence check.
      2. Cross-model consistency with laterality forgiveness.
      3. Spatial safety checks.
    Returns (bool, reasons).
    """
    reasons = []
    try:
        if frame_idx not in wholebody_keypoints or frame_idx not in rtm_frames_data:
            reasons.append(f"Frame {frame_idx} missing in keypoints or frames data")
            return False, reasons

        rtm_keypoints = rtm_frames_data[frame_idx][1]
        rtm_scores = rtm_frames_data[frame_idx][2]
        wb_keypoints = wholebody_keypoints[frame_idx]
        if len(wb_keypoints.shape) == 3:
            wb_keypoints = wb_keypoints[0]

        # 1. Unified confidence check.
        required_keypoints = [
            HALPE_NOSE, RTMW_NOSE,
            HALPE_LEFT_HIP, HALPE_RIGHT_HIP,
            RTMW_LEFT_HIP, RTMW_RIGHT_HIP,
            HALPE_LEFT_ANKLE, HALPE_RIGHT_ANKLE,
            RTMW_LEFT_ANKLE, RTMW_RIGHT_ANKLE,
            HALPE_LEFT_HEEL, HALPE_RIGHT_HEEL,
            HALPE_LEFT_BIGTOE, HALPE_RIGHT_BIGTOE,
            HALPE_LEFT_SMALLTOE, HALPE_RIGHT_SMALLTOE
        ]

        low_confidence_parts = []
        for idx in required_keypoints:
            if idx < len(rtm_scores) and float(rtm_scores[idx]) <= 0.55:
                part_name = next((k for k, v in globals().items() if v == idx and k.startswith('HALPE_')), f"Index {idx}")
                low_confidence_parts.append(part_name)
        if low_confidence_parts:
            reasons.append(f"Low confidence for: {', '.join(low_confidence_parts)}")

        # 2. Cross-model consistency.
        threshold = 0.15  # normalized threshold
        ankle_verified = False
        for rtm_ankle_idx in [HALPE_LEFT_ANKLE, HALPE_RIGHT_ANKLE]:
            if float(rtm_scores[rtm_ankle_idx]) <= 0.55:
                continue
            rtm_ankle = rtm_keypoints[rtm_ankle_idx][:2]
            for wb_ankle_idx in [RTMW_LEFT_ANKLE, RTMW_RIGHT_ANKLE]:
                if wb_keypoints[wb_ankle_idx][0] <= 0:
                    continue
                wb_ankle = wb_keypoints[wb_ankle_idx][:2]
                ankle_x_diff = abs(wb_ankle[0] - rtm_ankle[0]) / frame_width
                ankle_y_diff = abs(wb_ankle[1] - rtm_ankle[1]) / frame_height
                if ankle_x_diff <= threshold and ankle_y_diff <= threshold:
                    ankle_verified = True
                    break
            if ankle_verified:
                break
        if not ankle_verified:
            reasons.append("Ankle positions inconsistent between models.")

        # 3. Spatial safety: upper body (nose & shoulders).
        rtm_upper_points = [
            rtm_keypoints[HALPE_NOSE][0],
            rtm_keypoints[HALPE_LEFT_SHOULDER][0],
            rtm_keypoints[HALPE_RIGHT_SHOULDER][0]
        ]
        wb_upper_points = [
            wb_keypoints[RTMW_NOSE][0],
            wb_keypoints[RTMW_LEFT_SHOULDER][0],
            wb_keypoints[RTMW_RIGHT_SHOULDER][0]
        ]
        rtm_upper_pos = np.mean(rtm_upper_points)
        wb_upper_pos = np.mean(wb_upper_points)
        if rtm_upper_pos < frame_width * 0.1:
            reasons.append(f"RTM upper body too far left (pos={rtm_upper_pos:.1f}, limit={frame_width*0.1:.1f})")
        if rtm_upper_pos > frame_width * 0.9:
            reasons.append(f"RTM upper body too far right (pos={rtm_upper_pos:.1f}, limit={frame_width*0.9:.1f})")
        if wb_upper_pos < frame_width * 0.1:
            reasons.append(f"WB upper body too far left (pos={wb_upper_pos:.1f}, limit={frame_width*0.1:.1f})")
        if wb_upper_pos > frame_width * 0.9:
            reasons.append(f"WB upper body too far right (pos={wb_upper_pos:.1f}, limit={frame_width*0.9:.1f})")

        # 4. Cross-model consistency for key landmarks.
        rtm_nose_point = rtm_keypoints[HALPE_NOSE][:2]
        wb_nose_point = wb_keypoints[RTMW_NOSE][:2]
        nose_x_diff = abs(wb_nose_point[0] - rtm_nose_point[0]) / frame_width
        nose_y_diff = abs(wb_nose_point[1] - rtm_nose_point[1]) / frame_height
        if nose_x_diff > threshold or nose_y_diff > threshold:
            reasons.append(f"NOSE inconsistent (x_diff={nose_x_diff:.2f}, y_diff={nose_y_diff:.2f})")

        shoulder_verified = False
        for rtm_shoulder_idx in [HALPE_LEFT_SHOULDER, HALPE_RIGHT_SHOULDER]:
            rtm_shoulder = rtm_keypoints[rtm_shoulder_idx][:2]
            for wb_shoulder_idx in [RTMW_LEFT_SHOULDER, RTMW_RIGHT_SHOULDER]:
                wb_shoulder = wb_keypoints[wb_shoulder_idx][:2]
                shoulder_x_diff = abs(wb_shoulder[0] - rtm_shoulder[0]) / frame_width
                shoulder_y_diff = abs(wb_shoulder[1] - rtm_shoulder[1]) / frame_height
                if shoulder_x_diff <= threshold and shoulder_y_diff <= threshold:
                    shoulder_verified = True
                    break
            if shoulder_verified:
                break
        if not shoulder_verified:
            reasons.append("Shoulder positions inconsistent between models.")

        hip_verified = False
        for rtm_hip_idx in [HALPE_LEFT_HIP, HALPE_RIGHT_HIP]:
            rtm_hip = rtm_keypoints[rtm_hip_idx][:2]
            for wb_hip_idx in [RTMW_LEFT_HIP, RTMW_RIGHT_HIP]:
                wb_hip = wb_keypoints[wb_hip_idx][:2]
                hip_x_diff = abs(wb_hip[0] - rtm_hip[0]) / frame_width
                hip_y_diff = abs(wb_hip[1] - rtm_hip[1]) / frame_height
                if hip_x_diff <= threshold and hip_y_diff <= threshold:
                    hip_verified = True
                    break
            if hip_verified:
                break
        if not hip_verified:
            reasons.append("Hip positions inconsistent between models.")

        knee_verified = False
        for rtm_knee_idx in [HALPE_LEFT_KNEE, HALPE_RIGHT_KNEE]:
            rtm_knee = rtm_keypoints[rtm_knee_idx][:2]
            for wb_knee_idx in [RTMW_LEFT_KNEE, RTMW_RIGHT_KNEE]:
                wb_knee = wb_keypoints[wb_knee_idx][:2]
                knee_x_diff = abs(wb_knee[0] - rtm_knee[0]) / frame_width
                knee_y_diff = abs(wb_knee[1] - rtm_knee[1]) / frame_height
                if knee_x_diff <= threshold and knee_y_diff <= threshold:
                    knee_verified = True
                    break
            if knee_verified:
                break
        if not knee_verified:
            reasons.append("Knee positions inconsistent between models.")

        if reasons:
            return False, reasons
        return True, reasons
    except Exception as e:
        reasons.append(f"Error verifying points: {str(e)}")
        return False, reasons

def verify_continued_movement(frame_idx, frames_array, all_frames, run_direction, frame_window=15):
    """
    Verifies that over a fixed window of 15 frames the subject shows consistent
    horizontal movement in the expected run direction.
    Returns (bool, reasons).
    """
    reasons = []
    try:
        start_idx = frame_idx
        end_idx = frame_idx + frame_window  # Fixed window of 15 frames
        if end_idx >= len(frames_array):
            reasons.append("Not enough frames for continued movement verification.")
            return False, reasons

        positions = []
        for i in range(start_idx, end_idx):
            frame_data = all_frames.get(frames_array[i])
            if frame_data is None:
                continue
            pos = get_keypoint_position(frame_data[1])
            if pos is not None:
                positions.append(pos)
        if not positions:
            reasons.append("No valid positions found in movement window.")
            return False, reasons

        avg_start = positions[0]
        avg_end = positions[-1]
        if run_direction == "right" and avg_end < avg_start:
            reasons.append("Expected rightward movement but got opposite.")
            return False, reasons
        if run_direction == "left" and avg_end > avg_start:
            reasons.append("Expected leftward movement but got opposite.")
            return False, reasons
        return True, reasons
    except Exception as e:
        reasons.append(f"Error in continued movement verification: {str(e)}")
        return False, reasons

# ----------------------------------------------------------------
# Additional helper: get_keypoint_position
# ----------------------------------------------------------------
def get_keypoint_position(keypoints):
    """
    Returns a rough horizontal x-position computed as the average of selected
    upper-body keypoints (indices 0 through 16, plus indices 9 and 10).
    """
    try:
        if len(keypoints.shape) == 3:
            keypoints = keypoints[0]
        indices = list(range(17)) + [9, 10]
        xs = [keypoints[i][0] for i in indices if i < keypoints.shape[0]]
        if xs:
            return float(np.mean(xs))
    except Exception:
        pass
    return None

# ----------------------------------------------------------------
# Utility: gather all verified frames from both sides
# ----------------------------------------------------------------
def gather_all_verified_frames(left_events, right_events):
    """
    Collects every frame that appears in any of the verified_*_frames 
    (touchdown, toeoff, strike) across both left and right.
    Returns a sorted, unique list of frame indices.
    """
    def extract_frames(events_dict):
        # events_dict['verified_touchdown_frames'] might be list of tuples now
        frames_extracted = []
        for tup in events_dict['verified_touchdown_frames']:
            frames_extracted.append(tup[0])  # (frame, side)
        for tup in events_dict['verified_toeoff_frames']:
            frames_extracted.append(tup[0])
        for tup in events_dict['verified_strike_frames']:
            frames_extracted.append(tup[0])
        return frames_extracted

    all_frames_left = extract_frames(left_events)
    all_frames_right = extract_frames(right_events)
    combined = list(set(all_frames_left + all_frames_right))
    return sorted(combined)

# ----------------------------------------------------------------
# compute_run_direction: using the earliest & latest verified frames
# ----------------------------------------------------------------
def compute_run_direction_universal(left_events, right_events, wholebody_keypoints):
    """
    Gathers *all* verified frames from both sides 
    and compares the earliest vs. latest frame's x-position
    to decide if the person is running 'left' or 'right'.
    If there's not enough frames or x-positions can't be read, returns 'unknown'.
    """
    all_verified = gather_all_verified_frames(left_events, right_events)
    if len(all_verified) < 2:
        return "unknown"

    first_frame = all_verified[0]
    last_frame = all_verified[-1]

    x1 = get_keypoint_position(wholebody_keypoints[first_frame])
    x2 = get_keypoint_position(wholebody_keypoints[last_frame])
    if x1 is None or x2 is None:
        return "unknown"

    return "right" if x2 > x1 else "left"

# ----------------------------------------------------------------
# Refined Touchdown Detection (Using Frame 1 Before Greatest Foot Y)
# ----------------------------------------------------------------
def find_exact_touchdown_frame(velocity_touchdown_frame, all_frames, wholebody_keypoints, is_right=True):
    """
    Refines touchdown detection by examining frames within a window around 
    the velocity-based detection to find the frame with the highest average 
    foot position in Y (lowest foot in the image).
    Then we return (candidate - 1) if it exists.
    """
    window_before = 5
    window_after = 5
    
    ankle_idx = HALPE_RIGHT_ANKLE if is_right else HALPE_LEFT_ANKLE
    heel_idx = HALPE_RIGHT_HEEL if is_right else HALPE_LEFT_HEEL
    bigtoe_idx = HALPE_RIGHT_BIGTOE if is_right else HALPE_LEFT_BIGTOE
    
    best_candidate = velocity_touchdown_frame
    highest_y_avg = -float('inf')
    
    for frame_offset in range(-window_before, window_after + 1):
        candidate_frame = velocity_touchdown_frame + frame_offset
        if candidate_frame not in all_frames:
            continue
        keypoints = all_frames[candidate_frame][1]
        ankle_y = keypoints[ankle_idx][1]
        heel_y = keypoints[heel_idx][1]
        toe_y = keypoints[bigtoe_idx][1]
        
        y_avg = (ankle_y + heel_y + toe_y) / 3
        
        if y_avg > highest_y_avg:
            highest_y_avg = y_avg
            best_candidate = candidate_frame
            
    refined_td_frame = best_candidate - 1 if (best_candidate - 1 in all_frames) else best_candidate
    return refined_td_frame

# ----------------------------------------------------------------
# Verified Sequence Selection (Original method)
# ----------------------------------------------------------------
def find_verified_sequence(left_events, right_events, wholebody_keypoints, frame_width):
    """
    Selects the best verified sequence using only the fully verified events
    from a single side. Returns a dictionary with the sequence if found, 
    otherwise None.

    (We also store 'td_side', 'to_side', 'st_side' all as the same side.)
    """
    MIN_TD_TO_TOEOFF = FRAMES_TD_TO_TOEOFF
    MIN_TOEOFF_TO_STRIKE = FRAMES_TOEOFF_TO_STRIKE

    # Gather all verified TD frames from left + right
    left_td_frames  = [x[0] for x in left_events['verified_touchdown_frames']]
    right_td_frames = [x[0] for x in right_events['verified_touchdown_frames']]
    all_verified = sorted(left_td_frames + right_td_frames)

    if len(all_verified) < 2:
        return None

    first_x = get_keypoint_position(wholebody_keypoints[all_verified[0]])
    last_x = get_keypoint_position(wholebody_keypoints[all_verified[-1]])
    if first_x is None or last_x is None:
        return None

    direction = 'right' if last_x > first_x else 'left'
    target_x = frame_width * 0.4 if direction == 'right' else frame_width * 0.6

    # We'll pick from left_events or right_events whichever is closest to the target_x
    def pick_td(ev):
        best_fr = None
        best_dist = float('inf')
        for (fr) in ev['verified_touchdown_frames']:
            # fr is a tuple (frame_idx, side_str) or a single int if not yet changed
            # We'll unify it below:
            frame_idx, side_str = fr if isinstance(fr, tuple) else (fr, "unknown")
            pos = get_keypoint_position(wholebody_keypoints[frame_idx])
            if pos is not None:
                dist = abs(pos - target_x)
                if dist < best_dist:
                    best_dist = dist
                    best_fr = frame_idx
        return best_fr, best_dist

    best_td = None
    best_side = None
    best_dist = float('inf')

    # We'll pick from left side
    left_td, ld_dist = pick_td(left_events)
    if left_td is not None and ld_dist < best_dist:
        best_td = left_td
        best_dist = ld_dist
        best_side = 'left'

    # We'll pick from right side
    right_td, rd_dist = pick_td(right_events)
    if right_td is not None and rd_dist < best_dist:
        best_td = right_td
        best_dist = rd_dist
        best_side = 'right'

    if not best_td or not best_side:
        return None

    def pick_best(frames_list, min_frame):
        best_f = None
        best_fdist = float('inf')
        for val in frames_list:
            frame_idx, side_str = val if isinstance(val, tuple) else (val, "unknown")
            if frame_idx <= min_frame:
                continue
            pos = get_keypoint_position(wholebody_keypoints[frame_idx])
            if pos is not None:
                dist = abs(pos - target_x)
                if dist < best_fdist:
                    best_fdist = dist
                    best_f = frame_idx
        return best_f

    # If best_side == 'left', we pick from left_events. If 'right', from right_events.
    events = left_events if best_side == 'left' else right_events
    best_to = pick_best(events['verified_toeoff_frames'], best_td + MIN_TD_TO_TOEOFF)
    if not best_to:
        return None

    best_st = pick_best(events['verified_strike_frames'], best_to + MIN_TOEOFF_TO_STRIKE)
    if not best_st:
        return None

    if not (best_to > best_td and best_st > best_to):
        return None

    # Return single side approach
    return {
        'side': best_side,
        'touchdown': best_td,
        'toeoff': best_to,
        'strike': best_st,
        'td_side': best_side,  # <--- MODIFIED
        'to_side': best_side,  # <--- MODIFIED
        'st_side': best_side   # <--- MODIFIED
    }

# ----------------------------------------------------------------
# Fallback Approach (Multi-Cycle, Cross-Side Verified)
# ----------------------------------------------------------------
def find_multi_cycle_fallback(left_events, right_events):
    """
    Fallback if find_verified_sequence() fails.

    We gather verified touchdown, toeoff, strike from both sides,
    then pick the first triple that has td < to < st in ascending order,
    storing 'td_side', 'to_side', 'st_side'.
    """
    # Each event list is now storing tuples (frame_idx, side_str).

    verified_td = left_events['verified_touchdown_frames'] + right_events['verified_touchdown_frames']
    verified_to = left_events['verified_toeoff_frames'] + right_events['verified_toeoff_frames']
    verified_st = left_events['verified_strike_frames'] + right_events['verified_strike_frames']

    # Sort by frame index (the 0th element in each tuple)
    verified_td.sort(key=lambda x: x[0])
    verified_to.sort(key=lambda x: x[0])
    verified_st.sort(key=lambda x: x[0])

    for (td_frame, td_side) in verified_td:
        for (to_frame, to_side) in verified_to:
            if to_frame <= td_frame:
                continue
            for (st_frame, st_side) in verified_st:
                if st_frame <= to_frame:
                    continue
                # We found the first triple that satisfies td < to < st
                return {
                    'touchdown': td_frame,
                    'toeoff': to_frame,
                    'strike': st_frame,
                    'td_side': td_side,
                    'to_side': to_side,
                    'st_side': st_side
                }

    return None

# ----------------------------------------------------------------
# Frame sequence selection with updated fallback
# ----------------------------------------------------------------
def find_best_sequence(left_events, right_events, wholebody_keypoints, frame_width):
    best_sequence = find_verified_sequence(left_events, right_events, wholebody_keypoints, frame_width)
    if best_sequence:
        return best_sequence
    
    print("No complete verified sequence found. Attempting multi-cycle fallback with advanced checks.")
    fallback_sequence = find_multi_cycle_fallback(left_events, right_events)
    return fallback_sequence

# ----------------------------------------------------------------
# >>>>  NEW calculate_kinematic_data  <<<<
# ----------------------------------------------------------------
def calculate_kinematic_data(
    frame_idx,
    all_frames,
    wholebody_keypoints,
    event_side='right',   # 'left' or 'right' foot for this event
    event_type='touchdown',
    best_seq=None  # Pass the best_seq dictionary instead of prev_event_side
):
    """
    Computes angles side-specifically but outputs the SAME final dictionary keys
    that your downstream parser expects.
    """
    rtm_keypoints = all_frames[frame_idx][1]
    wb_keypoints = wholebody_keypoints[frame_idx]
    if len(wb_keypoints.shape) == 3:
        wb_keypoints = wb_keypoints[0]

    def merge_point(r_idx, w_idx):
        return (rtm_keypoints[r_idx][:2] + wb_keypoints[w_idx][:2]) / 2

    # Build merges for LEFT side
    left_leg = {
        'hip':   merge_point(HALPE_LEFT_HIP,   RTMW_LEFT_HIP),
        'knee':  merge_point(HALPE_LEFT_KNEE,  RTMW_LEFT_KNEE),
        'ankle': merge_point(HALPE_LEFT_ANKLE, RTMW_LEFT_ANKLE),
        'toe':   merge_point(HALPE_LEFT_BIGTOE, RTMW_LEFT_ANKLE)
    }
    left_arm = {
        'shoulder': merge_point(HALPE_LEFT_SHOULDER, RTMW_LEFT_SHOULDER),
        'elbow':    merge_point(HALPE_LEFT_ELBOW,    RTMW_LEFT_ELBOW),
        'wrist':    merge_point(HALPE_LEFT_WRIST,    RTMW_LEFT_WRIST)
    }

    # Build merges for RIGHT side
    right_leg = {
        'hip':   merge_point(HALPE_RIGHT_HIP,   RTMW_RIGHT_HIP),
        'knee':  merge_point(HALPE_RIGHT_KNEE,  RTMW_RIGHT_KNEE),
        'ankle': merge_point(HALPE_RIGHT_ANKLE, RTMW_RIGHT_ANKLE),
        'toe':   merge_point(HALPE_RIGHT_BIGTOE, RTMW_RIGHT_ANKLE)
    }
    right_arm = {
        'shoulder': merge_point(HALPE_RIGHT_SHOULDER, RTMW_RIGHT_SHOULDER),
        'elbow':    merge_point(HALPE_RIGHT_ELBOW,    RTMW_RIGHT_ELBOW),
        'wrist':    merge_point(HALPE_RIGHT_WRIST,    RTMW_RIGHT_WRIST)
    }

    # Decide which side is "event_leg" vs "opp_leg"
    if event_side == 'left':
        event_leg = left_leg
        event_arm = left_arm
        opp_leg = right_leg
        opp_arm = right_arm
    else:
        event_leg = right_leg
        event_arm = right_arm
        opp_leg = left_leg
        opp_arm = left_arm

    angles = {}
    nose_pt = merge_point(HALPE_NOSE, RTMW_NOSE)

    if event_type == 'touchdown':
        # Touchdown measurements are always from the touchdown leg
        angles['knee_angle'] = calculate_angle(
            event_leg['ankle'], event_leg['knee'], event_leg['hip']
        )
        angles['nose_hip_knee'] = calculate_angle(
            nose_pt, event_leg['hip'], event_leg['knee']
        )
        angles['ankle_to_hip'] = event_leg['ankle'][0] - event_leg['hip'][0]

    elif event_type == 'toeoff':
        # Check if toeoff side matches touchdown side
        td_side = best_seq.get('td_side', event_side)
        is_mixed_sequence = (event_side != td_side)
        
        # Decide which leg to use based on sequence type
        measure_leg = event_leg if is_mixed_sequence else opp_leg
        measure_arm = event_arm if is_mixed_sequence else opp_arm
        
        # Now use the selected leg for measurements
        angles['knee_angle'] = calculate_angle(
            measure_leg['ankle'], measure_leg['knee'], measure_leg['hip']
        )
        angles['ankle_hip_nose'] = calculate_angle(
            measure_leg['ankle'], measure_leg['hip'], nose_pt
        )
        angles['torso_angle'] = angle_with_horizontal(
            measure_leg['hip'], measure_arm['shoulder']
        )
        
        # knee_hip_vertical (existing - using measure_leg)
        hip_pt = measure_leg['hip']
        knee_pt = measure_leg['knee']
        vertical_ref = [hip_pt[0], hip_pt[1] - 100]
        angles['knee_hip_vertical'] = calculate_angle(knee_pt, hip_pt, vertical_ref)
        
        # NEW: toeoff side knee-hip-vertical angle
        toeoff_hip_pt = event_leg['hip']
        toeoff_knee_pt = event_leg['knee'] 
        toeoff_vertical_ref = [toeoff_hip_pt[0], toeoff_hip_pt[1] - 100]
        angles['toeoff_side_knee_hip_vertical'] = calculate_angle(toeoff_knee_pt, toeoff_hip_pt, toeoff_vertical_ref)
        print(f"DEBUG: toeoff_side_knee_hip_vertical = {angles['toeoff_side_knee_hip_vertical']}")
        print(f"DEBUG: event_side = {event_side}, toeoff_hip_pt = {toeoff_hip_pt}, toeoff_knee_pt = {toeoff_knee_pt}")
        
        # For elbow angles, flip which side is the "toeoff side" vs "opposite side"
        if is_mixed_sequence:
            toeoff_arm = opp_arm
            opposite_arm = event_arm
        else:
            toeoff_arm = event_arm
            opposite_arm = opp_arm
            
        angles['toeoff_side_elbow_angle'] = calculate_angle(
            toeoff_arm['shoulder'], toeoff_arm['elbow'], toeoff_arm['wrist']
        )
        angles['opposite_side_elbow_angle'] = calculate_angle(
            opposite_arm['shoulder'], opposite_arm['elbow'], opposite_arm['wrist']
        )

    elif event_type == 'strike':
        # Check if strike side matches toeoff side
        to_side = best_seq.get('to_side', event_side)
        is_mixed_sequence = (event_side != to_side)
        
        # Decide which leg is "front" vs "back" based on sequence type
        if is_mixed_sequence:
            front_leg = event_leg
            back_leg = opp_leg
        else:
            front_leg = opp_leg
            back_leg = event_leg
            
        # Now use the selected legs for measurements
        angles['front_leg_knee_angle'] = calculate_angle(
            front_leg['ankle'], front_leg['knee'], front_leg['hip']
        )
        angles['front_leg_dorsiflexion_angle'] = calculate_angle(
            front_leg['toe'], front_leg['ankle'], front_leg['knee']
        )
        angles['back_leg_knee_angle'] = calculate_angle(
            back_leg['ankle'], back_leg['knee'], back_leg['hip']
        )
        angles['back_ankle_elevation'] = (
            back_leg['ankle'][1] - front_leg['ankle'][1]
        )

    return angles


# ----------------------------------------------------------------
# write_kinematic_data
# ----------------------------------------------------------------
def write_kinematic_data(best_seq, all_frames, wholebody_keypoints, left_events, right_events):
    """
    Outputs kinematic measurements, detecting if single-side or backup sequence.
    """
    if not best_seq:
        return None

    run_dir = compute_run_direction_universal(left_events, right_events, wholebody_keypoints)
    out = []

    # Detect sequence type
    is_backup_sequence = best_seq.get('side') is None  # No 'side' key means backup sequence
    
    if is_backup_sequence:
        out.append("Selected side: MIXED (fallback multi-cycle)")
    else:
        out.append(f"Selected side: {best_seq.get('side')}")

    out.append(f"Running direction guess: {run_dir}\n")

    # Helper to check if frame is verified
    def event_verified(e_frame, e_type, e_side):
        if e_side == 'left':
            events = left_events
        else:
            events = right_events

        if e_type == "touchdown":
            return (e_frame, e_side) in events['verified_touchdown_frames']
        elif e_type == "toeoff":
            return (e_frame, e_side) in events['verified_toeoff_frames']
        elif e_type == "strike":
            return (e_frame, e_side) in events['verified_strike_frames']
        return False

    # --- Touchdown
    td = best_seq.get('touchdown', None)
    td_side = best_seq.get('td_side', 'right')
    if td is not None:
        verified_str = "VERIFIED" if event_verified(td, "touchdown", td_side) else "NOT VERIFIED"
        
        if is_backup_sequence:
            angles = calculate_touchdown_kinematic_data(td, all_frames, wholebody_keypoints, td_side)
        else:
            angles = calculate_kinematic_data(td, all_frames, wholebody_keypoints, td_side, 'touchdown', best_seq)
            
        out.append(f"TOUCHDOWN FRAME {td} (side={td_side}):")
        out.append(f"Keypoints {verified_str}")
        out.append(f"- Knee angle (deg): {angles.get('knee_angle', -1):.1f}")
        out.append(f"- Nose-Hip-Knee angle (deg): {angles.get('nose_hip_knee', -1):.1f}")
        out.append(f"- Ankle-to-Hip distance (px): {angles.get('ankle_to_hip', -1):.1f}\n")

    # --- Toeoff
    to = best_seq.get('toeoff', None)
    to_side = best_seq.get('to_side', 'right')
    if to is not None:
        verified_str = "VERIFIED" if event_verified(to, "toeoff", to_side) else "NOT VERIFIED"
        
        if is_backup_sequence:
            angles = calculate_toeoff_kinematic_data(to, all_frames, wholebody_keypoints, to_side)
        else:
            angles = calculate_kinematic_data(to, all_frames, wholebody_keypoints, to_side, 'toeoff', best_seq)
            
        out.append(f"TOEOFF FRAME {to} (side={to_side}):")
        out.append(f"Keypoints {verified_str}")
        out.append(f"- Knee angle (deg): {angles.get('knee_angle', -1):.1f}")
        out.append(f"- Ankle-Hip-Nose angle (deg): {angles.get('ankle_hip_nose', -1):.1f}")
        out.append(f"- Torso angle (deg): {angles.get('torso_angle', -1):.1f}")
        out.append(f"- Knee-Hip-Vertical angle (deg): {angles.get('knee_hip_vertical', -1):.1f}")
        out.append(f"- Toeoff side knee-hip-vertical angle (deg): {angles.get('toeoff_side_knee_hip_vertical', -1):.1f}")
        out.append(f"- Toeoff side elbow angle (deg): {angles.get('toeoff_side_elbow_angle', -1):.1f}")
        out.append(f"- Opposite side elbow angle (deg): {angles.get('opposite_side_elbow_angle', -1):.1f}\n")

    # --- Strike
    st = best_seq.get('strike', None)
    st_side = best_seq.get('st_side', 'right')
    if st is not None:
        verified_str = "VERIFIED" if event_verified(st, "strike", st_side) else "NOT VERIFIED"
        
        if is_backup_sequence:
            angles = calculate_strike_kinematic_data(st, all_frames, wholebody_keypoints, st_side)
        else:
            angles = calculate_kinematic_data(st, all_frames, wholebody_keypoints, st_side, 'strike', best_seq)
            
        out.append(f"STRIKE FRAME {st} (side={st_side}):")
        out.append(f"Keypoints {verified_str}")
        out.append(f"- Back leg knee angle (deg): {angles.get('back_leg_knee_angle', -1):.1f}")
        out.append(f"- Front leg knee angle (deg): {angles.get('front_leg_knee_angle', -1):.1f}")
        out.append(f"- Front leg dorsiflexion angle (deg): {angles.get('front_leg_dorsiflexion_angle', -1):.1f}")
        out.append(f"- Back ankle elevation (px): {angles.get('back_ankle_elevation', -1):.1f}\n")

    out.append("Note on measurements:")
    out.append("- All angles are computed from merged RTM+Wholebody keypoints.")
    out.append("- Side-specific measurements based on event type and sequence.")
    return "\n".join(out)


def convert_np_to_py(obj):
    """
    Recursively convert NumPy data types to native Python types.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_np_to_py(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_np_to_py(i) for i in obj]
    return obj

# ----------------------------------------------------------------
# Angle-based Toe-off detection
# ----------------------------------------------------------------
def find_toeoff_after_touchdown(td_frame, all_frames, wholebody_keypoints, is_right=True):
    """
    Identifies toeoff by finding the frame where the distance between big toe and neck
    is at maximum.
    
    Search window: [td_frame+7 .. td_frame+18]
    Fallback: midpoint of search window if criteria not met
    """
    min_offset = 3
    max_offset = 18
    
    # Select the appropriate big toe keypoint index based on side
    if is_right:
        bigtoe_idx = HALPE_RIGHT_BIGTOE
    else:
        bigtoe_idx = HALPE_LEFT_BIGTOE
    
    # Neck keypoint is the same regardless of side
    neck_idx = HALPE_NECK
    
    max_distance = -1
    max_distance_frame = None
    
    # Search for frame with maximum toe-to-neck distance
    for frame_offset in range(min_offset, max_offset + 1):
        candidate_frame = td_frame + frame_offset
        if candidate_frame not in all_frames:
            continue
            
        rtm_keypoints = all_frames[candidate_frame][1]
        
        # Make sure both keypoints are available
        if neck_idx >= len(rtm_keypoints) or bigtoe_idx >= len(rtm_keypoints):
            continue
            
        toe_x, toe_y = rtm_keypoints[bigtoe_idx][:2]
        neck_x, neck_y = rtm_keypoints[neck_idx][:2]
        
        # Calculate the Euclidean distance between toe and neck
        dx = toe_x - neck_x
        dy = toe_y - neck_y
        distance = (dx**2 + dy**2)**0.5
        
        # Track frame with maximum distance
        if distance > max_distance:
            max_distance = distance
            max_distance_frame = candidate_frame
    
    # Return the frame with maximum distance
    if max_distance_frame is not None:
        return max_distance_frame
    
    # Fallback to midpoint if no valid frames found
    fallback_frame = td_frame + (min_offset + max_offset) // 2
    return fallback_frame


# ----------------------------------------------------------------
# NEW STRIKE DETECTION (vertical line at "TD side hip" x-position)
# ----------------------------------------------------------------
def find_strike_after_toeoff(toeoff_frame, all_frames, wholebody_keypoints, is_right=True):
    """
    MODIFIED: Identifies the strike frame as the frame where the horizontal distance between 
    the knee and neck is minimized.
    
    For each candidate frame in [toeoff+4 .. toeoff+12], calculates the absolute 
    x-position difference between the knee and neck. The frame with the smallest 
    horizontal difference is selected as the strike frame.
    
    If none is found, fallback to toeoff+8.
    """
    min_offset = 4
    max_offset = 14

    # Select the appropriate knee keypoint based on side
    knee_idx = HALPE_RIGHT_KNEE if is_right else HALPE_LEFT_KNEE
    
    # Neck keypoint is consistent regardless of side
    neck_idx = HALPE_NECK

    best_frame = None
    smallest_x_diff = float('inf')

    for frame_offset in range(min_offset, max_offset + 1):
        candidate_frame = toeoff_frame + frame_offset
        if candidate_frame not in all_frames:
            continue

        # Get keypoints
        rtm_keypoints = all_frames[candidate_frame][1]
        
        # Make sure both keypoints are available
        if knee_idx >= len(rtm_keypoints) or neck_idx >= len(rtm_keypoints):
            continue
            
        neck_x = rtm_keypoints[neck_idx][0]
        knee_x = rtm_keypoints[knee_idx][0]

        # Calculate absolute horizontal difference between knee and neck
        x_diff = abs(knee_x - neck_x)
        
        # Track the frame with smallest horizontal difference
        if x_diff < smallest_x_diff:
            smallest_x_diff = x_diff
            best_frame = candidate_frame

    # Fallback if no frame satisfies our criteria
    if best_frame is None:
        fallback_frame = toeoff_frame + 8
        print(f"⚠️ STRIKE DETECTION FALLBACK: No valid frames found in window. Defaulting to middle frame {fallback_frame} (toeoff+8)")
        best_frame = fallback_frame
        
    return best_frame

# ----------------------------------------------------------------
# Event detection
# ----------------------------------------------------------------
def find_sprint_events(frames, ankle_velocity, all_frames, wholebody_keypoints, wholebody_scores,
                       frame_width, frame_height, is_right=True, velocity_threshold=0):
    """
    For each velocity-based TD candidate:
      1) refine TD
      2) find toeoff by angle-based check 
      3) find strike using "TD side hip" vertical line logic
      4) advanced verification
    """
    side_str = "right" if is_right else "left"  # <--- MODIFIED

    events = {
        'touchdown_frames': [],
        'verified_touchdown_frames': [],
        'toeoff_frames': [],
        'verified_toeoff_frames': [],
        'strike_frames': [],
        'verified_strike_frames': [],
        'touchdown_toe_y_positions': []  # New field to store toe y positions
    }
    td_count = 0
    to_count = 0
    strike_count = 0

    all_indices = sorted(all_frames.keys())

    first_pos = get_keypoint_position(wholebody_keypoints[frames[0]])
    last_pos = get_keypoint_position(wholebody_keypoints[frames[-1]])
    run_direction = "right" if (first_pos is not None and last_pos is not None and last_pos > first_pos) else "left"

    # Select the appropriate bigtoe keypoint index based on side
    bigtoe_idx = HALPE_RIGHT_BIGTOE if is_right else HALPE_LEFT_BIGTOE

    for i in range(2, len(frames)):
        prev_val = ankle_velocity[i-1]
        curr_val = ankle_velocity[i]
        # "zero crossing" from <0 to >=0 => potential touchdown
        if prev_val < velocity_threshold and curr_val >= velocity_threshold:
            velocity_td_frame = frames[i-1]
            td_frame = find_exact_touchdown_frame(velocity_td_frame, all_frames, wholebody_keypoints, is_right)
            
            # Record the big toe y position at touchdown
            if td_frame in all_frames:
                rtm_keypoints = all_frames[td_frame][1]
                toe_y_position = rtm_keypoints[bigtoe_idx][1]  # Y-coordinate of the big toe
                events['touchdown_toe_y_positions'].append((td_frame, toe_y_position, side_str))
            
            td_count += 1
            # Store as (frame, side) tuples  <--- MODIFIED
            events['touchdown_frames'].append((td_frame, side_str))
            print(f"\n▶ TOUCHDOWN {td_count} CANDIDATE ({side_str.upper()}) - FRAME {td_frame}")
            print("  RTM confidences:", all_frames[td_frame][2])
            if td_frame in wholebody_scores:
                print("  WB confidences:", wholebody_scores[td_frame])
            else:
                print("  WB confidences: Not available")
                
            # Print the toe y position for debugging
            if td_frame in all_frames:
                print(f"  Big toe Y position: {toe_y_position}")

            td_pass, td_reasons = verify_points(td_frame, wholebody_keypoints, all_frames,
                                                is_right, frame_width, frame_height, "touchdown")
            td_cont_pass, td_cont_reasons = verify_continued_movement(td_frame, all_indices, all_frames, run_direction)
            if td_pass and td_cont_pass:
                events['verified_touchdown_frames'].append((td_frame, side_str))
                print(f"  ✅ TOUCHDOWN {td_count} VERIFIED")
            else:
                print("  ❌ TOUCHDOWN verification failed:", flatten_reasons(td_reasons, td_cont_reasons))
                continue

            # 2) Toeoff
            candidate_toeoff = find_toeoff_after_touchdown(
                td_frame,
                all_frames,
                wholebody_keypoints,
                is_right
            )
            to_count += 1
            events['toeoff_frames'].append((candidate_toeoff, side_str))  # <--- MODIFIED
            print(f"\n▶ TOEOFF {to_count} CANDIDATE ({side_str.upper()}) - FRAME {candidate_toeoff}")
            print("  RTM confidences:", all_frames[candidate_toeoff][2])
            if candidate_toeoff in wholebody_scores:
                print("  WB confidences:", wholebody_scores[candidate_toeoff])
            else:
                print("  WB confidences: Not available")

            to_pass, to_reasons = verify_points(candidate_toeoff, wholebody_keypoints, all_frames,
                                                is_right, frame_width, frame_height, "toeoff")
            if to_pass:
                events['verified_toeoff_frames'].append((candidate_toeoff, side_str))
                print(f"  ✅ TOEOFF {to_count} VERIFIED")
            else:
                print("  ❌ TOEOFF verification failed:", to_reasons)
                continue

            # 3) Strike 
	    # 3) Strike 
            candidate_strike = find_strike_after_toeoff(
                candidate_toeoff,
                all_frames,
                wholebody_keypoints,
                is_right
            )
            strike_count += 1
            events['strike_frames'].append((candidate_strike, side_str))

            print(f"\n▶ STRIKE {strike_count} CANDIDATE ({side_str.upper()}) - FRAME {candidate_strike}")
            if candidate_strike in all_frames:
                print("  RTM confidences:", all_frames[candidate_strike][2])
                if candidate_strike in wholebody_scores:
                    print("  WB confidences:", wholebody_scores[candidate_strike])
                else:
                    print("  WB confidences: Not available")

                st_pass, st_reasons = verify_points(candidate_strike, wholebody_keypoints, all_frames,
                                        is_right, frame_width, frame_height, "strike")
                if st_pass:
                    events['verified_strike_frames'].append((candidate_strike, side_str))
                    print(f"  ✅ STRIKE {strike_count} VERIFIED")
                else:
                    print("  ❌ STRIKE verification failed:", st_reasons)
            else:
                print(f"  ⚠️ Frame {candidate_strike} not found, skipping")

    return events


def calculate_touchdown_kinematic_data(frame_idx, all_frames, wholebody_keypoints, side):
    """
    Calculate touchdown kinematics based on the touchdown side.
    If side='right': use RIGHT knee for front knee angle, RIGHT foot for foot distance
    If side='left': use LEFT knee for front knee angle, LEFT foot for foot distance
    """
    rtm_keypoints = all_frames[frame_idx][1]
    wb_keypoints = wholebody_keypoints[frame_idx]
    if len(wb_keypoints.shape) == 3:
        wb_keypoints = wb_keypoints[0]

    def merge_point(r_idx, w_idx):
        return (rtm_keypoints[r_idx][:2] + wb_keypoints[w_idx][:2]) / 2

    nose_pt = merge_point(HALPE_NOSE, RTMW_NOSE)
    
    # Use the touchdown side keypoints
    if side == 'right':
        hip_pt = merge_point(HALPE_RIGHT_HIP, RTMW_RIGHT_HIP)
        knee_pt = merge_point(HALPE_RIGHT_KNEE, RTMW_RIGHT_KNEE)
        ankle_pt = merge_point(HALPE_RIGHT_ANKLE, RTMW_RIGHT_ANKLE)
    else:  # side == 'left'
        hip_pt = merge_point(HALPE_LEFT_HIP, RTMW_LEFT_HIP)
        knee_pt = merge_point(HALPE_LEFT_KNEE, RTMW_LEFT_KNEE)
        ankle_pt = merge_point(HALPE_LEFT_ANKLE, RTMW_LEFT_ANKLE)

    angles = {}
    angles['knee_angle'] = calculate_angle(ankle_pt, knee_pt, hip_pt)
    angles['nose_hip_knee'] = calculate_angle(nose_pt, hip_pt, knee_pt)
    angles['ankle_to_hip'] = ankle_pt[0] - hip_pt[0]
    
    return angles

def calculate_toeoff_kinematic_data(frame_idx, all_frames, wholebody_keypoints, side):
    """
    Calculate toeoff kinematics based on the toeoff side.
    If side='right': use LEFT knee/hip for front knee lift, RIGHT arm for front arm, LEFT arm for back arm
    If side='left': use RIGHT knee/hip for front knee lift, LEFT arm for front arm, RIGHT arm for back arm
    """
    rtm_keypoints = all_frames[frame_idx][1]
    wb_keypoints = wholebody_keypoints[frame_idx]
    if len(wb_keypoints.shape) == 3:
        wb_keypoints = wb_keypoints[0]

    def merge_point(r_idx, w_idx):
        return (rtm_keypoints[r_idx][:2] + wb_keypoints[w_idx][:2]) / 2

    nose_pt = merge_point(HALPE_NOSE, RTMW_NOSE)
    
    # For toeoff, use OPPOSITE leg for knee measurements (the leg that lifts)
    if side == 'right':
        # Toeoff is right, so measure LEFT leg (the one that lifts)
        hip_pt = merge_point(HALPE_LEFT_HIP, RTMW_LEFT_HIP)
        knee_pt = merge_point(HALPE_LEFT_KNEE, RTMW_LEFT_KNEE)
        ankle_pt = merge_point(HALPE_LEFT_ANKLE, RTMW_LEFT_ANKLE)
        # Arms: RIGHT is front arm, LEFT is back arm
        front_shoulder = merge_point(HALPE_RIGHT_SHOULDER, RTMW_RIGHT_SHOULDER)
        front_elbow = merge_point(HALPE_RIGHT_ELBOW, RTMW_RIGHT_ELBOW)
        front_wrist = merge_point(HALPE_RIGHT_WRIST, RTMW_RIGHT_WRIST)
        back_shoulder = merge_point(HALPE_LEFT_SHOULDER, RTMW_LEFT_SHOULDER)
        back_elbow = merge_point(HALPE_LEFT_ELBOW, RTMW_LEFT_ELBOW)
        back_wrist = merge_point(HALPE_LEFT_WRIST, RTMW_LEFT_WRIST)
        # NEW: toeoff side points (the actual toeoff side, not the lifting leg)
        toeoff_hip_pt = merge_point(HALPE_RIGHT_HIP, RTMW_RIGHT_HIP)
        toeoff_knee_pt = merge_point(HALPE_RIGHT_KNEE, RTMW_RIGHT_KNEE)
    else:  # side == 'left'
        # Toeoff is left, so measure RIGHT leg (the one that lifts)
        hip_pt = merge_point(HALPE_RIGHT_HIP, RTMW_RIGHT_HIP)
        knee_pt = merge_point(HALPE_RIGHT_KNEE, RTMW_RIGHT_KNEE)
        ankle_pt = merge_point(HALPE_RIGHT_ANKLE, RTMW_RIGHT_ANKLE)
        # Arms: LEFT is front arm, RIGHT is back arm
        front_shoulder = merge_point(HALPE_LEFT_SHOULDER, RTMW_LEFT_SHOULDER)
        front_elbow = merge_point(HALPE_LEFT_ELBOW, RTMW_LEFT_ELBOW)
        front_wrist = merge_point(HALPE_LEFT_WRIST, RTMW_LEFT_WRIST)
        back_shoulder = merge_point(HALPE_RIGHT_SHOULDER, RTMW_RIGHT_SHOULDER)
        back_elbow = merge_point(HALPE_RIGHT_ELBOW, RTMW_RIGHT_ELBOW)
        back_wrist = merge_point(HALPE_RIGHT_WRIST, RTMW_RIGHT_WRIST)
        # NEW: toeoff side points (the actual toeoff side, not the lifting leg)
        toeoff_hip_pt = merge_point(HALPE_LEFT_HIP, RTMW_LEFT_HIP)
        toeoff_knee_pt = merge_point(HALPE_LEFT_KNEE, RTMW_LEFT_KNEE)

    angles = {}
    angles['knee_angle'] = calculate_angle(ankle_pt, knee_pt, hip_pt)
    angles['ankle_hip_nose'] = calculate_angle(ankle_pt, hip_pt, nose_pt)
    angles['torso_angle'] = angle_with_horizontal(hip_pt, front_shoulder)
    
    # knee_hip_vertical (existing - using lifting leg)
    vertical_ref = [hip_pt[0], hip_pt[1] - 100]
    angles['knee_hip_vertical'] = calculate_angle(knee_pt, hip_pt, vertical_ref)
    
    # NEW: toeoff side knee-hip-vertical angle
    toeoff_vertical_ref = [toeoff_hip_pt[0], toeoff_hip_pt[1] - 100]
    angles['toeoff_side_knee_hip_vertical'] = calculate_angle(toeoff_knee_pt, toeoff_hip_pt, toeoff_vertical_ref)
    
    # Elbow angles
    angles['toeoff_side_elbow_angle'] = calculate_angle(front_shoulder, front_elbow, front_wrist)
    angles['opposite_side_elbow_angle'] = calculate_angle(back_shoulder, back_elbow, back_wrist)
    
    return angles

def calculate_strike_kinematic_data(frame_idx, all_frames, wholebody_keypoints, side):
    """
    Calculate strike kinematics based on the strike side.
    If side='right': RIGHT keypoints for back knee, LEFT keypoints for front knee & dorsiflexion
    If side='left': LEFT keypoints for back knee, RIGHT keypoints for front knee & dorsiflexion
    """
    rtm_keypoints = all_frames[frame_idx][1]
    wb_keypoints = wholebody_keypoints[frame_idx]
    if len(wb_keypoints.shape) == 3:
        wb_keypoints = wb_keypoints[0]

    def merge_point(r_idx, w_idx):
        return (rtm_keypoints[r_idx][:2] + wb_keypoints[w_idx][:2]) / 2

    if side == 'right':
        # Strike is right: RIGHT leg is back, LEFT leg is front
        back_hip = merge_point(HALPE_RIGHT_HIP, RTMW_RIGHT_HIP)
        back_knee = merge_point(HALPE_RIGHT_KNEE, RTMW_RIGHT_KNEE)
        back_ankle = merge_point(HALPE_RIGHT_ANKLE, RTMW_RIGHT_ANKLE)
        front_hip = merge_point(HALPE_LEFT_HIP, RTMW_LEFT_HIP)
        front_knee = merge_point(HALPE_LEFT_KNEE, RTMW_LEFT_KNEE)
        front_ankle = merge_point(HALPE_LEFT_ANKLE, RTMW_LEFT_ANKLE)
        front_toe = merge_point(HALPE_LEFT_BIGTOE, RTMW_LEFT_ANKLE)
    else:  # side == 'left'
        # Strike is left: LEFT leg is back, RIGHT leg is front
        back_hip = merge_point(HALPE_LEFT_HIP, RTMW_LEFT_HIP)
        back_knee = merge_point(HALPE_LEFT_KNEE, RTMW_LEFT_KNEE)
        back_ankle = merge_point(HALPE_LEFT_ANKLE, RTMW_LEFT_ANKLE)
        front_hip = merge_point(HALPE_RIGHT_HIP, RTMW_RIGHT_HIP)
        front_knee = merge_point(HALPE_RIGHT_KNEE, RTMW_RIGHT_KNEE)
        front_ankle = merge_point(HALPE_RIGHT_ANKLE, RTMW_RIGHT_ANKLE)
        front_toe = merge_point(HALPE_RIGHT_BIGTOE, RTMW_RIGHT_ANKLE)

    angles = {}
    angles['back_leg_knee_angle'] = calculate_angle(back_ankle, back_knee, back_hip)
    angles['front_leg_knee_angle'] = calculate_angle(front_ankle, front_knee, front_hip)
    angles['front_leg_dorsiflexion_angle'] = calculate_angle(front_toe, front_ankle, front_knee)
    angles['back_ankle_elevation'] = back_ankle[1] - front_ankle[1]
    
    return angles


# ----------------------------------------------------------------
# Main video processing function using Modal
# ----------------------------------------------------------------
@app.function(
    gpu="A10G",
    image=image,
    secrets=[modal.Secret.from_name("aws-secret")],
    volumes={"/root/.cache/rtmlib/hub/checkpoints": volume},
)
def process_video(video_bytes, filename, is_front_camera=False):
    """
    Processes an uploaded sprint video using RTM and Wholebody models,
    performs event detection with improved verification, 
    calculates kinematics, and uploads processed results to AWS S3.

    Toe-off is determined by scanning frames for an ~vertical ankle-to-toe vector.
    Strike is determined by scanning frames for the first moment the knee->hip
    vector is within ±10° of a vertical line at the “touchdown side hip” X-position.
    """
    import cv2
    import numpy as np
    import tempfile
    import boto3
    from rtmlib import BodyWithFeet, Wholebody, draw_skeleton

    base_key = filename.rsplit('.', 1)[0]
    output_bucket = "sagemaker-processed-videos-677276086793"
    output_prefix = f"{base_key}/analysis"

    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
        temp_file.write(video_bytes)
        temp_path = temp_file.name

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        return {"message": f"Failed to open video {filename}"}

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video info: {frame_width}x{frame_height}, fps={fps}, total frames={total_frames}")

    print("Initializing RTM + Wholebody models on GPU...")
    rtm_model = BodyWithFeet(mode='balanced', to_openpose=False, backend='onnxruntime', device='cuda')
    wholebody_model = Wholebody(mode='balanced', backend='onnxruntime', device='cuda')

    processed_path = f"/tmp/processed_{base_key}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(processed_path, fourcc, fps, (frame_width, frame_height))

    valid_frame_count = 0
    frame_count = 0

    left_data = {'ankle': [], 'ankle_positions': []}
    right_data = {'ankle': [], 'ankle_positions': []}
    frames_list = []
    all_frames = {}
    wholebody_keypoints = {}
    wholebody_scores = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        try:
            keypoints, scores = rtm_model(frame)
            if keypoints.size == 0 or scores.size == 0:
                out.write(frame)
                frame_count += 1
                continue
            keypoints = keypoints[0]
            scores = scores[0]
            print(f"Frame {frame_count} RTM keypoints shape: {keypoints.shape}, scores shape: {np.array(scores).shape}")

            wb_keypoints, wb_scores = wholebody_model(frame)
            if isinstance(wb_keypoints, (list, np.ndarray)) and len(wb_keypoints) > 0:
                wb_keypoints_arr = np.array(wb_keypoints[0])
            else:
                wb_keypoints_arr = None

            if isinstance(wb_scores, (list, np.ndarray)) and len(wb_scores) > 0:
                wb_scores_arr = np.array(wb_scores[0])
            else:
                wb_scores_arr = None

            if wb_keypoints_arr is not None:
                print(f"Frame {frame_count} WB keypoints shape: {wb_keypoints_arr.shape}", end=" ")
            if wb_scores_arr is not None:
                print(f"Frame {frame_count} WB scores shape: {wb_scores_arr.shape}")
            if wb_scores_arr is not None and wb_scores_arr.ndim == 2 and wb_scores_arr.shape[0] == 1:
                wb_scores = wb_scores_arr[0]
            else:
                wb_scores = wb_scores_arr

            if wb_keypoints_arr is None or wb_keypoints_arr.shape[0] < 17:
                out.write(frame)
                frame_count += 1
                continue

            overlay_frame = draw_skeleton(
                frame.copy(),
                np.array([keypoints]),
                np.array([scores]),
                openpose_skeleton=False,
                kpt_thr=0.55
            )
            out.write(overlay_frame)

            all_frames[frame_count] = (frame, keypoints, scores)
            wholebody_keypoints[frame_count] = wb_keypoints
            wholebody_scores[frame_count] = wb_scores

            required_confidence = 0.55
            nose_ok = (float(scores[HALPE_NOSE]) > required_confidence and float(wb_scores[RTMW_NOSE]) > required_confidence)
            hip_ok = (float(scores[HALPE_LEFT_HIP]) > required_confidence and
                      float(scores[HALPE_RIGHT_HIP]) > required_confidence and
                      float(wb_scores[RTMW_LEFT_HIP]) > required_confidence and
                      float(wb_scores[RTMW_RIGHT_HIP]) > required_confidence)
            ankle_ok = (float(scores[HALPE_LEFT_ANKLE]) > required_confidence and
                        float(scores[HALPE_RIGHT_ANKLE]) > required_confidence and
                        float(wb_scores[RTMW_LEFT_ANKLE]) > required_confidence and
                        float(wb_scores[RTMW_RIGHT_ANKLE]) > required_confidence)
            foot_ok = all(float(scores[idx]) > required_confidence for idx in [
                HALPE_LEFT_ANKLE, HALPE_RIGHT_ANKLE,
                HALPE_LEFT_HEEL, HALPE_RIGHT_HEEL,
                HALPE_LEFT_BIGTOE, HALPE_RIGHT_BIGTOE,
                HALPE_LEFT_SMALLTOE, HALPE_RIGHT_SMALLTOE
            ])
            if nose_ok and hip_ok and ankle_ok and foot_ok:
                valid_frame_count += 1
                # negative y so that a higher foot in the image has a bigger numeric value
                left_data['ankle'].append(-keypoints[HALPE_LEFT_ANKLE][1])
                right_data['ankle'].append(-keypoints[HALPE_RIGHT_ANKLE][1])
                left_data['ankle_positions'].append(keypoints[HALPE_LEFT_ANKLE])
                right_data['ankle_positions'].append(keypoints[HALPE_RIGHT_ANKLE])
                frames_list.append(frame_count)
            else:
                print(f"Frame {frame_count}: Low confidence keypoints (nose, hips, ankles, or foot)")
        except Exception as e:
            traceback.print_exc()
            out.write(frame)

        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames. Valid frames: {valid_frame_count}")
            try:
                print(f"Frame {frame_count} RTM confidences: {np.array(scores).tolist()}")
            except Exception as ex:
                print(f"Error logging confidences for frame {frame_count}: {ex}")

    cap.release()
    out.release()
    print(f"Processing complete. Total frames: {total_frames}, Valid frames: {valid_frame_count}")

    s3_client = boto3.client('s3')
    if valid_frame_count < 5:
        print("Not enough valid frames. Marking analysis as insufficient data.")
        try:
            s3_client.put_object(Bucket=output_bucket, Key=f"{base_key}/analysis/", Body=b"")
        except Exception as e:
            print(f"Error creating analysis folder: {e}")
        try:
            s3_client.put_object(
                Bucket=output_bucket,
                Key=f"{base_key}/analysis/analysis_failed.txt",
                Body="Try new video with better lighting and clearer view.".encode(),
                ContentType='text/plain'
            )
        except Exception as e:
            print("Error uploading analysis failed text:", e)
        return {"message": "analysis failed"}

    frames_array = np.array(frames_list)
    left_ankle_velocity = np.gradient(np.array(left_data['ankle']), frames_array)
    right_ankle_velocity = np.gradient(np.array(right_data['ankle']), frames_array)

    left_events = find_sprint_events(frames_array, left_ankle_velocity, all_frames,
                                     wholebody_keypoints, wholebody_scores, frame_width, frame_height, is_right=False)
    right_events = find_sprint_events(frames_array, right_ankle_velocity, all_frames,
                                      wholebody_keypoints, wholebody_scores, frame_width, frame_height, is_right=True)
    print(f"Found {len(left_events['verified_touchdown_frames'])} left TD, {len(right_events['verified_touchdown_frames'])} right TD")

    # Try to find the best sequence from all verified frames (both sides)
    best_sequence = find_best_sequence(left_events, right_events, wholebody_keypoints, frame_width)
    result_dict = {"message": "No valid sequence found"}
    if best_sequence:
        print("BEST SEQUENCE =>", best_sequence)
        kinematic_text = write_kinematic_data(best_sequence, all_frames, wholebody_keypoints,
                                              left_events, right_events)
        result_dict = {"message": "Processing complete", "sequence_info": best_sequence}
    else:
        kinematic_text = "insufficient data"
        result_dict = {"message": "No valid sequence found, insufficient data"}

    try:
        s3_client.put_object(Bucket=output_bucket, Key=f"{base_key}/analysis/", Body=b"")
    except Exception as e:
        print(f"Error creating analysis folder: {e}")

    # Upload processed video
    try:
        with open(processed_path, 'rb') as f:
            video_content = f.read()
        video_key = f"{base_key}/processed_video_{base_key}.mp4"
        s3_client.put_object(
            Bucket=output_bucket,
            Key=video_key,
            Body=video_content,
            ContentType='video/mp4'
        )
        result_dict["video_path"] = video_key
        result_dict["video_size"] = os.path.getsize(processed_path)
    except Exception as e:
        print("Error uploading processed video:", e)

    # Helper to figure out side for each event, even in fallback
    def get_event_side_for_print(seq, evt_type):
        if evt_type == 'touchdown':
            return seq.get('td_side', 'unknown')
        elif evt_type == 'toeoff':
            return seq.get('to_side', 'unknown')
        elif evt_type == 'strike':
            return seq.get('st_side', 'unknown')
        return 'unknown'

    if best_sequence:
        frame_types = {
            'touchdown': best_sequence['touchdown'],
            'toeoff': best_sequence['toeoff'],
            'strike': best_sequence['strike']
        }
        for frame_type, fr_idx in frame_types.items():
            if fr_idx is not None and fr_idx in all_frames:
                try:
                    side_for_event = get_event_side_for_print(best_sequence, frame_type)
                    print(f"Selected Sequence : {frame_type.capitalize()} Frame {fr_idx}, side={side_for_event}")
                    
                    fr_img = all_frames[fr_idx][0].copy()
                    rtm_kpts = all_frames[fr_idx][1]
                    rtm_scores = all_frames[fr_idx][2]
                    img_skel = draw_skeleton(
                        fr_img,
                        np.array([rtm_kpts]),
                        np.array([rtm_scores]),
                        openpose_skeleton=False,
                        kpt_thr=0.55
                    )

                    out_path = f"kinogram_{frame_type}.jpg"
                    print(f"Uploading {frame_type} frame to: {output_prefix}/{out_path}")
                    cv2.imwrite(out_path, img_skel)
                    with open(out_path, 'rb') as f:
                        s3_client.put_object(
                            Bucket=output_bucket,
                            Key=f"{output_prefix}/{out_path}",
                            Body=f.read()
                        )
                    print(f"Successfully uploaded {frame_type} frame")
                except Exception as e:
                    print(f"Error saving frame {frame_type}:", e)
                    traceback.print_exc()

        # Upload kinematic text
        txt_key = f"{output_prefix}/kinematic_data.txt"
        print(f"Uploading kinematic text to: {txt_key}")
        print(f"Processing video with camera type: {'front' if is_front_camera else 'back'}")
        print(f"Uploading kinematic text to: {txt_key}")
        try:
            s3_client.put_object(
                Bucket=output_bucket,
                Key=txt_key,
                Body=kinematic_text.encode(),
                ContentType='text/plain'
            )
            print("Successfully uploaded kinematic text")
        except Exception as e:
            print("Error uploading kinematic text:", e)

        return convert_np_to_py(result_dict)
    else:
        failed_txt_key = f"{output_prefix}/analysis_failed.txt"
        print(f"Uploading analysis failure text to: {failed_txt_key}")
        try:
            s3_client.put_object(
                Bucket=output_bucket,
                Key=failed_txt_key,
                Body="analysis failed".encode(),
                ContentType='text/plain'
            )
            print("Successfully uploaded analysis failure text")
        except Exception as e:
            print("Error uploading analysis failed text:", e)
        return convert_np_to_py(result_dict)

# ----------------------------------------------------------------
# FastAPI endpoint creation for cloud service
# ----------------------------------------------------------------
@app.function(image=get_image())
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, UploadFile, File, Form
    from fastapi.responses import JSONResponse
    app = FastAPI()

    @app.post("/process-video")
    async def handle_video(file: UploadFile = File(...), isFrontCamera: str = Form("false")):
        contents = await file.read()
        is_front_camera = isFrontCamera.lower() == "true"
        result = process_video.remote(contents, file.filename, is_front_camera)
        return JSONResponse(content=convert_np_to_py(result))

    return app
