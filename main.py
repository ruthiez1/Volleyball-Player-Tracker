from ultralytics import YOLO
import cv2
import argparse
import time
import csv
from datetime import datetime
import os
import numpy as np

# ─────────────────────────────────────────────
#  KEYPOINT INDEX MAP  (YOLOv8-pose, COCO 17)
# ─────────────────────────────────────────────
KP = { # maps human body parts to YOLOv8’s 17‑keypoint index system.
    # index positions of body parts 
    'nose':            0,
    'left_eye':        1,  'right_eye':        2,
    'left_ear':        3,  'right_ear':         4,
    'left_shoulder':   5,  'right_shoulder':    6,
    'left_elbow':      7,  'right_elbow':       8,
    'left_wrist':      9,  'right_wrist':      10,
    'left_hip':       11,  'right_hip':        12,
    'left_knee':      13,  'right_knee':       14,
    'left_ankle':     15,  'right_ankle':      16,
}

SKELETON = [ #pairs of keypoints that should be connected with lines when drawing the pose.
    (KP['left_shoulder'],  KP['right_shoulder']),
    (KP['left_shoulder'],  KP['left_elbow']),
    (KP['left_elbow'],     KP['left_wrist']),
    (KP['right_shoulder'], KP['right_elbow']),
    (KP['right_elbow'],    KP['right_wrist']),
    (KP['left_shoulder'],  KP['left_hip']),
    (KP['right_shoulder'], KP['right_hip']),
    (KP['left_hip'],       KP['right_hip']),
    (KP['left_hip'],       KP['left_knee']),
    (KP['left_knee'],      KP['left_ankle']),
    (KP['right_hip'],      KP['right_knee']),
    (KP['right_knee'],     KP['right_ankle']),
]

# defines which three keypoints form each joint angle (A‑B‑C, angle at B)
ANGLE_DEFS = [
    ('left_elbow_angle',    KP['left_shoulder'],  KP['left_elbow'],     KP['left_wrist']),
    ('right_elbow_angle',   KP['right_shoulder'], KP['right_elbow'],    KP['right_wrist']),
    ('left_knee_angle',     KP['left_hip'],        KP['left_knee'],      KP['left_ankle']),
    ('right_knee_angle',    KP['right_hip'],       KP['right_knee'],     KP['right_ankle']),
    ('left_shoulder_angle', KP['left_elbow'],      KP['left_shoulder'],  KP['left_hip']),
    ('right_shoulder_angle',KP['right_elbow'],     KP['right_shoulder'], KP['right_hip']),
    ('left_hip_angle',      KP['left_shoulder'],   KP['left_hip'],       KP['left_knee']),
    ('right_hip_angle',     KP['right_shoulder'],  KP['right_hip'],      KP['right_knee']),
    ('torso_lean_angle',    KP['left_shoulder'],   KP['left_hip'],       KP['right_hip']),
]

# 12 distinct colours for player IDs (BGR)
PLAYER_COLORS = [
    (0,   255,   0), (0,   140, 255), (255,  50,  50), (255,   0, 200),
    (0,   200, 255), (200, 255,   0), (128,   0, 255), (0,   255, 200),
    (255, 200,   0), (0,   100, 255), (255, 100, 100), (100, 255, 100),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',       required=True,            help='Input video path')
    parser.add_argument('--output',      required=True,            help='Output video path')
    parser.add_argument('--model',       default='yolov8m-pose.pt',
                        help='YOLO pose model (default: yolov8m-pose.pt for better accuracy)')
    parser.add_argument('--conf',        type=float, default=0.2,
                        help='Detection confidence threshold (lower = detects more players)')
    parser.add_argument('--iou',         type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--max_players', type=int,   default=20,
                        help='Max simultaneous players to process per frame')
    parser.add_argument('--hide_angles', action='store_true',
                        help='Hide angle labels on video (CSV still records them)')
    parser.add_argument('--min_box_area',type=int,   default=1000,
                        help='Ignore detections with box area smaller than this (px²) — filters spectators')
    return parser.parse_args()


#  FRAME SELECTOR

def select_start_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_frame = 0
    print('\nLEFT/RIGHT to navigate  |  ENTER to select  |  ESC to cancel\n')

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, f'Frame: {current_frame}/{total_frames}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Select Start Frame', frame)
        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            current_frame = 0
            break
        elif key in (81, 2, 63234):
            current_frame = max(0, current_frame - 1)
        elif key in (83, 3, 63235):
            current_frame = min(total_frames - 1, current_frame + 1)
        elif key == 13:
            break

    cv2.destroyWindow('Select Start Frame')
    return current_frame, cap


#  POSE / GEOMETRY HELPERS

def get_keypoints(pose_result, person_idx):
    # returns the 17×3 array for a detected person
    kps = pose_result.keypoints
    if kps is None or person_idx >= len(kps.data):
        return None
    return kps.data[person_idx].cpu().numpy()   # (17, 3)


def joint_angle(kps, idx_a, idx_b, idx_c, min_conf=0.25):
    # calculates angle between three keypoints using vector math
    if kps is None:
        return None
    pa, pb, pc = kps[idx_a], kps[idx_b], kps[idx_c] # get the three keypoints 
    if pa[2] < min_conf or pb[2] < min_conf or pc[2] < min_conf:
        return None
    ba = pa[:2] - pb[:2]
    bc = pc[:2] - pb[:2]
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    # linalgnorm is magnitude like ||4||
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

# how the math works
# takes three keypoints:
# A —— B —— C
# and finds the angle at B.
# ba and bc are vectors 
# pa[:2] means take only x and y (since each keypoint is [x, y, confidence])
# compute cosine of the angle using the dot product


def compute_all_angles(kps):
    return {name: joint_angle(kps, a, b, c) for name, a, b, c in ANGLE_DEFS}


def torso_height_ratio(kps, min_conf=0.25):
    # how crouched someone is 
    if kps is None:
        return None
    ls, rs = kps[KP['left_shoulder']], kps[KP['right_shoulder']]
    lh, rh = kps[KP['left_hip']],      kps[KP['right_hip']]
    la, ra = kps[KP['left_ankle']],     kps[KP['right_ankle']]
    if any(p[2] < min_conf for p in [ls, rs, lh, rh, la, ra]): #if any are unreliable, don't compute
        return None
    mid_shoulder = (ls[:2] + rs[:2]) / 2
    mid_hip      = (lh[:2] + rh[:2]) / 2
    mid_ankle    = (la[:2] + ra[:2]) / 2
    upper = np.linalg.norm(mid_shoulder - mid_hip) # distance between two points 
    lower = np.linalg.norm(mid_hip - mid_ankle)
    return float(upper / (lower + 1e-6))

# upper body length/lower body length
# standing tall: ratio ≈ 1
# crouching: ratio < 1
# deep squat: ratio ≪ 1





def jump_height_estimate(kps, ref_ankle_y, min_conf=0.25):
    # how high someone is off the ground 
    if kps is None or ref_ankle_y is None:
        return None
    la, ra = kps[KP['left_ankle']], kps[KP['right_ankle']]
    candidates = [p[1] for p in [la, ra] if p[2] >= min_conf]
    if not candidates:
        return None
    return float(ref_ankle_y - np.mean(candidates))

# returns ground ankle y - current ankle y


def wrist_reach_height(kps, min_conf=0.25):
    if kps is None:
        return None
    lw, rw = kps[KP['left_wrist']], kps[KP['right_wrist']]
    candidates = [p[1] for p in [lw, rw] if p[2] >= min_conf]
    return float(min(candidates)) if candidates else None
# returns the highest wrist (lowest y‑value) on the screen.


def speed_kmh(vx, vy, fps, px_per_meter=50):
    """Convert pixel/frame velocity to km/h. px_per_meter is a rough estimate."""
    speed_px_per_s = np.linalg.norm([vx, vy]) * fps
    speed_m_per_s  = speed_px_per_s / px_per_meter
    return float(speed_m_per_s * 3.6)

#  DRAWING

def draw_skeleton(frame, kps, color, min_conf=0.25):
    if kps is None:
        return
    for idx_a, idx_b in SKELETON:
        pa, pb = kps[idx_a], kps[idx_b]
        if pa[2] >= min_conf and pb[2] >= min_conf:
            cv2.line(frame, (int(pa[0]), int(pa[1])),
                     (int(pb[0]), int(pb[1])), color, 2)
    for kp in kps:
        if kp[2] >= min_conf:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, color, -1)


def draw_angle_labels(frame, kps, angles, color, min_conf=0.25):
    if kps is None:
        return
    vertex_map = {name: b for name, a, b, c in ANGLE_DEFS}
    for name, deg in angles.items():
        if deg is None:
            continue
        vkp = kps[vertex_map[name]]
        if vkp[2] < min_conf:
            continue
        cv2.putText(frame, f'{int(deg)}',
                    (int(vkp[0]) + 6, int(vkp[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def player_color(track_id):
    return PLAYER_COLORS[int(track_id) % len(PLAYER_COLORS)]


#  CSV

def setup_csv(output_path):
    path = os.path.splitext(output_path)[0] + '_tracking.csv'
    f    = open(path, 'w', newline='')
    w    = csv.writer(f)

    kp_cols    = [f'kp_{name}_{ax}' for name in KP for ax in ('x', 'y', 'conf')]
    angle_cols = [name for name, *_ in ANGLE_DEFS]
    derived    = ['torso_height_ratio', 'jump_height_px', 'wrist_reach_y', 'speed_kmh']

    w.writerow(['timestamp', 'frame', 'track_id',
                'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'vx', 'vy']
               + kp_cols + angle_cols + derived)
    return f, w, path


#  MAIN

def main():
    args = parse_args()
    print(f'\nLoading model: {args.model}')
    model = YOLO(args.model)

    start_frame, cap = select_start_frame(args.input)
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = cv2.VideoWriter(args.output,
                          cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    csv_f, csv_w, csv_path = setup_csv(args.output)
    print(f'CSV → {csv_path}')
    print(f'conf={args.conf}  iou={args.iou}  min_box_area={args.min_box_area}\n')

    player_state = {}   # track_id → state dict

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_count = start_frame
    start_time  = datetime.now()
    prev_time   = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        dt  = max(now - prev_time, 1e-6)
        ts  = (datetime.now() - start_time).total_seconds()

        # YOLOv8-pose + ByteTrack 
        results = model.track(
            frame,
            classes=[0],
            conf=args.conf,
            iou=args.iou,
            persist=True,           # critical: keeps track buffer alive between frames
            tracker='bytetrack.yaml',
            verbose=False,
        )

        result = results[0]
        boxes  = result.boxes

        if boxes is None or len(boxes) == 0:
            cv2.putText(frame, f'Frame {frame_count}  |  Players: 0',
                        (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            out.write(frame)
            cv2.imshow('Tracking', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            prev_time = now
            frame_count += 1
            continue

        ids  = (boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else np.arange(len(boxes)))
        xyxy = boxes.xyxy.cpu().numpy()

        # Filter out tiny boxes (spectators, background people)
        areas  = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        keep   = np.where(areas >= args.min_box_area)[0]

        # Sort kept detections by box size descending (largest = on-court players)
        # then cap at max_players
        keep = keep[np.argsort(areas[keep])[::-1]][:args.max_players]

        player_count = 0

        for rank in keep:
            tid   = ids[rank]
            box   = xyxy[rank]
            kps   = get_keypoints(result, int(rank))
            color = player_color(tid)

            cx = float((box[0] + box[2]) / 2)
            cy = float((box[1] + box[3]) / 2)

            # Per-player state 
            if tid not in player_state:
                player_state[tid] = {
                    'velocity':      np.array([0.0, 0.0]),
                    'prev_centroid': np.array([cx, cy]),
                    'ref_ankle_y':   None,
                    'frames_seen':   0,
                }
            state = player_state[tid]

            raw_vel           = (np.array([cx, cy]) - state['prev_centroid']) / dt
            # Stronger smoothing to reduce velocity noise
            state['velocity'] = 0.8 * state['velocity'] + 0.2 * raw_vel
            vx, vy            = state['velocity']

            # Ground reference: use the MAXIMUM ankle Y seen so far
            # (largest Y = lowest on screen = standing = true ground level)
            if kps is not None:
                la, ra = kps[KP['left_ankle']], kps[KP['right_ankle']]
                ground_candidates = [p[1] for p in [la, ra] if p[2] >= 0.25]
                if ground_candidates:
                    new_ref = float(max(ground_candidates))
                    if state['ref_ankle_y'] is None:
                        state['ref_ankle_y'] = new_ref
                    else:
                        # Only update if player appears to be on the ground
                        state['ref_ankle_y'] = max(state['ref_ankle_y'], new_ref)

            # Compute angles + derived metrics 
            angles      = compute_all_angles(kps)
            crouch      = torso_height_ratio(kps)
            jump_h      = jump_height_estimate(kps, state['ref_ankle_y'])
            wrist_reach = wrist_reach_height(kps)
            spd         = speed_kmh(vx, vy, fps)

            # Draw 
            draw_skeleton(frame, kps, color)
            if not args.hide_angles:
                draw_angle_labels(frame, kps, angles, color)

            cv2.rectangle(frame,
                          (int(box[0]), int(box[1])),
                          (int(box[2]), int(box[3])),
                          color, 2)

            # Player ID label with speed
            label = f'P{tid}  {spd:.1f}km/h'
            cv2.putText(frame, label,
                        (int(box[0]), int(box[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Jump label
            if jump_h is not None and jump_h > 8:
                cv2.putText(frame, f'JUMP +{jump_h:.0f}px',
                            (int(box[0]), int(box[3]) + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # CSV 
            kp_vals = []
            for i in range(17):
                if kps is not None:
                    kp_vals += [float(kps[i][0]), float(kps[i][1]), float(kps[i][2])]
                else:
                    kp_vals += [None, None, None]

            csv_w.writerow(
                [round(ts, 4), frame_count, tid,
                 round(float(box[0]), 2), round(float(box[1]), 2),
                 round(float(box[2]), 2), round(float(box[3]), 2),
                 round(cx, 2), round(cy, 2),
                 round(vx, 3), round(vy, 3)]
                + kp_vals
                + [angles.get(name) for name, *_ in ANGLE_DEFS]
                + [crouch, jump_h, wrist_reach, round(spd, 2)]
            )

            state['prev_centroid'] = np.array([cx, cy])
            state['frames_seen']  += 1
            player_count          += 1

        cv2.putText(frame, f'Frame {frame_count}  |  Players: {player_count}',
                    (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        out.write(frame)
        cv2.imshow('Tracking', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        prev_time = now
        frame_count += 1

    csv_f.close()
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f'\nDone.')
    print(f'Video: {args.output}')
    print(f'CSV:   {csv_path}')


if __name__ == '__main__':
    main()

#  USAGE
#  Basic:
#    python3 main.py --input clip.mov --output output.mp4
#
#  Detect more players (lower confidence, ignore tiny boxes):
#    python3 main.py --input clip.mov --output output.mp4 --conf 0.15 --min_box_area 800
#
#  Hide angle labels on video (still in CSV):
#    python3 main.py --input clip.mov --output output.mp4 --hide_angles
#
#  Use larger model for best accuracy (slower, ~3x more accurate):
#    python3 main.py --input clip.mov --output output.mp4 --model yolov8l-pose.pt
#
#  CSV is saved as: output_tracking.csv (same location as output video)
#
#  CSV COLUMNS per (frame, player):
#    timestamp, frame, track_id
#    x1 y1 x2 y2          bounding box corners
#    cx cy                 centroid
#    vx vy                 velocity (px/frame at fps)
#    kp_<name>_x/y/conf   all 17 keypoints (51 columns)
#    *_angle x9            joint angles in degrees
#    torso_height_ratio    crouch proxy — lower means more bent
#    jump_height_px        pixels above standing ankle ref (positive = airborne)
#    wrist_reach_y         y of highest wrist (lower = reaching higher on screen)
#    speed_kmh             estimated speed in km/h (calibrate px_per_meter for accuracy)
# ─────────────────────────────────────────────────────────────────────────────

# python3 main.py --input clip.mov --output output.mp4
