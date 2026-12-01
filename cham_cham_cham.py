"""
Cham Cham Cham — webcam prototype (player = looker, 4 directions)

The computer chants "CHAM, CHAM, CHAM!" and points on the final beat.
Turn your head UP / DOWN / LEFT / RIGHT on that beat. Turn the same way
it points and you're caught. Turn too early, or late enough that you were
clearly reacting to the arrow, and you lose too. Each dodge speeds up the chant.

Setup:
    pip install opencv-python mediapipe
    python cham_cham_cham.py

Keys: SPACE = calibrate / start / restart, C = recalibrate, Q or ESC = quit
The face model (~4 MB) downloads next to this file on first run.
"""
import os
import random
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# ---------------- Tuning ----------------
YAW_THRESH = 0.12      # left/right offset (fraction of face width) that counts as a turn
PITCH_THRESH = 0.07    # up/down offset (fraction of face height) that counts as a turn
ONSET_FRACTION = 0.4   # a turn "starts" once it passes this fraction of the threshold
EARLY_GRACE = 0.20     # s — you may start turning this long before the final beat
REACT_LIMIT = 0.15     # s — starting later than this after the reveal = reacting
COMMIT_WINDOW = 0.70   # s — must complete a full turn within this after the reveal
CAMERA_LATENCY = 0.08  # s — webcam frames show the slight past; tune for your camera
START_BEAT = 0.60      # s between chant beats at the start
MIN_BEAT = 0.30        # fastest the chant gets
SPEEDUP = 0.90         # beat interval multiplier after each dodge
RESULT_TIME = 1.6      # s to show each round's result
CALIB_FRAMES = 20

DIRS = ["UP", "DOWN", "LEFT", "RIGHT"]
VEC = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

# Face mesh landmark indices
NOSE, CHEEK_A, CHEEK_B, FOREHEAD, CHIN = 1, 234, 454, 10, 152

FONT = cv2.FONT_HERSHEY_DUPLEX


# ---------------- Pose + judging (pure logic) ----------------
def raw_pose(lms):
    """Nose offset from the face's center, as fractions of face width/height."""
    n, a, b, t, c = lms[NOSE], lms[CHEEK_A], lms[CHEEK_B], lms[FOREHEAD], lms[CHIN]
    w = abs(b.x - a.x) or 1e-6
    h = abs(c.y - t.y) or 1e-6
    yaw = (n.x - (a.x + b.x) / 2) / w
    pitch = (n.y - (t.y + c.y) / 2) / h
    return yaw, pitch


def direction_of(nx, ny):
    """nx, ny are normalized so 1.0 = a full turn. Image y grows downward."""
    if abs(nx) >= abs(ny):
        return "RIGHT" if nx > 0 else "LEFT"
    return "DOWN" if ny > 0 else "UP"


def judge(samples, t_reveal, now):
    """
    samples: list of (t, nx, ny) since the chant started.
    Returns None while undecided, else (verdict, direction):
    verdict in {"OK", "EARLY", "LATE", "NO_TURN"}.
    """
    commit_i = None
    for i, (_, nx, ny) in enumerate(samples):
        if max(abs(nx), abs(ny)) >= 1.0:
            commit_i = i
            break

    if commit_i is None:
        if now >= t_reveal + COMMIT_WINDOW:
            return ("NO_TURN", None)
        return None

    # Walk back from the full turn to where this movement began.
    onset_i = commit_i
    while onset_i > 0:
        _, px, py = samples[onset_i - 1]
        if max(abs(px), abs(py)) < ONSET_FRACTION:
            break
        onset_i -= 1
    onset_t = samples[onset_i][0]
    _, cx, cy = samples[commit_i]
    d = direction_of(cx, cy)

    if onset_t < t_reveal - EARLY_GRACE:
        return ("EARLY", d)
    if now < t_reveal:
        return None  # turn is underway on time; wait for the reveal
    if onset_t > t_reveal + REACT_LIMIT:
        return ("LATE", d)
    return ("OK", d)


def pick_direction(history):
    """Computer's point. Random for now — swap in pattern prediction later."""
    return random.choice(DIRS)


# ---------------- Drawing ----------------
def put(img, text, y, scale=1.0, color=(255, 255, 255), thick=2):
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    x = (img.shape[1] - w) // 2
    cv2.putText(img, text, (x, y), FONT, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw_arrow(img, d, color=(0, 0, 255)):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    L = int(min(w, h) * 0.3)
    vx, vy = VEC[d]
    cv2.arrowedLine(img, (cx, cy), (cx + vx * L, cy + vy * L), (0, 0, 0), 20, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(img, (cx, cy), (cx + vx * L, cy + vy * L), color, 12, cv2.LINE_AA, tipLength=0.3)


# ---------------- Main loop ----------------
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def main():
    ensure_model()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Couldn't open webcam 0.")

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    state = "CALIBRATE"
    calibrating, calib, neutral = False, [], None
    beat, streak, best = START_BEAT, 0, 0
    samples = deque(maxlen=400)
    t_chant = t_reveal = result_until = 0.0
    cpu_dir, msg, msg_color, player_dir, lost = None, "", (255, 255, 255), None, False
    neutral_since = None
    history = []
    t0, last_ms = time.monotonic(), -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_frame = time.monotonic() - CAMERA_LATENCY
        frame = cv2.flip(frame, 1)  # mirror view: your left is screen-left

        ms = max(int((time.monotonic() - t0) * 1000), last_ms + 1)
        last_ms = ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        now = time.monotonic()

        pose = raw_pose(res.face_landmarks[0]) if res.face_landmarks else None
        norm = None
        if pose and neutral:
            norm = ((pose[0] - neutral[0]) / YAW_THRESH, (pose[1] - neutral[1]) / PITCH_THRESH)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            state, calibrating, calib = "CALIBRATE", False, []

        # ---- State machine ----
        if state == "CALIBRATE":
            put(frame, "Look straight at the camera", 60, 1.0)
            put(frame, "Press SPACE to calibrate", 110, 0.9, (0, 255, 255))
            if key == ord(" "):
                calibrating, calib = True, []
            if calibrating and pose:
                calib.append(pose)
                put(frame, f"Hold still... {len(calib)}/{CALIB_FRAMES}", 160, 0.8)
                if len(calib) >= CALIB_FRAMES:
                    neutral = (sum(p[0] for p in calib) / len(calib),
                               sum(p[1] for p in calib) / len(calib))
                    calibrating, state, neutral_since = False, "READY", None

        elif state == "READY":
            put(frame, "Face the camera to start the round", 60, 0.9)
            if norm and max(abs(norm[0]), abs(norm[1])) < 0.3:
                neutral_since = neutral_since or now
                if now - neutral_since > 0.5:
                    cpu_dir = pick_direction(history)
                    samples.clear()
                    t_chant = now + 0.4
                    t_reveal = t_chant + 2 * beat
                    state = "CHANT"
            else:
                neutral_since = None

        elif state == "CHANT":
            if norm:
                samples.append((t_frame, norm[0], norm[1]))
            if now < t_chant:
                put(frame, "Ready...", 80, 1.4)
            else:
                k = min(int((now - t_chant) / beat), 2)
                put(frame, ["CHAM", "CHAM", "CHAM!"][k], 80, 1.6 + 0.4 * k, (0, 255, 255))
            if now >= t_reveal:
                draw_arrow(frame, cpu_dir)

            verdict = judge(list(samples), t_reveal, t_frame)
            if verdict:
                kind, player_dir = verdict
                if player_dir:
                    history.append(player_dir)
                lost = True
                if kind == "EARLY":
                    msg, msg_color = "Too early! Wait for the last CHAM", (0, 165, 255)
                elif kind == "LATE":
                    msg, msg_color = "Too slow, you reacted to the arrow", (0, 165, 255)
                elif kind == "NO_TURN":
                    msg, msg_color = "You didn't turn!", (0, 165, 255)
                elif player_dir == cpu_dir:
                    msg, msg_color = f"CAUGHT! You turned {player_dir}", (0, 0, 255)
                else:
                    lost = False
                    streak += 1
                    best = max(best, streak)
                    beat = max(MIN_BEAT, beat * SPEEDUP)
                    msg, msg_color = f"DODGED! You went {player_dir}", (0, 255, 0)
                state, result_until = "RESULT", now + RESULT_TIME

        elif state == "RESULT":
            draw_arrow(frame, cpu_dir)
            put(frame, msg, 80, 1.0, msg_color)
            if now >= result_until:
                state, neutral_since = ("GAMEOVER" if lost else "READY"), None

        elif state == "GAMEOVER":
            put(frame, "GAME OVER", 80, 1.6, (0, 0, 255))
            put(frame, msg, 130, 0.8)
            put(frame, f"Streak: {streak}   Best: {best}", 180, 0.9)
            put(frame, "SPACE to play again", 230, 0.8, (0, 255, 255))
            if key == ord(" "):
                streak, beat, state, neutral_since = 0, START_BEAT, "READY", None

        # ---- HUD ----
        h = frame.shape[0]
        cv2.putText(frame, f"Streak {streak}  Best {best}  Beat {beat:.2f}s",
                    (10, h - 40), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if norm:
            live = direction_of(*norm) if max(abs(norm[0]), abs(norm[1])) >= 1.0 else "center"
            cv2.putText(frame, f"yaw {norm[0]:+.2f}  pitch {norm[1]:+.2f}  -> {live}",
                        (10, h - 15), FONT, 0.6, (200, 255, 200), 1, cv2.LINE_AA)
        elif not pose:
            cv2.putText(frame, "No face detected", (10, h - 15), FONT, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

        cv2.imshow("Cham Cham Cham", frame)

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
