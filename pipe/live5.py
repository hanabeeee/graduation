
import cv2
import mediapipe as mp
import math
import os
import time

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================================
# 1. 初期設定
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

POSE_MODEL = os.path.join(BASE_DIR, "pose_landmarker.task")
HAND_MODEL = os.path.join(BASE_DIR, "hand_landmarker.task")
FACE_MODEL = os.path.join(BASE_DIR, "face_landmarker.task")

for model in [POSE_MODEL, HAND_MODEL, FACE_MODEL]:
    if not os.path.isfile(model):
        raise FileNotFoundError(f"Model not found: {model}")

BaseOptions = python.BaseOptions
RunningMode = vision.RunningMode


# ==================================================
# 2. MediaPipe Tasks 初期化
# ==================================================

pose_options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

hand_options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

face_options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

pose = vision.PoseLandmarker.create_from_options(pose_options)
hands = vision.HandLandmarker.create_from_options(hand_options)
face = vision.FaceLandmarker.create_from_options(face_options)


# ==================================================
# 3. 骨格接続設定
# ==================================================

# OpenPose風の部位別カラー
COLORS = {
    "torso": (255, 180, 0),
    "left_arm": (0, 255, 0),
    "right_arm": (255, 0, 255),
    "left_leg": (0, 165, 255),
    "right_leg": (255, 255, 0),
    "face": (255, 255, 255),
    "hand": (0, 255, 255)
}

# Pose接続：部位ごとに色分け
POSE_CONNECTIONS = [
    # 胴体
    (11, 12, "torso"),
    (11, 23, "torso"),
    (12, 24, "torso"),
    (23, 24, "torso"),

    # 左腕
    (11, 13, "left_arm"),
    (13, 15, "left_arm"),
    (15, 17, "left_arm"),
    (15, 19, "left_arm"),
    (15, 21, "left_arm"),
    (17, 19, "left_arm"),

    # 右腕
    (12, 14, "right_arm"),
    (14, 16, "right_arm"),
    (16, 18, "right_arm"),
    (16, 20, "right_arm"),
    (16, 22, "right_arm"),
    (18, 20, "right_arm"),

    # 左脚
    (23, 25, "left_leg"),
    (25, 27, "left_leg"),
    (27, 29, "left_leg"),
    (29, 31, "left_leg"),
    (27, 31, "left_leg"),

    # 右脚
    (24, 26, "right_leg"),
    (26, 28, "right_leg"),
    (28, 30, "right_leg"),
    (30, 32, "right_leg"),
    (28, 32, "right_leg"),

    # 顔・首
    (0, 1, "face"),
    (1, 2, "face"),
    (2, 3, "face"),
    (3, 7, "face"),
    (0, 4, "face"),
    (4, 5, "face"),
    (5, 6, "face"),
    (6, 8, "face"),
    (9, 10, "face"),
]

# Hands接続
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Faceの主要ランドマーク
FACE_POINTS = [1, 33, 263, 61, 291, 152]

FACE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 0),
    (0, 3), (3, 5), (5, 4),
    (4, 2), (3, 1), (1, 4)
]


# ==================================================
# 4. 骨格描画関数
# ==================================================

def draw_pose_skeleton(frame, landmarks):

    h, w, _ = frame.shape

    points = []

    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)

        visible = lm.visibility >= 0.5

        points.append((x, y, visible))

    # 関節を接続
    for start, end, part in POSE_CONNECTIONS:

        x1, y1, v1 = points[start]
        x2, y2, v2 = points[end]

        if v1 and v2:
            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                COLORS[part],
                4,
                cv2.LINE_AA
            )

    # 関節を描画
    for x, y, visible in points:

        if visible:
            cv2.circle(
                frame,
                (x, y),
                5,
                (255, 255, 255),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 255),
                -1,
                cv2.LINE_AA
            )


# ==================================================
# 5. 手の骨格描画
# ==================================================

def draw_hand_skeleton(frame, landmarks):

    h, w, _ = frame.shape

    points = []

    for lm in landmarks:
        points.append((
            int(lm.x * w),
            int(lm.y * h)
        ))

    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            COLORS["hand"],
            2,
            cv2.LINE_AA
        )

    for x, y in points:

        cv2.circle(
            frame,
            (x, y),
            4,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )


# ==================================================
# 6. 顔の描画
# ==================================================

def draw_face_skeleton(frame, landmarks):

    h, w, _ = frame.shape

    points = []

    for idx in FACE_POINTS:

        lm = landmarks[idx]

        points.append((
            int(lm.x * w),
            int(lm.y * h)
        ))

    for start, end in FACE_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            COLORS["face"],
            2,
            cv2.LINE_AA
        )

    for x, y in points:

        cv2.circle(
            frame,
            (x, y),
            4,
            COLORS["face"],
            -1,
            cv2.LINE_AA
        )


# ==================================================
# 7. 関節角度計算
# ==================================================

def calculate_angle(a, b, c):

    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])

    dot = v1[0] * v2[0] + v1[1] * v2[1]

    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)

    if mag1 == 0 or mag2 == 0:
        return 0

    cos_theta = dot / (mag1 * mag2)
    cos_theta = max(-1.0, min(1.0, cos_theta))

    return math.degrees(math.acos(cos_theta))


# ==================================================
# 8. 手首の軌跡
# ==================================================

wrist_history = deque(maxlen=60)


def draw_wrist_trajectory(frame):

    if len(wrist_history) < 2:
        return

    for i in range(1, len(wrist_history)):

        cv2.line(
            frame,
            wrist_history[i - 1],
            wrist_history[i],
            (0, 0, 255),
            3,
            cv2.LINE_AA
        )


# ==================================================
# 9. カメラ起動
# ==================================================

cap = cv2.VideoCapture(0)

arm_raise_count = 0
arm_up = False

start_time = time.monotonic()

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        # ------------------------------------------
        # 検出
        # ------------------------------------------

        pose_results = pose.detect_for_video(
            mp_image, timestamp
        )

        hand_results = hands.detect_for_video(
            mp_image, timestamp
        )

        face_results = face.detect_for_video(
            mp_image, timestamp
        )

        posture_score = 0
        arm_angle = 0
        shoulder_status = "Unknown"
        neck_status = "Unknown"

        # ------------------------------------------
        # Pose解析
        # ------------------------------------------

        if pose_results.pose_landmarks:

            landmarks = pose_results.pose_landmarks[0]

            # 骨格描画
            draw_pose_skeleton(frame, landmarks)

            # 肩
            ls = landmarks[11]
            rs = landmarks[12]

            # 左耳・右耳
            le = landmarks[7]
            re = landmarks[8]

            shoulder_diff = abs(ls.y - rs.y)

            if shoulder_diff < 0.03:
                shoulder_status = "Good"
            elif shoulder_diff < 0.07:
                shoulder_status = "Slight Tilt"
            else:
                shoulder_status = "Bad"

            shoulder_center_x = (ls.x + rs.x) / 2
            ear_center_x = (le.x + re.x) / 2

            neck_forward = abs(
                ear_center_x - shoulder_center_x
            )

            if neck_forward < 0.03:
                neck_status = "Good"
            elif neck_forward < 0.07:
                neck_status = "Forward Head"
            else:
                neck_status = "Severe Forward Head"

            # 姿勢スコア
            posture_score = 100

            posture_score -= min(
                int(shoulder_diff * 500), 40
            )

            posture_score -= min(
                int(neck_forward * 500), 40
            )

            posture_score = max(
                0, min(100, posture_score)
            )

            # --------------------------------------
            # 左肘の角度
            # --------------------------------------

            left_shoulder = landmarks[11]
            left_elbow = landmarks[13]
            left_wrist = landmarks[15]

            shoulder_point = (
                int(left_shoulder.x * w),
                int(left_shoulder.y * h)
            )

            elbow_point = (
                int(left_elbow.x * w),
                int(left_elbow.y * h)
            )

            wrist_point = (
                int(left_wrist.x * w),
                int(left_wrist.y * h)
            )

            if min(
                left_shoulder.visibility,
                left_elbow.visibility,
                left_wrist.visibility
            ) >= 0.5:

                arm_angle = calculate_angle(
                    shoulder_point,
                    elbow_point,
                    wrist_point
                )

                # 肘の角度を表示
                cv2.putText(
                    frame,
                    f"{arm_angle:.0f} deg",
                    (elbow_point[0] + 15,
                     elbow_point[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # 手首の軌跡を記録
                wrist_history.append(wrist_point)

                # 腕上げ回数
                if left_wrist.y < left_shoulder.y and not arm_up:
                    arm_up = True

                elif left_wrist.y > left_shoulder.y and arm_up:
                    arm_raise_count += 1
                    arm_up = False

            else:
                wrist_history.clear()

        else:
            wrist_history.clear()

        # ------------------------------------------
        # 手首の軌跡描画
        # ------------------------------------------

        draw_wrist_trajectory(frame)

        # ------------------------------------------
        # Hands解析
        # ------------------------------------------

        hand_count = 0

        if hand_results.hand_landmarks:

            hand_count = len(
                hand_results.hand_landmarks
            )

            for hand_landmarks in hand_results.hand_landmarks:

                draw_hand_skeleton(
                    frame,
                    hand_landmarks
                )

        # ------------------------------------------
        # Face解析
        # ------------------------------------------

        face_count = 0

        if face_results.face_landmarks:

            face_count = len(
                face_results.face_landmarks
            )

            for face_landmarks in face_results.face_landmarks:

                draw_face_skeleton(
                    frame,
                    face_landmarks
                )

        # ------------------------------------------
        # 情報表示パネル
        # ------------------------------------------

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (10, 10),
            (360, 340),
            (20, 20, 20),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.65,
            frame,
            0.35,
            0,
            frame
        )

        info = [
            "MOTION ANALYSIS SYSTEM",
            f"Pose: {'Detected' if pose_results.pose_landmarks else 'Not Detected'}",
            f"Hands: {hand_count}",
            f"Face: {face_count}",
            f"Posture Score: {posture_score}/100",
            f"Shoulder: {shoulder_status}",
            f"Neck: {neck_status}",
            f"Left Elbow: {arm_angle:.1f} deg",
            f"Arm Raise Count: {arm_raise_count}",
            f"Wrist Trajectory: {len(wrist_history)}"
        ]

        for i, text in enumerate(info):

            cv2.putText(
                frame,
                text,
                (25, 40 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        # ------------------------------------------
        # 画面表示
        # ------------------------------------------

        cv2.imshow(
            "OpenPose Style Motion Analysis",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


except KeyboardInterrupt:

    print("Program interrupted.")

finally:

    cap.release()

    pose.close()
    hands.close()
    face.close()

    cv2.destroyAllWindows()
