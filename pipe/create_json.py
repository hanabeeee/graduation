
import cv2
import os
import json
import mediapipe as mp
from pathlib import Path

print("MediaPipe Version:", mp.__version__)
print("MediaPipe Path:", mp.__file__)

# ===== 設定 =====
VIDEO_PATH = r"/Users/hanabi/study/ゼミ/自学習/media/1_3.mp4"
OUTPUT_DIR = r"/Users/hanabi/study/ゼミ/自学習/pipe/json.output"

# Hand Landmarkerのモデルファイル
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== MediaPipe Tasks API =====
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
RunningMode = mp.tasks.vision.RunningMode  # ← 追加

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# ===== 動画読み込み =====
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(
        f"動画を開けません: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    cap.release()
    raise RuntimeError("動画のFPSを取得できません")

all_frames = []
frame_idx = 0

# ===== 手の特徴点を検出 =====
try:
    with HandLandmarker.create_from_options(options) as hands:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            print(f"Processing frame {frame_idx}")

            # BGR → RGB
            image_rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            # MediaPipe Imageへ変換
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=image_rgb
            )

            # フレームの時刻（ミリ秒）
            timestamp_ms = round(
                frame_idx * 1000 / fps
            )

            # 手の検出
            results = hands.detect_for_video(
                mp_image,
                timestamp_ms
            )

            landmarks_list = []

            if results.hand_landmarks:

                for hand_landmarks in results.hand_landmarks:

                    for lm in hand_landmarks:
                        # x, yのみ保存
                        landmarks_list.append([
                            lm.x,
                            lm.y
                        ])

            # 全フレームを保存
            all_frames.append({
                "landmarks": landmarks_list
            })

            frame_idx += 1

finally:
    cap.release()

print(f"Total frames: {len(all_frames)}")

# ===== JSON出力 =====
video_name = os.path.splitext(
    os.path.basename(VIDEO_PATH)
)[0]

output_path = os.path.join(
    OUTPUT_DIR,
    f"{video_name}.json"
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        all_frames,
        f,
        ensure_ascii=False
    )

print(f"Saved to {output_path}")
print("JSON export completed")
