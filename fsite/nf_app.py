import cv2
import numpy as np
import base64
import mediapipe as mp

import json
import traceback
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "pipe" / "hand_landmarker.task"


# ======================================
# 設定
# ======================================

# ArUcoマーカーの1辺の長さ（cm）
MARKER_REAL_SIZE_CM = 3.0

# マーカーの最小サイズ（ピクセル）
MIN_MARKER_SIZE_PX = 40

# 画像のぼやけ判定
# ※ 仮の閾値。実験画像で調整する
MIN_SHARPNESS = 35.0

# 手の特徴点と画像端の最低余白
HAND_EDGE_MARGIN = 0.025


# ======================================
# MediaPipe
# ======================================

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


# ======================================
# 計測できない画像のエラー処理
# ======================================

def reject_image(message, error_code):

    return {
        "status": "rejected",
        "error": message,
        "error_code": error_code
    }, 400


# ======================================
# 画像解析API
# ======================================

def analyze_image(file_data):

    # --------------------------------------
    # 1. 画像ファイルの確認
    # --------------------------------------

    if file_data is None:

        return reject_image(
            "画像が送信されていません。撮影するか画像を選択してください。",
            "missing_file"
        )

    file_bytes = np.frombuffer(
        file_data,
        np.uint8
    )

    if not file_data:
        return reject_image("画像ファイルが空です。", "invalid_image")

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return reject_image(
            "画像を読み込めませんでした。JPEGまたはPNG画像を選択してください。",
            "invalid_image"
        )


    # --------------------------------------
    # 2. 画像の準備
    # --------------------------------------

    result = image.copy()

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    h, w, _ = image.shape


    # --------------------------------------
    # 3. ぼやけ判定
    # --------------------------------------

    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    if sharpness < MIN_SHARPNESS:

        return reject_image(
            "画像がぼやけています。明るい場所でピントを合わせて撮影してください。",
            "blurry_image"
        )


    # ======================================
    # 4. ArUcoマーカーの検出
    # ======================================

    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50
    )

    parameters = cv2.aruco.DetectorParameters()

    try:

        detector = cv2.aruco.ArucoDetector(
            dictionary,
            parameters
        )

        corners, ids, rejected = detector.detectMarkers(
            image
        )

    except AttributeError:

        corners, ids, rejected = cv2.aruco.detectMarkers(
            image,
            dictionary,
            parameters=parameters
        )


    # --------------------------------------
    # 5. マーカー未検出
    # --------------------------------------

    if ids is None or len(ids) == 0:

        return reject_image(
            "ArUcoマーカーが検出できませんでした。3cmのマーカー全体を手と一緒に写してください。",
            "marker_not_found"
        )


    # --------------------------------------
    # 6. マーカーの大きさ
    # --------------------------------------

    marker_corners = corners[0][0]

    side_lengths = []

    for i in range(4):

        side = np.linalg.norm(
            marker_corners[i] -
            marker_corners[(i + 1) % 4]
        )

        side_lengths.append(side)

    marker_pixel_width = float(
        np.mean(side_lengths)
    )


    if marker_pixel_width < MIN_MARKER_SIZE_PX:

        return reject_image(
            "ArUcoマーカーが小さすぎます。マーカーと手が画像内に収まる範囲でもう少し近づいて撮影してください。",
            "marker_too_small"
        )


    # --------------------------------------
    # 7. マーカーの歪み
    # --------------------------------------

    min_side = min(side_lengths)

    max_side = max(side_lengths)

    if max_side <= 0:

        return reject_image(
            "ArUcoマーカーの大きさを正しく測定できませんでした。",
            "invalid_marker"
        )

    if min_side / max_side < 0.7:

        return reject_image(
            "ArUcoマーカーが大きく歪んでいます。スマホを手とマーカーの真上に構えて撮影してください。",
            "marker_distorted"
        )


    # --------------------------------------
    # 8. cm換算
    # --------------------------------------

    CM_PER_PIXEL = (
        MARKER_REAL_SIZE_CM /
        marker_pixel_width
    )

    cv2.aruco.drawDetectedMarkers(
        result,
        corners,
        ids
    )


    # ======================================
    # 9. MediaPipeで手を検出
    # ======================================

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
        ai_results = hands.detect(mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb),
        ))

        # --------------------------------------
        # 10. 手が検出できない場合
        # --------------------------------------

        if not ai_results.hand_landmarks:

            return reject_image(
                "手を検出できませんでした。手のひらを開き、指先から手首まで画像内に写してください。",
                "hand_not_found"
            )


        hand_landmarks = (
            ai_results.hand_landmarks[0]
        )


        # --------------------------------------
        # 11. 手が画像端に近すぎる場合
        # --------------------------------------

        for lm in hand_landmarks:

            if (
                lm.x < HAND_EDGE_MARGIN
                or lm.x > 1 - HAND_EDGE_MARGIN
                or lm.y < HAND_EDGE_MARGIN
                or lm.y > 1 - HAND_EDGE_MARGIN
            ):

                return reject_image(
                    "手が画像の端に近すぎます。指先から手首まで余白を確保して撮影してください。",
                    "hand_near_edge"
                )


        # ======================================
        # 12. 骨格の描画
        # ======================================

        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(result, points[start], points[end], (0, 0, 255), 2)
        for point in points:
            cv2.circle(result, point, 4, (0, 255, 0), -1)

        # ======================================
        # 13. 特徴点の座標取得
        # ======================================

        def get_pt(landmark_id):

            lm = hand_landmarks[
                landmark_id
            ]

            return np.array([
                int(lm.x * w),
                int(lm.y * h)
            ])


        wrist = get_pt(
            0
        )

        middle_mcp = get_pt(
            9
        )

        middle_tip = get_pt(
            12
        )

        thumb_mcp = get_pt(
            2
        )

        pinky_mcp = get_pt(
            17
        )


        # ======================================
        # 14. A・B・Cの計測
        # ======================================

        # A：中指の長さ
        A_px = abs(
            middle_mcp[1] -
            middle_tip[1]
        )

        # B：手のひらの長さ
        B_px = abs(
            wrist[1] -
            middle_mcp[1]
        )

        # C：手の横幅
        C_px = abs(
            thumb_mcp[0] -
            pinky_mcp[0]
        )


        # --------------------------------------
        # 15. cmに変換
        # --------------------------------------

        A_cm = A_px * CM_PER_PIXEL

        B_cm = B_px * CM_PER_PIXEL

        C_cm = C_px * CM_PER_PIXEL


        # ======================================
        # 16. 計測線の描画
        # ======================================

        a_start = (
            middle_mcp[0],
            middle_mcp[1]
        )

        a_end = (
            middle_mcp[0],
            middle_tip[1]
        )

        b_start = (
            middle_mcp[0],
            middle_mcp[1]
        )

        b_end = (
            middle_mcp[0],
            wrist[1]
        )

        c_y = int(
            (
                thumb_mcp[1] +
                pinky_mcp[1]
            ) / 2
        )

        c_start = (
            thumb_mcp[0],
            c_y
        )

        c_end = (
            pinky_mcp[0],
            c_y
        )


        # ======================================
        # 17. 矢印の描画
        # ======================================

        cv2.arrowedLine(
            result,
            a_start,
            a_end,
            (255, 0, 255),
            2,
            tipLength=0.05
        )

        cv2.arrowedLine(
            result,
            b_start,
            b_end,
            (255, 255, 0),
            2,
            tipLength=0.05
        )

        cv2.arrowedLine(
            result,
            c_start,
            c_end,
            (0, 255, 255),
            2,
            tipLength=0.05
        )


        # ======================================
        # 18. 数値の描画
        # ======================================

        cv2.putText(
            result,
            f"A: {A_cm:.2f}cm",
            (a_end[0] - 80, a_end[1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2
        )

        cv2.putText(
            result,
            f"B: {B_cm:.2f}cm",
            (b_start[0] + 15, b_start[1] + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            result,
            f"C: {C_cm:.2f}cm",
            (c_start[0] + 20, c_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )


    # ======================================
    # 19. 結果画像をBase64に変換
    # ======================================

    success, buffer = cv2.imencode(
        ".jpg",
        result
    )

    if not success:

        return reject_image(
            "解析結果画像を作成できませんでした。",
            "encoding_failed"
        )

    img_base64 = base64.b64encode(
        buffer
    ).decode("utf-8")


    # ======================================
    # 20. 結果を返す
    # ======================================

    return {

        "status": "success",

        "A_area_cm2": round(
            float(A_cm), 2
        ),

        "B_width_cm": round(
            float(B_cm), 2
        ),

        "C_grip_cm": round(
            float(C_cm), 2
        ),

        "processed_image_base64":
            f"data:image/jpeg;base64,{img_base64}"

    }, 200


# ======================================
# サーバー起動
# ======================================

class AnalysisHandler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json({})

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (BASE_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_json({"error": "ページが見つかりません。"}, 404)

    def do_POST(self):
        if self.path != "/analyze":
            self.send_json({"error": "APIが見つかりません。"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 20 * 1024 * 1024:
                self.send_json({"error": "画像は20MB以下にしてください。"}, 413)
                return
        except ValueError:
            self.send_json({"error": "リクエストのサイズが不正です。"}, 400)
            return
        content_type = self.headers.get("Content-Type", "")
        body = self.rfile.read(length)
        message = BytesParser(policy=default).parsebytes(
            ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode()
            + body
        )
        file_data = None
        if message.is_multipart():
            for part in message.iter_parts():
                if part.get_param("name", header="content-disposition") == "file":
                    file_data = part.get_payload(decode=True)
                    break
        try:
            payload, status = analyze_image(file_data)
        except Exception:
            traceback.print_exc()
            payload, status = {"status": "error", "error": "画像解析中にエラーが発生しました。サーバーのログを確認してください。"}, 500
        self.send_json(payload, status)


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"手の検出モデルが見つかりません: {MODEL_PATH}")
    with HTTPServer(("0.0.0.0", 5001), AnalysisHandler) as server:
        print("サーバーを起動しました！ http://127.0.0.1:5001", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nサーバーを停止しました。")
