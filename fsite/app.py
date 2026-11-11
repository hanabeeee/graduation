import cv2
import numpy as np
import base64
import mediapipe as mp

from flask import Flask, request, jsonify
from flask_cors import CORS


app = Flask(__name__)

CORS(app)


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

mp_hands = mp.solutions.hands

mp_drawing = mp.solutions.drawing_utils


# ======================================
# 計測できない画像のエラー処理
# ======================================

def reject_image(message, error_code):

    return jsonify({
        "status": "rejected",
        "error": message,
        "error_code": error_code
    }), 400


# ======================================
# 画像解析API
# ======================================

@app.route("/analyze", methods=["POST"])
def analyze_image():

    # --------------------------------------
    # 1. 画像ファイルの確認
    # --------------------------------------

    if "file" not in request.files:

        return reject_image(
            "画像が送信されていません。撮影するか画像を選択してください。",
            "missing_file"
        )

    file = request.files["file"]

    file_bytes = np.frombuffer(
        file.read(),
        np.uint8
    )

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

    with mp_hands.Hands(

        static_image_mode=True,

        max_num_hands=1,

        min_detection_confidence=0.5

    ) as hands:

        ai_results = hands.process(
            image_rgb
        )


        # --------------------------------------
        # 10. 手が検出できない場合
        # --------------------------------------

        if not ai_results.multi_hand_landmarks:

            return reject_image(
                "手を検出できませんでした。手のひらを開き、指先から手首まで画像内に写してください。",
                "hand_not_found"
            )


        hand_landmarks = (
            ai_results.multi_hand_landmarks[0]
        )


        # --------------------------------------
        # 11. 手が画像端に近すぎる場合
        # --------------------------------------

        for lm in hand_landmarks.landmark:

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

        mp_drawing.draw_landmarks(

            result,

            hand_landmarks,

            mp_hands.HAND_CONNECTIONS,

            mp_drawing.DrawingSpec(
                color=(0, 255, 0),
                thickness=2,
                circle_radius=4
            ),

            mp_drawing.DrawingSpec(
                color=(0, 0, 255),
                thickness=2
            )

        )


        # ======================================
        # 13. 特徴点の座標取得
        # ======================================

        def get_pt(landmark_id):

            lm = hand_landmarks.landmark[
                landmark_id
            ]

            return np.array([
                int(lm.x * w),
                int(lm.y * h)
            ])


        wrist = get_pt(
            mp_hands.HandLandmark.WRIST
        )

        middle_mcp = get_pt(
            mp_hands.HandLandmark.MIDDLE_FINGER_MCP
        )

        middle_tip = get_pt(
            mp_hands.HandLandmark.MIDDLE_FINGER_TIP
        )

        thumb_mcp = get_pt(
            mp_hands.HandLandmark.THUMB_MCP
        )

        pinky_mcp = get_pt(
            mp_hands.HandLandmark.PINKY_MCP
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

    return jsonify({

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

    })


# ======================================
# Flask起動
# ======================================

if __name__ == "__main__":

    print(
        "サーバーを起動しました！"
    )

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True
    )