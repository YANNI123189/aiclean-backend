from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import cv2
import io
import os

app = Flask(__name__)
CORS(app)


def read_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def detect_watermark(img):
    """自动检测水印区域"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # 低饱和度 + 高亮度 = 白色/灰色水印
    bright_wm = ((sat < 40) & (val > 180)).astype(np.uint8) * 255

    # 局部对比度异常
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    diff = cv2.absdiff(gray, blur)
    _, text_mask = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

    # 边缘
    edges = cv2.Canny(gray, 100, 200)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=2)

    combined = cv2.bitwise_or(bright_wm, text_mask)
    combined = cv2.bitwise_or(combined, edges)

    # 闭运算
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close)

    # 过滤合理大小区域
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((h, w), dtype=np.uint8)
    img_area = h * w

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if img_area * 0.001 < area < img_area * 0.15:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / (min(bw, bh) + 1)
            if aspect < 20:
                cv2.drawContours(mask, [cnt], -1, 255, -1)

    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(mask, k_dilate, iterations=2)
    return mask


def inpaint(img, mask):
    """使用 OpenCV 多次迭代修复"""
    # 第一遍：Telea 算法
    result = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    # 第二遍：NS 算法精修
    result = cv2.inpaint(result, mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
    return result


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/detect", methods=["POST"])
def detect_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "需要 image 文件"}), 400
    try:
        img = read_image(request.files["image"].read())
        if img is None:
            return jsonify({"error": "无法读取图片"}), 400
        mask = detect_watermark(img)
        _, buf = cv2.imencode(".png", mask)
        return send_file(io.BytesIO(buf.tobytes()), mimetype="image/png")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auto_inpaint", methods=["POST"])
def auto_inpaint_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "需要 image 文件"}), 400
    try:
        img = read_image(request.files["image"].read())
        if img is None:
            return jsonify({"error": "无法读取图片"}), 400

        auto_mask = detect_watermark(img)

        if "mask" in request.files:
            manual = read_image(request.files["mask"].read())
            if manual is not None:
                mg = manual[:, :, 0] if len(manual.shape) == 3 else manual
                mg = cv2.resize(mg, (auto_mask.shape[1], auto_mask.shape[0]))
                auto_mask = cv2.bitwise_or(auto_mask, mg)

        if np.sum(auto_mask > 128) == 0:
            return jsonify({"error": "未检测到水印区域，请手动涂抹"}), 400

        result = inpaint(img, auto_mask)
        _, buf = cv2.imencode(".png", result)
        return send_file(io.BytesIO(buf.tobytes()), mimetype="image/png")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/inpaint", methods=["POST"])
def inpaint_endpoint():
    if "image" not in request.files or "mask" not in request.files:
        return jsonify({"error": "需要 image 和 mask 文件"}), 400
    try:
        img = read_image(request.files["image"].read())
        mask_img = read_image(request.files["mask"].read())
        if img is None or mask_img is None:
            return jsonify({"error": "无法读取图片"}), 400

        mask = mask_img[:, :, 0] if len(mask_img.shape) == 3 else mask_img
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
        _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)

        result = inpaint(img, mask)
        _, buf = cv2.imencode(".png", result)
        return send_file(io.BytesIO(buf.tobytes()), mimetype="image/png")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
