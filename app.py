from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import cv2
import onnxruntime as ort
import io
import os
import urllib.request

app = Flask(__name__)
CORS(app)

MODEL_PATH = "big-lama.onnx"
MODEL_URL = "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.onnx"
session = None


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading LaMa model (~200MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


def get_session():
    global session
    if session is None:
        download_model()
        session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return session


def read_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def detect_watermark(img):
    """自动检测水印区域，返回 mask（白色=水印区域）"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # 低饱和度 + 高亮度 = 可能是白色/灰色水印
    low_sat_mask = saturation < 40
    high_val_mask = value > 180
    bright_wm = (low_sat_mask & high_val_mask).astype(np.uint8) * 255

    # 局部对比度异常检测（半透明文字叠加）
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    diff = cv2.absdiff(gray, blur)
    _, text_mask = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

    # 边缘检测
    edges = cv2.Canny(gray, 100, 200)
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_dilated = cv2.dilate(edges, kernel_edge, iterations=2)

    # 合并
    combined = cv2.bitwise_or(bright_wm, text_mask)
    combined = cv2.bitwise_or(combined, edges_dilated)

    # 闭运算填充文字空隙
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)

    # 过滤：只保留合理大小的区域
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

    # 膨胀覆盖水印边缘
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(mask, kernel_dilate, iterations=2)

    return mask


def inpaint(img, mask):
    sess = get_session()

    h, w = img.shape[:2]
    # LaMa expects 512x512 input
    img_resized = cv2.resize(img, (512, 512))
    mask_resized = cv2.resize(mask, (512, 512))

    # Normalize
    img_input = img_resized.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))  # HWC -> CHW
    img_input = np.expand_dims(img_input, 0)  # Add batch

    mask_input = (mask_resized[:, :, 0] > 128).astype(np.float32)
    mask_input = np.expand_dims(np.expand_dims(mask_input, 0), 0)  # 1x1xHxW

    input_name_img = sess.get_inputs()[0].name
    input_name_mask = sess.get_inputs()[1].name

    result = sess.run(None, {input_name_img: img_input, input_name_mask: mask_input})

    output = result[0][0]  # CHW
    output = np.transpose(output, (1, 2, 0))  # HWC
    output = np.clip(output * 255, 0, 255).astype(np.uint8)

    # Resize back to original
    output = cv2.resize(output, (w, h))

    # Only replace masked area in original image
    mask_full = cv2.resize(mask_resized, (w, h))
    mask_bool = mask_full[:, :, 0] > 128
    result_img = img.copy()
    result_img[mask_bool] = output[mask_bool]

    return result_img

def detect_watermark(img):
    """自动检测水印区域，返回 mask（白色=水印区域）"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 方法1: 检测高亮低饱和度区域（白色/灰色半透明水印）
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # 低饱和度 + 较高亮度 = 可能是水印
    low_sat_mask = saturation < 40
    high_val_mask = value > 180
    bright_wm = (low_sat_mask & high_val_mask).astype(np.uint8) * 255

    # 方法2: 边缘检测找文字轮廓
    edges = cv2.Canny(gray, 100, 200)
    # 膨胀边缘使文字区域连通
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_dilated = cv2.dilate(edges, kernel_edge, iterations=2)

    # 方法3: 检测半透明叠加（与周围区域对比度异常）
    # 用局部标准差检测纹理异常区域
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    diff = cv2.absdiff(gray, blur)
    _, text_mask = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

    # 合并多种检测结果
    combined = cv2.bitwise_or(bright_wm, text_mask)
    combined = cv2.bitwise_or(combined, edges_dilated)

    # 形态学处理：闭运算填充文字内部空隙
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)

    # 去除太小的区域（噪点）和太大的区域（非水印）
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((h, w), dtype=np.uint8)
    img_area = h * w

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 水印通常占图片面积的 0.1% ~ 15%
        if img_area * 0.001 < area < img_area * 0.15:
            # 检查区域的宽高比，水印文字通常是扁长形
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / (min(bw, bh) + 1)
            if aspect < 20:  # 排除极端细长条
                cv2.drawContours(mask, [cnt], -1, 255, -1)

    # 膨胀一点确保完全覆盖水印边缘
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(mask, kernel_dilate, iterations=2)

    return mask



@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/detect", methods=["POST"])
def detect_endpoint():
    """自动检测水印，返回 mask 图片"""
    if "image" not in request.files:
        return jsonify({"error": "需要 image 文件"}), 400

    try:
        img_bytes = request.files["image"].read()
        img = read_image(img_bytes)
        if img is None:
            return jsonify({"error": "无法读取图片"}), 400

        mask = detect_watermark(img)
        _, buffer = cv2.imencode(".png", mask)
        return send_file(
            io.BytesIO(buffer.tobytes()),
            mimetype="image/png",
            download_name="mask.png",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auto_inpaint", methods=["POST"])
def auto_inpaint_endpoint():
    """自动检测水印并修复，可选传入额外 mask 合并"""
    if "image" not in request.files:
        return jsonify({"error": "需要 image 文件"}), 400

    try:
        img_bytes = request.files["image"].read()
        img = read_image(img_bytes)
        if img is None:
            return jsonify({"error": "无法读取图片"}), 400

        # 自动检测水印
        auto_mask = detect_watermark(img)

        # 如果用户也传了手动 mask，合并
        if "mask" in request.files:
            manual_mask_bytes = request.files["mask"].read()
            manual_mask = read_image(manual_mask_bytes)
            if manual_mask is not None:
                manual_gray = manual_mask[:, :, 0] if len(manual_mask.shape) == 3 else manual_mask
                manual_resized = cv2.resize(manual_gray, (auto_mask.shape[1], auto_mask.shape[0]))
                auto_mask = cv2.bitwise_or(auto_mask, manual_resized)

        # 转为3通道给 inpaint 用
        mask_3ch = cv2.cvtColor(auto_mask, cv2.COLOR_GRAY2BGR)

        if np.sum(auto_mask > 128) == 0:
            return jsonify({"error": "未检测到水印区域，请手动涂抹"}), 400

        result = inpaint(img, mask_3ch)

        _, buffer = cv2.imencode(".png", result)
        return send_file(
            io.BytesIO(buffer.tobytes()),
            mimetype="image/png",
            download_name="result.png",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/inpaint", methods=["POST"])
def inpaint_endpoint():
    if "image" not in request.files or "mask" not in request.files:
        return jsonify({"error": "需要 image 和 mask 两个文件"}), 400

    try:
        img_bytes = request.files["image"].read()
        mask_bytes = request.files["mask"].read()

        img = read_image(img_bytes)
        mask = read_image(mask_bytes)

        if img is None or mask is None:
            return jsonify({"error": "无法读取图片"}), 400

        result = inpaint(img, mask)

        _, buffer = cv2.imencode(".png", result)
        return send_file(
            io.BytesIO(buffer.tobytes()),
            mimetype="image/png",
            download_name="result.png",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # Pre-load model
    get_session()
    app.run(host="0.0.0.0", port=port)
