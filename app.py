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


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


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
