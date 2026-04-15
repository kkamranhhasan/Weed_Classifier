"""Weed classifier API — SSL bootstrap runs via ssl_bootstrap before inference imports."""
from __future__ import annotations

import ssl_bootstrap  # noqa: F401

import json
import os
import socket
import ssl
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, abort, jsonify, request, send_from_directory
from flask_cors import CORS

from inference import is_model_loaded, load_model, predict_image

_ai_pool = ThreadPoolExecutor(max_workers=2)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
UPLOAD_DIR = ROOT / "backend" / "static" / "uploads"
FRONTEND_DIR = ROOT / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
CORS(app)

try:
    load_model()
except Exception as e:
    print(f"Warning: model not loaded: {e}")


_AI_TIMEOUT_SECONDS = 20
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_MAX_RETRIES = 3


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_ssl_ctx = _build_ssl_context()


def _gemini_rest_call(model: str, prompt: str, api_key: str) -> str | None:
    """Call the Gemini REST API directly with retry on 429 rate-limit."""
    import time

    url = f"{_GEMINI_API_BASE}/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
    }).encode("utf-8")

    for attempt in range(_MAX_RETRIES):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_AI_TIMEOUT_SECONDS, context=_ssl_ctx) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            candidates = body.get("candidates", [])
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            return parts[0].get("text", "").strip() if parts else None
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            if e.code == 429:
                retry_secs = _parse_retry_delay(error_body, fallback=5 * (attempt + 1))
                print(f"[AI] 429 on {model}, retrying in {retry_secs}s (attempt {attempt + 1})")
                time.sleep(retry_secs)
                continue
            raise RuntimeError(f"HTTP {e.code}: {error_body[:200]}")
    return None


def _parse_retry_delay(body: str, fallback: float = 5.0) -> float:
    """Extract retryDelay from the 429 error JSON, or use fallback."""
    try:
        data = json.loads(body)
        for detail in data.get("error", {}).get("details", []):
            delay_str = detail.get("retryDelay", "")
            if delay_str:
                return float(delay_str.rstrip("s")) + 1
    except Exception:
        pass
    return fallback


def _ai_species_info_inner(weed_class: str) -> tuple[str | None, str | None]:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None, "API key not configured."

    preferred = os.environ.get("GEMINI_MODEL", "").strip()
    models = [preferred] if preferred else []
    models.extend([
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ])

    prompt = (
        f"'{weed_class}' নামের জলজ বা স্থলজ আগাছা প্রজাতি সম্পর্কে বাংলায় সংক্ষেপে বর্ণনা দাও। "
        "এর প্রচলিত নাম, সাধারণ আবাসস্থল, এবং কৃষি বা বাস্তুতন্ত্রের জন্য কেন ক্ষতিকর হতে পারে তা উল্লেখ করো। "
        "৩-৫টি সংক্ষিপ্ত বুলেট পয়েন্টে লেখো। তথ্যভিত্তিক হও; নিশ্চিত না হলে সেটা বলো।"
    )

    last_err = None
    for model in models:
        if not model:
            continue
        try:
            text = _gemini_rest_call(model, prompt, key)
            if text:
                return text, None
        except Exception as e:
            last_err = e
            print(f"[AI] {model} failed: {e}")
            continue
    return None, str(last_err) if last_err else "No response."


def _ai_species_info(weed_class: str) -> tuple[str | None, str | None]:
    try:
        future = _ai_pool.submit(_ai_species_info_inner, weed_class)
        return future.result(timeout=90)
    except FuturesTimeout:
        return None, "Request timed out."
    except Exception as e:
        return None, str(e)


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/styles.css")
def styles():
    return send_from_directory(FRONTEND_DIR, "styles.css")


@app.route("/background.jpeg")
def background():
    return send_from_directory(FRONTEND_DIR, "background.jpeg")


@app.route("/app.js")
def app_js():
    return send_from_directory(FRONTEND_DIR, "app.js")


@app.route("/history")
def history_page():
    return send_from_directory(FRONTEND_DIR, "history.html")


@app.route("/history.js")
def history_js():
    return send_from_directory(FRONTEND_DIR, "history.js")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/model")
def model_info():
    return jsonify(
        {
            "loaded": is_model_loaded(),
            "message": "Ready" if is_model_loaded() else "Classification engine unavailable.",
        }
    )


@app.route("/api/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file (field name: image)"}), 400
    f = request.files["image"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
        ext = ".jpg"
    name = f"{uuid.uuid4().hex}{ext}"
    path = UPLOAD_DIR / name
    f.save(str(path))
    return jsonify({"filename": name, "url": f"/static/uploads/{name}"})


_WEED_CONFIDENCE_THRESHOLD = 0.40


@app.route("/api/classify", methods=["POST"])
def classify():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        return jsonify({"error": "Invalid or missing filename"}), 400
    path = UPLOAD_DIR / filename
    if not path.is_file():
        return jsonify({"error": "File not found. Upload an image first."}), 404
    try:
        pred = predict_image(str(path))
    except FileNotFoundError:
        return jsonify({"error": "Classification engine is not available. Please try again later."}), 503
    except Exception:
        return jsonify({"error": "Classification failed. Please try again."}), 500

    if pred["confidence"] < _WEED_CONFIDENCE_THRESHOLD:
        return jsonify({"is_weed": False})

    return jsonify(
        {
            "is_weed": True,
            "predicted_class": pred["predicted_class"],
            "confidence": pred["confidence"],
        }
    )


@app.route("/api/description", methods=["POST"])
def description():
    data = request.get_json(silent=True) or {}
    weed_class = (data.get("weed_class") or "").strip()
    if not weed_class:
        return jsonify({"error": "Missing weed_class"}), 400
    info_text, _ = _ai_species_info(weed_class)
    if not info_text:
        return jsonify({"error": "বিবরণ পাওয়া যায়নি। অনুগ্রহ করে আবার চেষ্টা করুন।"}), 502
    return jsonify({"description": info_text})


@app.route("/static/uploads/<path:name>")
def serve_upload(name):
    if name != Path(name).name:
        abort(404)
    return send_from_directory(UPLOAD_DIR, name)


def _choose_port() -> int:
    if os.environ.get("PORT"):
        return int(os.environ["PORT"])
    for candidate in (5000, 5001, 5002, 8080):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", candidate))
                return candidate
            except OSError:
                continue
    return 5000


if __name__ == "__main__":
    port = _choose_port()
    print(f"\n  → Open http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
