"""
PawPrint AI Backend Application Server.

Flask REST API providing animal footprint species classification,
age group estimation, wildness/risk assessment, and scan history logging.
"""

import sys
import os
import json
import numpy as np
import logging
import logging.handlers
from datetime import datetime
from functools import wraps

# Path fix to allow imports relative to project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from PIL import Image

from backend.utils.preprocess import preprocess_image, preprocess_image_tta
from backend.utils.age_features import extract_footprint_area
from backend.utils.age_estimation import estimate_age_group
from backend.utils.severity import estimate_severity
from backend.utils.visualize import generate_debug_overlay
from backend.utils.footprint_validator import validate_footprint_image
from backend.database import init_db, save_scan, get_recent_scans


def setup_logging(config: dict) -> logging.Logger:
    """Configure application logger with rotating file and console handlers."""
    logger = logging.getLogger("PawPrintAI")
    logger.setLevel(config['logging']['level'])
    
    log_file = config['logging']['log_file']
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB limit
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(config['logging']['format'])
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def load_config(config_path: str = "app_config.json") -> dict:
    """Load application runtime configuration from JSON file."""
    try:
        config_full_path = os.path.join(BASE_DIR, config_path)
        with open(config_full_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        raise
    except json.JSONDecodeError as e:
        print(f"Invalid JSON format in config file: {e}")
        raise


try:
    config = load_config()
except Exception as e:
    print(f"Failed to initialize application configuration: {e}")
    sys.exit(1)

logger = setup_logging(config)
logger.info("PawPrintAI Backend Initializing...")

# Initialize Flask application
app = Flask(__name__, static_folder=None)

# Initialize Database Schema
try:
    init_db()
    logger.info("Database initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize database: {e}")

# CORS Configuration
if config['security']['enable_cors']:
    CORS(app)
    logger.info("CORS policy enabled")

# Rate Limiter Setup
_rate_limit = (
    f"{config['security']['rate_limit_requests']} per "
    f"{config['security']['rate_limit_window_seconds']} seconds"
)
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    storage_uri="memory://",
)
logger.info(f"Rate limiting configured on /predict: {_rate_limit}")


@app.after_request
def set_security_headers(response):
    """Apply security headers to all HTTP responses."""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "script-src 'self' 'unsafe-inline'"
    )
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    return response


# Application payload parameters
app.config['MAX_CONTENT_LENGTH'] = config['security']['max_content_length_mb'] * 1024 * 1024

MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOAD_FOLDER = os.path.join(BASE_DIR, config['upload']['upload_folder'])
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")

KERAS_MODEL_PATH = os.path.join(BASE_DIR, config['model']['keras_model_path'])
H5_MODEL_PATH = os.path.join(BASE_DIR, config['model']['h5_model_path'])
CLASS_INDEX_PATH = os.path.join(BASE_DIR, config['model']['class_indices_path'])

ALLOWED_EXTENSIONS = set(config['upload']['allowed_extensions'])
MAX_FILE_SIZE = config['upload']['max_file_size_mb'] * 1024 * 1024

# Inference calibration (see backend/app_config.json → "inference").
# Defaults are tuned on the held-out test split: ~96% of images are classified,
# of which ~73% are correct; the remaining low-information cases return "Unknown".
INFERENCE_CFG = config.get('inference', {})
USE_TTA = bool(INFERENCE_CFG.get('tta', True))
TEMPERATURE = float(INFERENCE_CFG.get('temperature', 1.0))
_GATE = INFERENCE_CFG.get('confidence_gate', {})
GATE_ENABLED = bool(_GATE.get('enabled', True))
MIN_CONFIDENCE = float(_GATE.get('min_confidence', 25.0))
MAX_ENTROPY = float(_GATE.get('max_entropy', 2.2))
MIN_TOP2_GAP = float(_GATE.get('min_top2_gap', 3.0))

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Trained Model Architecture
model = None
IDX_TO_CLASS = None
MODEL_CLASS_COUNT = None

try:
    if os.path.exists(KERAS_MODEL_PATH):
        model = load_model(KERAS_MODEL_PATH)
        logger.info(f"Loaded Keras model artifact from {KERAS_MODEL_PATH}")
    elif os.path.exists(H5_MODEL_PATH):
        model = load_model(H5_MODEL_PATH)
        logger.info(f"Loaded H5 model artifact from {H5_MODEL_PATH}")
    else:
        logger.error("No trained model file found (footprint_cnn_final.keras or footprint_cnn.h5)")
    
    if model:
        # Verify model output dimension matches expected class count
        model_output_dim = model.output_shape[-1] if model.output_shape else None
        MODEL_CLASS_COUNT = model_output_dim
        logger.info(f"Model loaded successfully (output dim: {model_output_dim})")
except Exception as e:
    import traceback
    logger.error(f"Model initialization failed: {type(e).__name__}: {e}")
    logger.error(traceback.format_exc())
    sys.exit(1)

# Load Class Index Mappings
try:
    if os.path.exists(CLASS_INDEX_PATH):
        with open(CLASS_INDEX_PATH, "r") as f:
            class_indices = json.load(f)
        IDX_TO_CLASS = {int(v): k for k, v in class_indices.items()}
        logger.info(f"Class mapping loaded: {IDX_TO_CLASS}")
        
        # Verify class_indices.json matches model output dimension
        if MODEL_CLASS_COUNT is not None:
            loaded_class_count = len(IDX_TO_CLASS)
            if loaded_class_count != MODEL_CLASS_COUNT:
                logger.warning(
                    f"Class count mismatch: model outputs {MODEL_CLASS_COUNT} classes, "
                    f"but class_indices.json has {loaded_class_count} entries. "
                    f"Prediction results may be incorrect."
                )
    else:
        logger.warning(f"Class indices file not found at {CLASS_INDEX_PATH}")
except Exception as e:
    logger.error(f"Failed to load class index file: {e}")
    sys.exit(1)


@app.route("/health", methods=["GET"])
def health_check():
    """Health status monitoring endpoint."""
    try:
        model_ready = model is not None and IDX_TO_CLASS is not None
        class_count = len(IDX_TO_CLASS) if IDX_TO_CLASS else 0
        
        # Check for class count mismatch
        mismatch_warning = None
        if model_ready and MODEL_CLASS_COUNT is not None and class_count != MODEL_CLASS_COUNT:
            mismatch_warning = (
                f"Model output dimension ({MODEL_CLASS_COUNT}) differs from "
                f"class_indices.json entries ({class_count}). "
                f"Retrain to align model and class mapping."
            )
            logger.warning(f"Health check: {mismatch_warning}")
        elif not model_ready:
            logger.warning("Health check: Model or class mapping not loaded")
        
        status = "healthy" if model_ready and not mismatch_warning else "degraded"
        message = "API service operational" if model_ready else "Model resource unavailable"
        if mismatch_warning:
            message = mismatch_warning
        
        return jsonify({
            "status": status,
            "message": message,
            "model_loaded": model_ready,
            "model_output_dim": MODEL_CLASS_COUNT,
            "classes": class_count,
            "timestamp": datetime.now().isoformat(),
            "version": config['api']['version'],
            "disclaimer": config['api']['disclaimer'],
        }), 200
    except Exception as e:
        logger.error(f"Health check execution failed: {e}")
        return jsonify({
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route("/", defaults={"path": "index.html"})
@app.route("/<path:path>")
def serve_frontend(path):
    """Serve static web assets for single-page frontend interface."""
    return send_from_directory(FRONTEND_DIR, path)


def allowed_file(filename: str) -> bool:
    """Verify whether file extension is allowed."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_image_file(file_path: str) -> bool:
    """Validate image format and integrity using PIL Image.verify()."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception as e:
        logger.warning(f"Image verification failed: {e}")
        return False


def validate_request(file) -> tuple[bool, str]:
    """Validate incoming upload file metadata."""
    if file.filename == "":
        return False, "Filename cannot be empty"
    
    if not allowed_file(file.filename):
        return False, f"Unsupported file type. Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}"
    
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    
    if file_size > MAX_FILE_SIZE:
        return False, f"File size exceeds limit of {config['upload']['max_file_size_mb']} MB"
    
    return True, "Valid request"


@app.route("/predict", methods=["POST"])
@limiter.limit(_rate_limit)
def predict():
    """
    Main prediction endpoint.
    Accepts footprint image upload and returns species classification,
    confidence score, age group, wildness rating, and human risk level.
    """
    file_path = None
    request_id = datetime.now().isoformat()

    try:
        logger.info(f"[{request_id}] Prediction request received")
        
        if model is None or IDX_TO_CLASS is None:
            logger.error(f"[{request_id}] Model resource not loaded")
            return jsonify({"error": "Model not loaded. Service unavailable"}), 503
        
        # Verify model output dimension matches class mapping
        if MODEL_CLASS_COUNT is not None and len(IDX_TO_CLASS) != MODEL_CLASS_COUNT:
            logger.error(f"[{request_id}] Class count mismatch: model outputs {MODEL_CLASS_COUNT} classes, class_indices.json has {len(IDX_TO_CLASS)}")
            return jsonify({
                "error": "Model configuration mismatch",
                "message": f"Model output dimension ({MODEL_CLASS_COUNT}) does not match class mapping ({len(IDX_TO_CLASS)}). Please retrain.",
                "model_output_dim": MODEL_CLASS_COUNT,
                "class_mapping_count": len(IDX_TO_CLASS)
            }), 503
        
        if "file" not in request.files:
            logger.warning(f"[{request_id}] Missing file payload in request")
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        
        is_valid, message = validate_request(file)
        if not is_valid:
            logger.warning(f"[{request_id}] Request validation failed: {message}")
            return jsonify({"error": message}), 400

        filename = secure_filename(file.filename or "")
        if not filename:
            logger.warning(f"[{request_id}] Invalid filename after sanitization")
            return jsonify({"error": "Invalid filename"}), 400
        
        file_path = os.path.join(UPLOAD_FOLDER, f"{request_id.replace(':', '-')}_{filename}")
        file.save(file_path)

        if not validate_image_file(file_path):
            logger.error(f"[{request_id}] Uploaded file failed image verification")
            return jsonify({"error": "Invalid or corrupted image file"}), 400

        # Zero-Shot Footprint Image Validation Pre-Filter (enabled via config)
        if config.get('api', {}).get('validation', {}).get('footprint', {}).get('enabled', True):
            is_footprint, val_reason, val_conf = validate_footprint_image(file_path)
            if not is_footprint:
                logger.warning(f"[{request_id}] Non-footprint image rejected: {val_reason}")
                return jsonify({
                    "error": "Invalid Image",
                    "message": val_reason
                }), 400
        # If validator disabled, skip and continue processing

        # Preprocessing with optional Test-Time Augmentation (TTA)
        try:
            tta_batch = preprocess_image_tta(file_path) if USE_TTA else None
            if tta_batch is not None:
                tta_preds = model.predict(tta_batch, verbose=0)
                preds = np.mean(tta_preds, axis=0, keepdims=True)
            else:
                image = preprocess_image(file_path)
                if image is None:
                    return jsonify({"error": "Image preprocessing failed"}), 400
                preds = model.predict(image, verbose=0)
        except Exception as e:
            logger.error(f"[{request_id}] Model prediction step failed: {e}")
            return jsonify({"error": "Image processing error"}), 500

        # Output Calibration and Filtering
        try:
            raw_probs = preds[0]

            # Temperature scaling (1.0 = leave probabilities unchanged)
            logits = np.log(raw_probs + 1e-9) / TEMPERATURE
            probs = np.exp(logits) / np.sum(np.exp(logits))

            idx = int(np.argmax(probs))
            confidence = round(float(np.max(probs)) * 100, 2)
            predicted_class = IDX_TO_CLASS.get(idx, "Unknown")

            # Prediction entropy calculation
            eps = 1e-9
            entropy = float(-np.sum(probs * np.log(probs + eps)))
            high_entropy = entropy > MAX_ENTROPY

            # Top-2 probability gap test
            sorted_probs = np.sort(probs)[::-1]
            top2_gap = float(sorted_probs[0] - sorted_probs[1]) * 100
            low_gap = top2_gap < MIN_TOP2_GAP

            # Decision criteria
            if GATE_ENABLED and (confidence < MIN_CONFIDENCE or high_entropy or low_gap):
                animal_name = "Unknown"
                logger.warning(
                    f"[{request_id}] Prediction classified as Unknown — "
                    f"class={predicted_class}, confidence={confidence}%, "
                    f"entropy={entropy:.2f}, top2_gap={top2_gap:.1f}%"
                )
            else:
                animal_name = predicted_class
                logger.info(f"[{request_id}] Prediction successful: {animal_name} ({confidence}%)")

        except Exception as e:
            logger.error(f"[{request_id}] Post-prediction filtering failed: {e}")
            return jsonify({"error": "Model prediction failed"}), 500

        # Post-Processing (Age, Wildness, Debug Visuals)
        try:
            severity_info = estimate_severity(animal_name)
            footprint_area = extract_footprint_area(file_path)
            age_group = estimate_age_group(animal_name, footprint_area)
            debug_image = generate_debug_overlay(file_path)
            
            if not severity_info or not age_group:
                severity_info = severity_info or {"wildness": "Unknown", "human_risk": "Unknown"}
                age_group = age_group or "Unknown"
        except Exception as e:
            logger.error(f"[{request_id}] Post-processing error: {e}")
            severity_info = {"wildness": "Unknown", "human_risk": "Unknown"}
            age_group = "Unknown"
            debug_image = ""

        response_data = {
            "animal": animal_name,
            "confidence": confidence,
            "wildness_level": severity_info.get("wildness", "Unknown"),
            "human_risk_level": severity_info.get("human_risk", "Unknown"),
            "estimated_age_group": age_group,
            "debug_image": debug_image,
            "request_id": request_id,
            "disclaimer": config['api']['disclaimer'],
        }

        # Persist to database history
        try:
            save_scan(response_data)
        except Exception as e:
            logger.error(f"[{request_id}] Failed to save scan record to database: {e}")
        
        return jsonify(response_data), 200

    except Exception as e:
        logger.error(f"[{request_id}] Unexpected server error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error", "request_id": request_id}), 500

    finally:
        # Cleanup uploaded temporary image file
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                logger.warning(f"[{request_id}] Failed to delete temp file {file_path}: {e}")


@app.route("/classes", methods=["GET"])
def get_classes():
    """Retrieve list of supported animal species classes."""
    try:
        if IDX_TO_CLASS is None:
            return jsonify({"error": "Class mappings not loaded"}), 503
        classes = [IDX_TO_CLASS[i] for i in sorted(IDX_TO_CLASS.keys())]
        return jsonify({"classes": classes, "count": len(classes)}), 200
    except Exception as e:
        logger.error(f"Failed to fetch species classes: {e}")
        return jsonify({"error": "Failed to fetch classes"}), 500


@app.route("/history", methods=["GET"])
def history():
    """Retrieve recent scan history records."""
    try:
        scans = get_recent_scans(limit=20)
        return jsonify(scans), 200
    except Exception as e:
        logger.error(f"Failed to fetch scan history: {e}")
        return jsonify({"error": "Failed to fetch history"}), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle payload size overflow errors."""
    logger.warning(f"Request entity too large: {error}")
    return jsonify({
        "error": f"File size exceeds max limit of {config['security']['max_content_length_mb']} MB"
    }), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle unexpected internal server errors."""
    logger.error(f"Internal server error: {error}", exc_info=True)
    return jsonify({
        "error": "Internal server error",
        "timestamp": datetime.now().isoformat()
    }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 endpoint not found errors."""
    return jsonify({"error": "Endpoint not found"}), 404


if __name__ == "__main__":
    logger.info(f"Starting {config['api']['name']} v{config['api']['version']}")
    logger.info(f"Host: {config['flask']['host']}, Port: {config['flask']['port']}")
    
    try:
        app.run(
            host=config['flask']['host'],
            port=config['flask']['port'],
            debug=config['flask']['debug'],
            threaded=config['flask']['threaded']
        )
    except Exception as e:
        logger.error(f"Failed to launch application server: {e}")
        sys.exit(1)
