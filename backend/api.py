"""Flask REST API for DDoS Detection Dashboard"""
import json
import sys
import time
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import binary_metrics, is_benign_label

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
PROC_DIR = ROOT / "data" / "processed"


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


@app.route('/api/models', methods=['GET'])
def get_models():
    """List available models"""
    try:
        models = []
        for fname in ["static_model.joblib", "adaptive_model.joblib", "best_model.joblib"]:
            path = MODEL_DIR / fname
            if path.exists():
                try:
                    bundle = joblib.load(path)
                    models.append({
                        "name": fname.replace(".joblib", "").replace("_", " ").title(),
                        "filename": fname,
                        "model_type": bundle.get("model_name", "Unknown"),
                        "features": len(bundle.get("features", [])),
                        "size_mb": path.stat().st_size / (1024 * 1024)
                    })
                except Exception as e:
                    print(f"Error loading {fname}: {e}")
                    continue
        return jsonify(models)
    except Exception as e:
        print(f"Error in get_models: {e}")
        return jsonify([]), 200


@app.route('/api/test', methods=['GET', 'POST'])
def test():
    """Test endpoint"""
    return jsonify({"status": "ok", "method": request.method})


@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions on uploaded CSV data"""
    try:
        import traceback
        print("DEBUG: /api/predict called", flush=True)
        model_name = request.form.get('model', 'static_model.joblib')
        print(f"DEBUG: model_name = {model_name}", flush=True)
        model_path = MODEL_DIR / model_name
        
        if not model_path.exists():
            return jsonify({"error": "Model not found"}), 404
        
        print(f"DEBUG: Loading model from {model_path}", flush=True)
        bundle = joblib.load(model_path)
        print(f"DEBUG: Model loaded, bundle keys: {bundle.keys()}", flush=True)
        model, features = bundle["pipeline"], bundle["features"]
        
        # Handle file upload or sample data
        if 'file' in request.files:
            file = request.files['file']
            data = pd.read_csv(file, low_memory=False)
        elif request.form.get('use_sample') == 'true':
            test_path = PROC_DIR / "test.csv"
            if not test_path.exists():
                return jsonify({"error": "Test data not available"}), 404
            full = pd.read_csv(test_path, low_memory=False)
            n_rows = int(request.form.get('sample_size', 5000))
            data = full.sample(min(n_rows, len(full)), random_state=0)
        else:
            return jsonify({"error": "No data provided"}), 400
        
        # Clean column names
        data.columns = [str(c).replace("\ufeff", "").strip() for c in data.columns]
        
        # Extract labels if present
        y_true = None
        for col in data.columns:
            if col.lower() in {"label", "class", "target"}:
                y_true = data[col].astype(str).map(lambda s: 0 if is_benign_label(s) else 1)
                break
        
        # Prepare features
        present = [f for f in features if f in data.columns]
        if len(present) < 0.5 * len(features):
            return jsonify({"error": f"Only {len(present)}/{len(features)} features found"}), 400
        
        X = data.reindex(columns=features).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        
        # Make predictions with timing
        proc = psutil.Process()
        cpu0, t0 = proc.cpu_times(), time.perf_counter()
        print(f"DEBUG: About to predict, X shape: {X.shape}", flush=True)
        pred = model.predict(X)
        print(f"DEBUG: Got predictions, type: {type(pred)}, shape: {pred.shape if hasattr(pred, 'shape') else len(pred)}", flush=True)
        wall = time.perf_counter() - t0
        cpu1 = proc.cpu_times()
        cpu_s = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)
        
        # Single row latency
        n_single = min(100, len(X))
        t1 = time.perf_counter()
        for i in range(n_single):
            model.predict(X.iloc[[i]])
        single_ms = (time.perf_counter() - t1) * 1000 / max(n_single, 1)
        
        # Convert predictions to list safely
        print(f"DEBUG: Converting predictions to list", flush=True)
        if hasattr(pred, 'tolist'):
            pred_list = pred.tolist()
            pred_array = pred  # Keep original for calculations
        elif isinstance(pred, (list, tuple)):
            pred_list = list(pred)
            pred_array = np.array(pred)  # Convert to array for calculations
        else:
            pred_list = [int(x) for x in pred]
            pred_array = np.array(pred_list)
        print(f"DEBUG: Converted successfully, pred_list length: {len(pred_list)}", flush=True)
        
        total, attacks = len(X), int((pred_array == 1).sum())
        print(f"DEBUG: Building result dict", flush=True)
        
        result = {
            "total_records": total,
            "predicted_attacks": attacks,
            "predicted_benign": total - attacks,
            "attack_percentage": (attacks / max(total, 1)) * 100,
            "batch_latency_ms": (wall * 1000) / max(total, 1),
            "single_latency_ms": single_ms,
            "cpu_seconds": cpu_s,
            "memory_mb": proc.memory_info().rss / 1e6,
            "predictions": pred_list[:1000]
        }
        
        print(f"DEBUG: Result dict created", flush=True)
        print(f"DEBUG: About to return jsonify", flush=True)
        
        return jsonify(result)
    except Exception as e:
        import traceback
        import sys
        error_msg = f"ERROR in /api/predict: {e}"
        traceback_msg = traceback.format_exc()
        print(error_msg, file=sys.stderr, flush=True)
        print(traceback_msg, file=sys.stderr, flush=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/reports/comparison', methods=['GET'])
def get_model_comparison():
    """Get model comparison report"""
    data = read_json(REPORT_DIR / "model_comparison.json")
    return jsonify(data) if data else jsonify({"error": "Report not found"}), 404


@app.route('/api/reports/evaluation', methods=['GET'])
def get_evaluation():
    """Get evaluation report"""
    data = read_json(REPORT_DIR / "test_metrics.json")
    return jsonify(data) if data else jsonify({"error": "Report not found"}), 404


@app.route('/api/reports/adaptation', methods=['GET'])
def get_adaptation():
    """Get adaptation history"""
    data = read_json(REPORT_DIR / "adaptation_history.json")
    return jsonify(data) if data else jsonify({"error": "Report not found"}), 404


@app.route('/api/system', methods=['GET'])
def get_system_info():
    """Get system metrics"""
    return jsonify({
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "memory_percent": psutil.virtual_memory().percent,
        "memory_used_mb": psutil.virtual_memory().used / 1e6,
        "memory_total_mb": psutil.virtual_memory().total / 1e6,
        "disk_percent": psutil.disk_usage('/').percent
    })


@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    """Serve React frontend"""
    if path and (Path(app.static_folder) / path).exists():
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, 'index.html')


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
