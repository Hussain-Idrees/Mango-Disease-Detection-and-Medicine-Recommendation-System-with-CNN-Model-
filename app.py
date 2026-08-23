import sitecustomize  # noqa: F401

from flask import Flask, render_template, request, url_for, jsonify
import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename
from db.db_helper import get_medicine
from db.database import init_database
from models.model_loader import load_class_names, load_disease_model
from models.validation_model import load_validation_model, validate_image, predict_validator_score

try:
    import tensorflow as tf
except ModuleNotFoundError:
    tf = None

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

TF_SETUP_ERROR = (
    "TensorFlow is not available in this Python environment. "
    "Install the project on Python 3.10 or 3.11 with the pinned requirements, "
    "then restart the app."
)

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

init_database()

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# ── Models ─────────────────────────────────────────────────────────────────────
# Defer loading heavy ML artifacts until first use to keep startup quiet.
disease_model = None

def get_disease_model():
    global disease_model
    if disease_model is None:
        try:
            disease_model = load_disease_model()
        except Exception:
            disease_model = None
    return disease_model
VALIDATION_MODEL_PATH  = BASE_DIR / "models" / "validation_model.h5"
VALIDATION_CONFIG_PATH = BASE_DIR / "models" / "validation_config.json"
CLASS_NAMES_PATH       = BASE_DIR / "models" / "class_names.json"

# ── Validator cache ────────────────────────────────────────────────────────────
_val_model      = None
_val_mtime      = None
_val_invert     = False
_val_threshold  = 0.40   # overwritten from validation_config.json on first request


def _get_env_diagnostics():
    """Return a small dict with environment info useful for debugging missing TF."""
    import sys
    import platform
    from importlib import metadata

    def _pkg_version(name):
        try:
            return metadata.version(name)
        except Exception:
            return None

    pkgs = {p: _pkg_version(p) for p in ("tensorflow", "numpy", "Pillow", "flask", "opencv-python")}

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "tensorflow_importable": tf is not None,
        "packages": pkgs,
    }


@app.route("/_diag", methods=["GET"])
def _diag():
    """Return JSON diagnostics: python, packages, TF import traceback, model files."""
    import traceback as _tb
    d = _get_env_diagnostics()

    # tensorflow import attempt (capture traceback if fails)
    try:
        import importlib
        tf_mod = importlib.import_module("tensorflow")
        d["tensorflow_details"] = {"imported": True, "version": getattr(tf_mod, "__version__", None)}
    except Exception:
        d["tensorflow_details"] = {"imported": False, "error": _tb.format_exc()}

    # model files
    d["model_files"] = {
        "disease_model_path": str(BASE_DIR / "models" / "saved_model" / "mango_disease_model.keras"),
        "disease_model_exists": (BASE_DIR / "models" / "saved_model" / "mango_disease_model.keras").exists(),
        "validation_model_path": str(VALIDATION_MODEL_PATH),
        "validation_model_exists": VALIDATION_MODEL_PATH.exists(),
        "class_names_path": str(CLASS_NAMES_PATH),
        "class_names_exists": CLASS_NAMES_PATH.exists(),
    }

    # try loading validation model (safe-guard exceptions)
    try:
        if VALIDATION_MODEL_PATH.exists():
            load_validation_model()
            d["validation_model_load"] = True
        else:
            d["validation_model_load"] = False
    except Exception:
        d["validation_model_load"] = False
        d["validation_model_error"] = _tb.format_exc()

    return jsonify(d)

# ══════════════════════════════════════════════════════════════════════════════
#  DECISION THRESHOLDS  — edit these to tune behaviour
# ══════════════════════════════════════════════════════════════════════════════
#
#  Validator score zones
#  ┌───────────────────────┬────────────────────────────────────────────────────┐
#  │ score < VAL_HARD      │ HARD REJECT  — almost certainly not mango          │
#  │ VAL_HARD ≤ score < LOW│ SOFT ZONE    — disease model is the primary gate   │
#  │ LOW ≤ score < MID     │ GRAY ZONE    — both models must agree it's mango   │
#  │ score ≥ MID           │ TRUSTED      — validator confident; classify disease│
#  └───────────────────────┴────────────────────────────────────────────────────┘
#
#  WHY the soft zone exists:
#  The validator was trained on a specific research dataset (controlled lighting,
#  plain backgrounds). Internet / stock photos look different and can score in the
#  0.05–0.30 range even though they are genuine mangoes. In this range we let the
#  disease model — which was trained on the same variety of mango images — act as
#  the primary decision maker. A non-mango image (peach, flower, etc.) will be
#  predicted as "Invalid" by the disease model and get rejected.
#
VAL_HARD = 0.05   # absolute floor — below this is definitely not mango
VAL_LOW  = 0.40   # = validator_threshold (loaded from config, default here)
VAL_MID  = 0.65   # gray zone upper boundary

# Soft zone rules (VAL_HARD ≤ score < VAL_LOW)
SZ_MIN_CONF   = 0.45   # disease model top class must be ≥ this (clear prediction)
SZ_MIN_MARGIN = 0.10   # gap between top and second class must be ≥ this
SZ_MIN_MANGO  = 0.40   # best Fruit_*/Leaf_* class must be ≥ this

# Gray zone rules — BOTH must pass to accept
GZ_MIN_MANGO_CONF  = 0.30   # best Fruit_*/Leaf_* score must be ≥ this
# (disease model must NOT predict Invalid as its top class — checked separately)

# Trusted zone rules
TRUSTED_MAX_INVALID_CONF = 0.65  # if disease model gives Invalid ≥ this even in trusted
                                  # zone → reject (validator may have been fooled)

# Disease-model-only fallback (when validator unavailable)
DM_ONLY_MIN_CONF   = 0.50   # minimum top-class confidence to accept without validator
DM_ONLY_MIN_MARGIN = 0.10   # minimum gap between #1 and #2 class

INVALID_ERROR = "Invalid image. Please upload a clear photo of a mango fruit or mango leaf."
# ══════════════════════════════════════════════════════════════════════════════


def _find_first_image(directory: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            return p
    return None


def _load_rgb_image(image_path: Path):
    try:
        with Image.open(image_path) as image:
            return np.array(image.convert("RGB"))
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        return None


def _detect_invert(mdl):
    """Auto-detect whether validator output needs to be flipped."""
    if mdl is None:
        return False
    mango_dir  = BASE_DIR / "dataset" / "mango"
    dataset    = BASE_DIR / "dataset"
    inv_dirs   = [p for p in dataset.iterdir()
                  if p.is_dir() and p.name.lower().startswith("invalid")] \
                 if dataset.exists() else []
    ms = _find_first_image(mango_dir) if mango_dir.exists() else None
    iv = next((img for d in inv_dirs if (img := _find_first_image(d))), None)
    if ms is None or iv is None:
        return False
    mi = _load_rgb_image(ms)
    ii = _load_rgb_image(iv)
    if mi is None or ii is None:
        return False
    return predict_validator_score(mi, mdl) < predict_validator_score(ii, mdl)


def _load_val_config():
    if not VALIDATION_CONFIG_PATH.exists():
        return {}
    try:
        with open(VALIDATION_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _get_validator():
    global _val_model, _val_mtime, _val_invert, _val_threshold, VAL_MID
    if not VALIDATION_MODEL_PATH.exists():
        _val_model = None
        _val_mtime = None
        return None
    mt = VALIDATION_MODEL_PATH.stat().st_mtime
    if _val_model is None or _val_mtime != mt:
        _val_model = load_validation_model()
        _val_mtime = mt
        cfg = _load_val_config()
        _val_invert    = bool(cfg.get("invert_output", _detect_invert(_val_model)))
        _val_threshold = float(cfg.get("mango_threshold", 0.40))
        # gray_zone_max is saved by train_validation.py; fall back to threshold + 0.25
        VAL_MID = float(cfg.get("gray_zone_max",
                                min(_val_threshold + 0.25, 0.85)))
    return _val_model


def _get_logo():
    static = BASE_DIR / "static"
    for rel in ["poster 2 logo.png/poster 2 logo.png", "poster 2 logo.png",
                "logo.png", "logo.jpg", "logo.jpeg", "logo.webp", "logo.svg"]:
        if (static / rel).is_file():
            return rel
    for p in sorted(static.rglob("*logo*"), key=lambda x: (len(x.parts), str(x).lower())):
        if p.is_file():
            return p.relative_to(static).as_posix()
    return ""


@app.context_processor
def _inject_logo():
    lf = _get_logo()
    return {"logo_url": url_for("static", filename=lf) if lf else ""}


def _load_class_names():
    if CLASS_NAMES_PATH.exists():
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
                names = json.load(f)
                if isinstance(names, list) and names:
                    return names
        except Exception:
            pass
    return sorted([
        d.name for d in (BASE_DIR / "dataset" / "train").iterdir()
        if d.is_dir() and any(d.glob("*"))
    ])


class_names = load_class_names(
    int(disease_model.output_shape[-1]) if disease_model is not None else None
)


def _best_with_prefix(preds, prefix, names):
    cands = [(i, float(preds[i])) for i, n in enumerate(names) if n.startswith(prefix)]
    return max(cands, key=lambda x: x[1]) if cands else (None, 0.0)


def _best_disease(preds, predicted, names):
    """Best disease class in the same organ group, excluding Healthy."""
    grp = "Leaf_" if predicted.startswith("Leaf_") else "Fruit_"
    cands = [(i, float(preds[i])) for i, n in enumerate(names)
             if n.startswith(grp) and not n.endswith("Healthy")]
    return max(cands, key=lambda x: x[1]) if cands else (None, 0.0)


def _predict(filepath):
    if tf is None or disease_model is None:
        raise RuntimeError(TF_SETUP_ERROR)
    img  = tf.keras.utils.load_img(filepath, target_size=(224, 224))
    base = tf.keras.utils.img_to_array(img) / 255.0
    variants = [
        base,
        np.fliplr(base),
        np.clip(base * 1.10, 0.0, 1.0),
        np.clip((base - 0.5) * 1.10 + 0.5, 0.0, 1.0),
    ]
    preds = disease_model.predict(np.stack(variants, axis=0), verbose=0)
    return np.mean(preds, axis=0)


def _reject(debug, reason, image_url):
    debug["decision"] = reason
    return render_template("index.html",
                           error=INVALID_ERROR,
                           debug_info=debug,
                           image_path=image_url)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method != "POST":
        return render_template("index.html")

    # Try to load the disease model on first POST so we can show
    # accurate diagnostics (don't treat an unloaded model as a TF error).
    get_disease_model()

    if tf is None or disease_model is None:
        # Provide concise runtime diagnostics to help the user fix the environment.
        diag = _get_env_diagnostics()
        short = (
            TF_SETUP_ERROR + "\n\n" +
            f"Python: {diag['python_version']} ({diag['python_executable']}) — platform {diag['platform']}.\n" +
            f"tensorflow importable: {diag['tensorflow_importable']}, tensorflow package: {diag['packages'].get('tensorflow') or 'not-installed'}"
        )
        return render_template("index.html", error=short)

    file = request.files.get("image")
    if not file:
        return render_template("index.html")

    # ── Save file ──────────────────────────────────────────────────────────────
    safe   = secure_filename(file.filename)
    unique = f"{uuid4().hex}_{safe}"
    fpath  = os.path.join(app.config["UPLOAD_FOLDER"], unique)
    file.save(fpath)
    image_url = url_for("static", filename=f"uploads/{unique}")

    debug = {
        "validator_model_loaded": False,
        "validator_score": None,
        "validator_threshold": _val_threshold,
        "disease_confidence": None,
        "prediction_margin": None,
        "decision": "",
    }

    img_rgb = _load_rgb_image(Path(fpath))
    if img_rgb is None:
        return render_template("index.html",
                               error="Could not read the uploaded file.",
                               debug_info=debug)

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 1 — Disease model
    # ══════════════════════════════════════════════════════════════════════════
    preds      = _predict(fpath)
    n_out      = len(preds)
    names      = class_names if len(class_names) == n_out else load_class_names(n_out)
    order      = np.argsort(preds)[::-1]
    top_name   = names[order[0]]
    top_conf   = float(preds[order[0]])
    sec_conf   = float(preds[order[1]]) if len(order) > 1 else 0.0
    margin     = top_conf - sec_conf

    invalid_classes = [n for n in names if n.startswith("Invalid")]
    top_is_invalid  = top_name in invalid_classes

    _, best_fruit_conf = _best_with_prefix(preds, "Fruit_", names)
    _, best_leaf_conf  = _best_with_prefix(preds, "Leaf_",  names)
    best_mango_conf    = max(best_fruit_conf, best_leaf_conf)

    # Score the Invalid class specifically (for safety checks later)
    invalid_conf = max(
        (float(preds[i]) for i, n in enumerate(names) if n in invalid_classes),
        default=0.0
    )

    debug["disease_confidence"] = top_conf
    debug["prediction_margin"]  = margin

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 2 — Validator model
    # ══════════════════════════════════════════════════════════════════════════
    val_mdl = _get_validator()
    debug["validator_model_loaded"] = val_mdl is not None
    debug["validator_threshold"]    = _val_threshold

    val_score    = None
    val_is_mango = None   # True | False | None (model unavailable)

    if val_mdl is not None:
        _, raw_score = validate_image(img_rgb, val_mdl,
                                      threshold=_val_threshold,
                                      invert_output=_val_invert)
        val_score    = raw_score
        val_is_mango = val_score > _val_threshold
        debug["validator_score"] = val_score

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 3 — Decision logic
    # ══════════════════════════════════════════════════════════════════════════
    #
    #  Four zones based on validator score:
    #
    #  ZONE 1 — HARD REJECT  (val_score < VAL_HARD = 0.05)
    #    Image is almost certainly not a mango. Reject immediately with no rescue.
    #
    #  ZONE 2 — SOFT ZONE  (VAL_HARD ≤ val_score < VAL_LOW)
    #    Validator is uncertain — internet photos with diverse backgrounds land here.
    #    The disease model is the PRIMARY gate:
    #      • Top class must not be Invalid (disease model was trained to catch non-mangoes)
    #      • Disease model must be ≥ SZ_MIN_CONF (45%) confident
    #      • Prediction margin ≥ SZ_MIN_MARGIN (10%) — not just random noise
    #      • Best Fruit_*/Leaf_* score ≥ SZ_MIN_MANGO (40%) — something mango-like activated
    #    If all four pass → accept (internet mango photo rescued ✓).
    #    If any fail → reject (peach / flower / random object rejected ✓).
    #
    #  ZONE 3 — GRAY ZONE  (VAL_LOW ≤ val_score < VAL_MID)
    #    Validator is uncertain but slightly more confident. Apply BOTH checks:
    #      (a) Disease model's top class must NOT be Invalid
    #      (b) Best Fruit_*/Leaf_* confidence must be ≥ GZ_MIN_MANGO_CONF (30%)
    #    If either check fails → reject.
    #
    #  ZONE 4 — TRUSTED  (val_score ≥ VAL_MID)
    #    Validator is confident it's a mango. Accept and classify disease.
    #    Only override if disease model gives Invalid ≥ TRUSTED_MAX_INVALID_CONF.
    #
    #  ZONE 5 — VALIDATOR UNAVAILABLE
    #    Use disease model alone with strict thresholds.
    #
    # ══════════════════════════════════════════════════════════════════════════

    predicted_class = None

    # ── Zone 5: No validator ──────────────────────────────────────────────────
    if val_is_mango is None:
        if top_is_invalid or top_conf < DM_ONLY_MIN_CONF or margin < DM_ONLY_MIN_MARGIN:
            return _reject(debug,
                           "No validator; disease model not confident enough.",
                           image_url)
        predicted_class = top_name
        debug["decision"] = f"No validator — disease model used alone: {top_name} ({top_conf*100:.0f}%)"

    # ── Zone 1: Hard reject (val_score < VAL_HARD) ───────────────────────────
    elif val_score < VAL_HARD:
        return _reject(debug,
                       f"Hard rejected (validator score {val_score:.3f} < floor {VAL_HARD:.2f}).",
                       image_url)

    # ── Zone 2: Soft zone (VAL_HARD ≤ val_score < _val_threshold) ────────────
    elif not val_is_mango:
        # Validator is uncertain but hasn't hard-rejected.
        # Disease model is the primary decision maker here.
        if top_is_invalid:
            return _reject(debug,
                           f"Rejected (soft zone): validator={val_score:.3f}, "
                           f"disease model says '{top_name}' ({top_conf*100:.0f}%) — not a mango.",
                           image_url)
        if top_conf < SZ_MIN_CONF:
            return _reject(debug,
                           f"Rejected (soft zone): validator={val_score:.3f}, "
                           f"disease model confidence {top_conf*100:.0f}% < {SZ_MIN_CONF*100:.0f}% required.",
                           image_url)
        if margin < SZ_MIN_MARGIN:
            return _reject(debug,
                           f"Rejected (soft zone): validator={val_score:.3f}, "
                           f"prediction margin {margin*100:.0f}% < {SZ_MIN_MARGIN*100:.0f}% required.",
                           image_url)
        if best_mango_conf < SZ_MIN_MANGO:
            return _reject(debug,
                           f"Rejected (soft zone): validator={val_score:.3f}, "
                           f"best mango class score {best_mango_conf*100:.0f}% < {SZ_MIN_MANGO*100:.0f}% required.",
                           image_url)
        # All four checks passed — internet mango photo accepted
        predicted_class = top_name
        debug["decision"] = (f"Soft zone accepted: validator={val_score:.3f}, "
                             f"disease model={top_name} ({top_conf*100:.0f}%, margin={margin*100:.0f}%)")

    # ── Zone 3: Gray zone (VAL_LOW ≤ val_score < VAL_MID) ────────────────────
    elif val_score < VAL_MID:
        #
        # CHECK (a): Disease model must NOT be predicting Invalid as its top class.
        #            If the disease model is also unsure whether this is mango,
        #            the combined uncertainty means we reject.
        #
        if top_is_invalid:
            return _reject(debug,
                           f"Rejected (gray zone): validator={val_score:.3f}, "
                           f"disease model top class is '{top_name}' ({top_conf*100:.0f}%). "
                           f"Both models uncertain → not a mango.",
                           image_url)

        #
        # CHECK (b): Best mango-class confidence must meet minimum.
        #            A real mango image always activates Fruit_* or Leaf_* classes strongly.
        #            Peach / flower / potato typically score < 30% on all mango classes.
        #
        if best_mango_conf < GZ_MIN_MANGO_CONF:
            return _reject(debug,
                           f"Rejected (gray zone): validator={val_score:.3f}, "
                           f"best mango class only {best_mango_conf*100:.0f}% < {GZ_MIN_MANGO_CONF*100:.0f}%.",
                           image_url)

        # Both checks passed → accept, use disease model classification
        predicted_class = top_name
        debug["decision"] = (f"Gray zone passed: validator={val_score:.3f}, "
                             f"mango conf={best_mango_conf*100:.0f}% → {top_name}.")

    # ── Zone 4: Trusted ───────────────────────────────────────────────────────
    else:
        # Validator is confident. Only override if disease model is strongly saying Invalid.
        if invalid_conf >= TRUSTED_MAX_INVALID_CONF:
            return _reject(debug,
                           f"Rejected (trusted zone override): disease model gives "
                           f"Invalid {invalid_conf*100:.0f}% ≥ {TRUSTED_MAX_INVALID_CONF*100:.0f}%.",
                           image_url)

        if top_is_invalid:
            # Validator confident but disease model top = Invalid.
            # Pick best Fruit/Leaf class; require at least some confidence.
            fi, fc = _best_with_prefix(preds, "Fruit_", names)
            li, lc = _best_with_prefix(preds, "Leaf_",  names)
            if fc > lc and fi is not None:
                predicted_class, best_c = names[fi], fc
                healthy_fallback = "Fruit_Healthy"
            elif li is not None:
                predicted_class, best_c = names[li], lc
                healthy_fallback = "Leaf_Healthy"
            else:
                predicted_class, best_c = "Fruit_Healthy", 0.0
                healthy_fallback = "Fruit_Healthy"

            if best_c < 0.15:
                predicted_class = healthy_fallback

            debug["decision"] = (f"Trusted zone: disease said Invalid but validator={val_score:.3f} "
                                 f"→ using {predicted_class}.")
        else:
            predicted_class = top_name
            debug["decision"] = f"Trusted zone: validator={val_score:.3f} → {top_name} ({top_conf*100:.0f}%)"

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 3b — Organ correction
    #  Compare average per-class probability for leaf vs fruit groups.
    #  If the predicted organ contradicts the collective evidence, override.
    # ══════════════════════════════════════════════════════════════════════════
    if predicted_class and (predicted_class.startswith("Fruit_") or
                            predicted_class.startswith("Leaf_")):
        leaf_idxs  = [i for i, n in enumerate(names) if n.startswith("Leaf_")]
        fruit_idxs = [i for i, n in enumerate(names) if n.startswith("Fruit_")]
        if leaf_idxs and fruit_idxs:
            leaf_avg  = sum(float(preds[i]) for i in leaf_idxs)  / len(leaf_idxs)
            fruit_avg = sum(float(preds[i]) for i in fruit_idxs) / len(fruit_idxs)
            ORGAN_MARGIN = 0.08   # avg must differ by 8 pp to trigger correction
            if predicted_class.startswith("Fruit_") and (leaf_avg - fruit_avg) > ORGAN_MARGIN:
                li, _ = _best_with_prefix(preds, "Leaf_", names)
                if li is not None:
                    old_cls = predicted_class
                    predicted_class = names[li]
                    debug["decision"] += (
                        f" | Organ-corrected {old_cls}→{predicted_class}"
                        f" (leaf_avg={leaf_avg*100:.0f}% vs fruit_avg={fruit_avg*100:.0f}%)"
                    )
            elif predicted_class.startswith("Leaf_") and (fruit_avg - leaf_avg) > ORGAN_MARGIN:
                fi, _ = _best_with_prefix(preds, "Fruit_", names)
                if fi is not None:
                    old_cls = predicted_class
                    predicted_class = names[fi]
                    debug["decision"] += (
                        f" | Organ-corrected {old_cls}→{predicted_class}"
                        f" (fruit_avg={fruit_avg*100:.0f}% vs leaf_avg={leaf_avg*100:.0f}%)"
                    )

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 4 — Healthy guardrail
    #  If predicted Healthy but a disease class is very close, prefer disease.
    # ══════════════════════════════════════════════════════════════════════════
    if predicted_class and predicted_class.endswith("Healthy"):
        alt_idx, alt_conf = _best_disease(preds, predicted_class, names)
        if alt_idx is not None:
            alt_class     = names[alt_idx]
            healthy_gap   = (top_conf if not top_is_invalid else best_mango_conf) - alt_conf
            debug["healthy_alt_class"] = alt_class
            debug["healthy_alt_score"] = alt_conf
            if healthy_gap < 0.08 and alt_conf > 0.20:
                predicted_class = alt_class
                debug["decision"] += f" | Healthy overridden by close disease {alt_class} ({alt_conf*100:.0f}%)."

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 5 — Fetch medicine and render
    # ══════════════════════════════════════════════════════════════════════════
    info = get_medicine(predicted_class)

    if not debug["decision"]:
        debug["decision"] = f"Accepted → {predicted_class}"

    return render_template(
        "index.html",
        prediction=predicted_class,
        medicine=info["medicine"],
        dosage=info["dosage"],
        usage=info["usage"],
        image_path=image_url,
        debug_info=debug,
    )


if __name__ == "__main__":
    app.run(debug=True)
