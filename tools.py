"""
tools.py – NetGuard AI tool functions
---------------------------------------
Four deterministic tools used by the agent:

  1. predict_record(record)          -> label + probability
  2. batch_scan(csv_bytes_or_df)     -> per-row predictions + summary counts
  3. explain_alert(record, pred, features) -> Granite plain-English explanation
  4. recommend_action(prediction)    -> mitigation steps

The ML classifier is the sole source of truth for the verdict.
Granite is used only for explanation and must not change the verdict.
"""

import json
import logging
import os
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from guardrails import (
    InputValidationError,
    OutputGuardrailError,
    sanitise_granite_output,
    validate_csv_bytes,
    validate_dataframe,
)

load_dotenv()
logger = logging.getLogger(__name__)

# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_DIR  = Path(os.getenv("MODEL_DIR", "./model"))
_pipeline  = None
_metadata  = None


def _load_model():
    """Lazy-load the trained pipeline and metadata from disk."""
    global _pipeline, _metadata
    if _pipeline is not None:
        return _pipeline, _metadata

    pipeline_path = MODEL_DIR / "best_pipeline.joblib"
    meta_path     = MODEL_DIR / "metadata.json"

    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {pipeline_path}. "
            "Run  python train.py  first."
        )

    _pipeline = joblib.load(pipeline_path)

    if meta_path.exists():
        with open(meta_path) as f:
            _metadata = json.load(f)
    else:
        _metadata = {"feature_cols": None, "version": "unknown"}

    logger.info("Model loaded: %s", meta_path)
    return _pipeline, _metadata


def _get_feature_cols() -> list[str]:
    _, meta = _load_model()
    if meta.get("feature_cols"):
        return meta["feature_cols"]
    # Fallback: infer from pipeline ColumnTransformer
    pipeline, _ = _load_model()
    ct = pipeline.named_steps["preprocessor"]
    return ct.feature_names_in_.tolist()


def _get_top_features(record: pd.Series, n: int = 5) -> list[tuple[str, float]]:
    """
    Return the top-n features that contributed most to the prediction,
    using the absolute values of the transformed feature vector multiplied
    by the classifier's feature importances (or coef for LR).
    Returns list of (feature_name, importance_value) tuples.
    """
    pipeline, _ = _load_model()
    clf = pipeline.named_steps["clf"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Transform the single record
    df_row = record.to_frame().T
    X_trans = preprocessor.transform(df_row)  # shape (1, n_features)

    # Get importance weights
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return []

    # Reconstruct feature names after one-hot encoding
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(len(importances))]

    scores = importances * np.abs(X_trans[0])
    top_idx = np.argsort(scores)[::-1][:n]
    return [(str(feature_names[i]), float(scores[i])) for i in top_idx]


# Class names (must match train.py CLASS_NAMES order 0–4)
_CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


# ── Tool 1: predict_record ────────────────────────────────────────────────────

def predict_record(record: Union[dict, pd.Series]) -> dict:
    """
    Predict a single network record.

    Parameters
    ----------
    record : dict or pd.Series of feature values

    Returns
    -------
    dict with keys:
        verdict      – "Normal", "DoS", "Probe", "R2L", or "U2R"
        probability  – float probability of the predicted class
        top_features – list of (feature_name, score) top-5 contributors
        source       – always "ml_classifier" (guardrail anchor)
        model_version – str
    """
    pipeline, meta = _load_model()

    # Convert to DataFrame row
    if isinstance(record, dict):
        df_row = pd.DataFrame([record])
    elif isinstance(record, pd.Series):
        df_row = record.to_frame().T
    else:
        raise InputValidationError("record must be a dict or pd.Series")

    # Validate / clean
    df_row = validate_dataframe(df_row)

    # Predict
    proba = pipeline.predict_proba(df_row)[0]  # shape (n_classes,)
    label_idx = int(np.argmax(proba))
    class_names = meta.get("class_names", _CLASS_NAMES)
    verdict = class_names[label_idx] if label_idx < len(class_names) else "DoS"
    probability = float(proba[label_idx])      # probability of the predicted class

    # Top features
    try:
        top_features = _get_top_features(df_row.iloc[0])
    except Exception as exc:
        logger.warning("Could not compute top features: %s", exc)
        top_features = []

    return {
        "verdict":       verdict,
        "probability":   probability,
        "top_features":  top_features,
        "source":        "ml_classifier",   # guardrail anchor – do NOT change
        "model_version": meta.get("version", "unknown"),
    }


# ── Tool 2: batch_scan ────────────────────────────────────────────────────────

def batch_scan(data: Union[bytes, str, pd.DataFrame]) -> dict:
    """
    Run predict_record over every row of a CSV/DataFrame.

    Parameters
    ----------
    data : raw CSV bytes/string or already-parsed DataFrame

    Returns
    -------
    dict with keys:
        predictions  – list of per-row result dicts (verdict, probability)
        summary      – {"total": n, "normal": n, "anomaly": n}
        errors       – list of row-index error strings
    """
    if isinstance(data, (bytes, str)):
        df = validate_csv_bytes(data)
    elif isinstance(data, pd.DataFrame):
        df = validate_dataframe(data)
    else:
        raise InputValidationError("data must be CSV bytes/string or DataFrame")

    pipeline, meta = _load_model()
    feature_cols  = meta.get("feature_cols", df.columns.tolist())
    class_names   = meta.get("class_names", _CLASS_NAMES)

    # Keep only the feature columns (drop label if present)
    available = [c for c in feature_cols if c in df.columns]
    X = df[available]

    # Bulk predict for speed
    probas = pipeline.predict_proba(X)       # shape (n, n_classes)
    labels = np.argmax(probas, axis=1)

    predictions = []
    for i, (lbl, row_proba) in enumerate(zip(labels, probas)):
        verdict = class_names[lbl] if lbl < len(class_names) else "DoS"
        predictions.append({
            "row":         i,
            "verdict":     verdict,
            "probability": float(row_proba[lbl]),
            "source":      "ml_classifier",
        })

    # Build per-class counts for the summary
    summary: dict = {"total": len(predictions)}
    for cls in class_names:
        summary[cls.lower()] = int(sum(1 for p in predictions if p["verdict"] == cls))
    # Keep legacy "normal" / "anomaly" keys for backwards-compatible callers
    summary["normal"]  = summary.get("normal", 0)
    summary["anomaly"] = sum(
        summary.get(c.lower(), 0) for c in class_names if c != "Normal"
    )

    return {
        "predictions": predictions,
        "summary":     summary,
        "errors":      [],
    }


# ── Tool 3: explain_alert ─────────────────────────────────────────────────────

def explain_alert(
    record: Union[dict, pd.Series],
    prediction: dict,
    top_features: list,
) -> str:
    """
    Call IBM Granite to generate a plain-English explanation of the ML verdict.

    The classifier verdict is embedded in the prompt as an immutable fact.
    Granite may explain but cannot change it.

    Returns the sanitised explanation string, or a fallback message if
    the IBM connection fails.
    """
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference

    api_key    = os.getenv("WATSONX_API_KEY", "")
    project_id = os.getenv("WATSONX_PROJECT_ID", "")
    url        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

    if not api_key or not project_id:
        return (
            "⚠️ IBM watsonx.ai credentials not configured. "
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable "
            "AI explanations."
        )

    verdict     = prediction["verdict"]
    probability = prediction["probability"]
    # Determine if this is an attack class for the guardrail consistency check
    guardrail_verdict = "normal" if verdict == "Normal" else "anomaly"

    # Serialise top features for the prompt
    feat_lines = "\n".join(
        f"  - {name}: {score:.4f}" for name, score in (top_features or [])[:5]
    )
    if not feat_lines:
        feat_lines = "  (feature details unavailable)"

    # Serialise a safe subset of the record (avoid injecting raw user data verbatim)
    if isinstance(record, dict):
        rec_summary = {k: record[k] for k in list(record.keys())[:10]}
    elif isinstance(record, pd.Series):
        rec_summary = record.head(10).to_dict()
    else:
        rec_summary = {}

    prompt = f"""You are a network security assistant that explains machine learning predictions to analysts.

IMPORTANT RULES:
- The ML classifier has already made its verdict. DO NOT change or override it.
- Use hedged language (e.g., "may indicate", "suggests", "could be").
- Do NOT provide instructions for performing attacks.
- Do NOT invent CVE numbers or specific vulnerability references.
- Keep the explanation under 300 words.

ML VERDICT: {verdict.upper()} (class probability: {probability:.1%})

TOP CONTRIBUTING FEATURES:
{feat_lines}

RECORD SUMMARY (first 10 fields):
{json.dumps(rec_summary, indent=2)}

TASK:
Write a 2–3 paragraph plain-English explanation for a security analyst:
1. What the ML model detected and why (based on the top features).
2. What the specific attack category ({verdict}) may indicate about the network activity.
3. A brief note that this is a decision-support tool and the analyst should investigate further.
Do not start with "I" or "As an AI". Start directly with the finding.
"""

    try:
        credentials = Credentials(api_key=api_key, url=url)
        client      = APIClient(credentials=credentials)
        model       = ModelInference(
            model_id   = "ibm/granite-4-h-small",
            api_client = client,
            project_id = project_id,
            params     = {
                "max_new_tokens": 400,
                "temperature":    0.3,
                "repetition_penalty": 1.1,
            },
        )
        response  = model.generate(prompt=prompt)
        result_block = response.get("results", [{}])[0]
        raw_text     = result_block.get("generated_text", "")
        # Track token usage
        from granite_analyst import _record_token_usage
        _record_token_usage(
            result_block.get("input_token_count", 0),
            result_block.get("generated_token_count", 0),
        )

        # Apply output guardrails before returning
        return sanitise_granite_output(raw_text, ml_verdict=guardrail_verdict)

    except OutputGuardrailError as exc:
        logger.error("Granite output blocked by guardrail: %s", exc)
        return f"⚠️ AI explanation blocked by output guardrail: {exc}"
    except Exception as exc:
        logger.error("Granite API error: %s", exc)
        return (
            f"⚠️ IBM watsonx.ai connection error: {exc}\n"
            "Showing ML verdict only. Check your .env credentials and network."
        )


# ── Tool 4: recommend_action ──────────────────────────────────────────────────

# Category-specific mitigation steps
_CATEGORY_ACTIONS = {
    "DoS": [
        "Rate-limit or null-route the source IP at the network perimeter.",
        "Enable SYN-cookie protection on affected hosts.",
        "Alert the upstream ISP if traffic volume is overwhelming.",
        "Check IDS/IPS rules for flood-pattern signatures.",
        "Notify the incident response (IR) team.",
    ],
    "Probe": [
        "Block the scanning source IP at the firewall.",
        "Review exposed service ports and disable unnecessary ones.",
        "Enable port-scan detection on the IDS/IPS.",
        "Correlate with other logs to determine reconnaissance scope.",
        "Increase monitoring on assets targeted by the scan.",
    ],
    "R2L": [
        "Force a password reset for the targeted account immediately.",
        "Review authentication logs for successful logins from the source.",
        "Enable multi-factor authentication on exposed services.",
        "Audit FTP / IMAP / SSH configurations for weak credentials.",
        "Notify the account owner and IR team.",
    ],
    "U2R": [
        "Isolate the source host from the network immediately.",
        "Capture a memory and disk image for forensic analysis.",
        "Revoke all elevated privileges on the affected host.",
        "Audit kernel and SUID binaries for tampering.",
        "Notify the IR team and initiate a full incident response.",
    ],
}

_MEDIUM_ACTIONS = [
    "Flag source/destination for increased monitoring.",
    "Correlate with other logs (SIEM, firewall, DNS).",
    "Verify that traffic matches any known maintenance window.",
    "Confirm whether the source host is authorised.",
    "Re-scan after 15 minutes to check for persistence.",
]


def recommend_action(prediction: dict) -> dict:
    """
    Return deterministic mitigation recommendations based on the 5-class verdict.

    Parameters
    ----------
    prediction : dict returned by predict_record

    Returns
    -------
    dict with keys:
        priority    – "HIGH" / "MEDIUM" / "LOW"
        actions     – list of recommended steps
        escalate    – bool
        note        – human-in-the-loop reminder
    """
    verdict     = prediction.get("verdict", "Normal")
    probability = prediction.get("probability", 0.0)

    if verdict == "Normal":
        priority = "LOW"
        actions  = [
            "No immediate action required.",
            "Continue standard monitoring procedures.",
            "Log the record for baseline traffic analysis.",
        ]
        escalate = False
    elif probability >= 0.85:
        priority = "HIGH"
        actions  = _CATEGORY_ACTIONS.get(verdict, _CATEGORY_ACTIONS["DoS"])
        escalate = True
    else:
        priority = "MEDIUM"
        actions  = _MEDIUM_ACTIONS + [f"Category hint: {verdict} activity suspected."]
        escalate = False

    return {
        "priority": priority,
        "actions":  actions,
        "escalate": escalate,
        "note": (
            "This recommendation is generated by an automated decision-support tool. "
            "A qualified security analyst must review and confirm before taking action."
        ),
    }
