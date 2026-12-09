"""
granite_analyst.py – IBM Granite AI Security Analyst module
-------------------------------------------------------------
Provides four analyst-grade AI functions that call Granite only on explicit
user action and only send summarised/minimal context to the model.

Functions
---------
explain_detection(prediction_ctx)   -> str   # Feature 1
recommend_mitigations(attack_ctx)   -> str   # Feature 2
generate_incident_report(scan_ctx)  -> str   # Feature 3
generate_security_insights(agg_ctx) -> str   # Feature 4

Design principles
-----------------
- All calculations, scoring, and analytics are LOCAL (never sent to Granite).
- Granite receives only small, summarised context structs.
- Results are cached by cache-key so identical requests skip the API.
- Each prompt is capped at ~600 tokens; output cap is 500 tokens.
- All outputs pass through the existing output guardrails.
"""

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from guardrails import OutputGuardrailError, sanitise_granite_output

load_dotenv()
logger = logging.getLogger(__name__)

# ── Audit log path (mirrors agent.py; no cross-import) ────────────────────────
_AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG", "./audit_log.jsonl"))


def _audit_granite_call(tool_name: str, input_tokens: int, output_tokens: int) -> None:
    """Append a granite_call audit entry. Logs token counts only – no raw text."""
    entry = {
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "event":         "granite_call",
        "tool":          tool_name,
        "input_tokens":  input_tokens,
        "output_tokens": output_tokens,
    }
    try:
        _AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_AUDIT_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


# ── Cache ──────────────────────────────────────────────────────────────────────
# Simple in-process dict cache.  Keys are SHA-256 hashes of the input context.
_CACHE: dict[str, str] = {}
_MAX_CACHE_SIZE = 256

# ── Token usage counter ────────────────────────────────────────────────────────
_TOKEN_USAGE: dict[str, int] = {
    "prompt_tokens":     0,
    "generated_tokens":  0,
    "total_tokens":      0,
    "api_calls":         0,
}


def _record_token_usage(input_tokens: int, generated_tokens: int) -> None:
    """Accumulate token counts from a Granite API response."""
    _TOKEN_USAGE["prompt_tokens"]    += input_tokens
    _TOKEN_USAGE["generated_tokens"] += generated_tokens
    _TOKEN_USAGE["total_tokens"]     += input_tokens + generated_tokens
    _TOKEN_USAGE["api_calls"]        += 1


def token_usage_stats() -> dict:
    """Return a copy of the cumulative token usage counters."""
    return dict(_TOKEN_USAGE)


def reset_token_usage() -> None:
    """Reset all token counters to zero."""
    for k in _TOKEN_USAGE:
        _TOKEN_USAGE[k] = 0


def _cache_key(payload: dict) -> str:
    """Deterministic hash of the payload dict."""
    serialised = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialised.encode()).hexdigest()[:32]


def _cache_get(key: str) -> Optional[str]:
    return _CACHE.get(key)


def _cache_set(key: str, value: str) -> None:
    if len(_CACHE) >= _MAX_CACHE_SIZE:
        # Evict oldest entry (FIFO via insertion order)
        oldest = next(iter(_CACHE))
        del _CACHE[oldest]
    _CACHE[key] = value


def cache_stats() -> dict:
    """Return current cache size (for display in UI)."""
    return {"cached_entries": len(_CACHE), "max_entries": _MAX_CACHE_SIZE}


# ── Shared Granite helper ──────────────────────────────────────────────────────

def _call_granite(prompt: str, max_new_tokens: int = 500, temperature: float = 0.3) -> str:
    """
    Low-level Granite call.  Returns raw text or raises on error.
    Caller is responsible for guardrail post-processing.
    Token usage is accumulated in _TOKEN_USAGE.
    """
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference

    api_key    = os.getenv("WATSONX_API_KEY", "")
    project_id = os.getenv("WATSONX_PROJECT_ID", "")
    url        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

    credentials = Credentials(api_key=api_key, url=url)
    client      = APIClient(credentials=credentials)
    model       = ModelInference(
        model_id   = "ibm/granite-4-h-small",
        api_client = client,
        project_id = project_id,
        params     = {
            "max_new_tokens":    max_new_tokens,
            "temperature":       temperature,
            "repetition_penalty": 1.1,
        },
    )
    response = model.generate(prompt=prompt)
    # Extract text and track token usage from the response dict
    result_block = response.get("results", [{}])[0]
    raw_text      = result_block.get("generated_text", "")
    input_tokens  = result_block.get("input_token_count", 0)
    gen_tokens    = result_block.get("generated_token_count", 0)
    _record_token_usage(input_tokens, gen_tokens)
    _audit_granite_call("_call_granite", input_tokens, gen_tokens)
    return raw_text


def _ibm_available() -> bool:
    api_key    = os.getenv("WATSONX_API_KEY", "")
    project_id = os.getenv("WATSONX_PROJECT_ID", "")
    return bool(
        api_key and project_id
        and api_key    != "your_ibm_cloud_api_key_here"
        and project_id != "your_watsonx_project_id_here"
    )


# ── Feature 1: AI Threat Explanation ──────────────────────────────────────────

def explain_detection(
    *,
    predicted_class: str,     # "anomaly" or "normal"
    confidence: float,        # 0.0–1.0 (anomaly probability)
    severity: str,            # "HIGH" / "MEDIUM" / "LOW"
    top_features: list[tuple[str, float]],  # [(name, score), ...]
    attack_type: str = "Unknown",
) -> str:
    """
    Generate a plain-English threat explanation for a single prediction.

    Sends only the compact summarised context to Granite (not the raw record).
    Cached by (predicted_class, confidence_bucket, severity, top_feature_names).
    """
    # Build a normalised cache key (confidence bucketed to 5% intervals)
    conf_bucket = round(confidence * 20) / 20  # rounds to nearest 0.05
    feat_names  = [f[0] for f in (top_features or [])[:5]]
    cache_payload = {
        "fn": "explain",
        "cls": predicted_class,
        "conf": conf_bucket,
        "sev": severity,
        "feats": feat_names,
        "attack": attack_type,
    }
    key = _cache_key(cache_payload)
    cached = _cache_get(key)
    if cached:
        logger.info("explain_detection: cache hit (key=%s)", key[:8])
        return cached + "\n\n*(Result served from cache)*"

    if not _ibm_available():
        return (
            "⚠️ IBM watsonx.ai not configured. "
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable AI explanations."
        )

    # Format top features compactly
    feat_lines = "\n".join(
        f"  {i+1}. {name.replace('cat__','').replace('num__','')}: {score:.4f}"
        for i, (name, score) in enumerate((top_features or [])[:5])
    )
    if not feat_lines:
        feat_lines = "  (feature details unavailable)"

    prompt = f"""You are a cybersecurity analyst assistant in a SOC (Security Operations Center).
Explain the following network intrusion detection result to a security analyst.

RULES:
- Do NOT change the ML verdict. It is final.
- Use hedged language: "may indicate", "suggests", "could be consistent with".
- Do NOT provide attack instructions or CVE numbers.
- Write in professional SOC-report style.
- Keep under 250 words.

DETECTION RESULT:
  Verdict: {predicted_class.upper()}
  Attack Category: {attack_type}
  Confidence: {confidence:.1%}
  Severity: {severity}

TOP CONTRIBUTING FEATURES (ML model output):
{feat_lines}

Write exactly 3 short paragraphs:
1. What the ML model detected and why these features are suspicious.
2. What type of network activity this may indicate and its potential security impact.
3. Analyst advisory: what this tool is, that human review is required.

Do not start with "I" or "As an AI". Start directly with the finding.
"""

    try:
        raw = _call_granite(prompt, max_new_tokens=400, temperature=0.3)
        result = sanitise_granite_output(raw, ml_verdict=predicted_class)
        _cache_set(key, result)
        return result
    except OutputGuardrailError as exc:
        return f"⚠️ AI explanation blocked by output guardrail: {exc}"
    except Exception as exc:
        logger.error("explain_detection error: %s", exc)
        return f"⚠️ IBM watsonx.ai error: {exc}"


# ── Feature 2: AI Mitigation Advisor ──────────────────────────────────────────

def recommend_mitigations(
    *,
    attack_type: str,         # e.g. "DoS", "Probe", "R2L", "U2R", "Unknown"
    severity: str,            # "HIGH" / "MEDIUM" / "LOW"
    confidence: float,        # 0.0–1.0
) -> str:
    """
    Generate AI-powered mitigation recommendations.

    Cached by (attack_type, severity) — confidence does not affect advice.
    """
    cache_payload = {
        "fn": "mitigate",
        "attack": attack_type,
        "severity": severity,
    }
    key = _cache_key(cache_payload)
    cached = _cache_get(key)
    if cached:
        logger.info("recommend_mitigations: cache hit (key=%s)", key[:8])
        return cached + "\n\n*(Result served from cache)*"

    if not _ibm_available():
        return (
            "⚠️ IBM watsonx.ai not configured. "
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable AI recommendations."
        )

    prompt = f"""You are a senior cybersecurity analyst providing mitigation guidance.

RULES:
- Be concise and actionable. Use bullet points.
- Do NOT provide attack instructions or exploit code.
- Focus on defensive actions only.
- Tailor advice to the specific attack type and severity.
- Keep under 300 words total.

INCIDENT CONTEXT:
  Attack Type: {attack_type}
  Severity: {severity}
  Detection Confidence: {confidence:.1%}

Provide structured mitigation guidance with these exact sections:

## Immediate Containment
(2-3 immediate actions to contain the threat)

## Monitoring Recommendations
(2-3 specific monitoring steps)

## Security Best Practices
(2-3 preventive hardening steps relevant to this attack type)

## Escalation Guidance
(When and to whom to escalate based on this severity level)
"""

    try:
        raw = _call_granite(prompt, max_new_tokens=450, temperature=0.2)
        result = sanitise_granite_output(raw, ml_verdict="anomaly")
        _cache_set(key, result)
        return result
    except OutputGuardrailError as exc:
        return f"⚠️ Mitigation advice blocked by output guardrail: {exc}"
    except Exception as exc:
        logger.error("recommend_mitigations error: %s", exc)
        return f"⚠️ IBM watsonx.ai error: {exc}"


# ── Feature 3: Executive Incident Report ──────────────────────────────────────

def generate_incident_report(
    *,
    total_records: int,
    attacks_detected: int,
    severity_counts: dict,     # {"HIGH": n, "MEDIUM": n, "LOW": n}
    top_attack_categories: list[tuple[str, int]],  # [(category, count), ...]
    scan_duration_s: float = 0.0,
    scan_timestamp: str = "",
) -> str:
    """
    Generate an executive-grade incident report.

    Sends only aggregate statistics — no raw records.
    NOT cached (reports are time-sensitive and should always be fresh).
    """
    if not _ibm_available():
        return (
            "⚠️ IBM watsonx.ai not configured. "
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable report generation."
        )

    normal = total_records - attacks_detected
    attack_rate = attacks_detected / max(total_records, 1) * 100
    ts = scan_timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Format top attack categories
    cat_lines = "\n".join(
        f"  - {cat}: {cnt} detections"
        for cat, cnt in (top_attack_categories or [])[:5]
    )
    if not cat_lines:
        cat_lines = "  - Anomalous traffic (unclassified)"

    high   = severity_counts.get("HIGH", 0)
    medium = severity_counts.get("MEDIUM", 0)
    low    = severity_counts.get("LOW", 0)

    prompt = f"""You are a cybersecurity executive report writer for a SOC team.
Generate a professional executive incident report based on the scan statistics below.

RULES:
- Use only the statistics provided. Do NOT invent numbers.
- Write in professional enterprise security report style.
- Use hedged language where appropriate.
- Do NOT include attack instructions.
- Structure the report with the exact section headers below.
- Keep under 500 words total.

SCAN STATISTICS:
  Scan Timestamp: {ts}
  Total Records Analysed: {total_records:,}
  Normal Traffic: {normal:,}
  Attacks / Anomalies Detected: {attacks_detected:,} ({attack_rate:.1f}%)
  Severity Breakdown:
    HIGH:   {high}
    MEDIUM: {medium}
    LOW:    {low}
  Top Threat Categories:
{cat_lines}

Write the report with these exact section headers:

## Executive Summary
## Risk Assessment
## Key Findings
## Top Threats
## Mitigation Recommendations
## Conclusion
"""

    try:
        raw = _call_granite(prompt, max_new_tokens=600, temperature=0.25)
        # Reports are about aggregate data; use "normal" verdict for guardrail consistency
        return sanitise_granite_output(raw, ml_verdict="normal")
    except OutputGuardrailError as exc:
        return f"⚠️ Report generation blocked by output guardrail: {exc}"
    except Exception as exc:
        logger.error("generate_incident_report error: %s", exc)
        return f"⚠️ IBM watsonx.ai error: {exc}"


# ── Feature 4: Security Insights Panel ────────────────────────────────────────

def generate_security_insights(
    *,
    total_records: int,
    attacks_detected: int,
    top_attack_categories: list[tuple[str, int]],
    highest_confidence: float,
    highest_severity: str,
    normal_pct: float,
    anomaly_pct: float,
) -> str:
    """
    Generate short analyst-focused security observations.

    Sends only aggregate statistics.
    Cached by the aggregate statistics (rounded).
    """
    # Round anomaly_pct to nearest 1% for cache stability
    anom_bucket = round(anomaly_pct * 100)
    top_cat     = top_attack_categories[0][0] if top_attack_categories else "Unknown"
    cache_payload = {
        "fn": "insights",
        "total": total_records,
        "attacks": attacks_detected,
        "top_cat": top_cat,
        "anom_bucket": anom_bucket,
        "high_sev": highest_severity,
    }
    key = _cache_key(cache_payload)
    cached = _cache_get(key)
    if cached:
        logger.info("generate_security_insights: cache hit (key=%s)", key[:8])
        return cached + "\n\n*(Result served from cache)*"

    if not _ibm_available():
        return (
            "⚠️ IBM watsonx.ai not configured. "
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable Security Insights."
        )

    cat_lines = "\n".join(
        f"  - {cat}: {cnt} detections"
        for cat, cnt in (top_attack_categories or [])[:5]
    )
    if not cat_lines:
        cat_lines = "  - No categorised threats"

    prompt = f"""You are a SOC analyst providing concise tactical security observations.

RULES:
- Base observations ONLY on the statistics provided. Do NOT invent data.
- Each observation must be a single sentence.
- Do NOT provide attack instructions.
- Use professional SOC language.
- Keep under 200 words total.

AGGREGATE SCAN STATISTICS:
  Total Records: {total_records:,}
  Attacks Detected: {attacks_detected:,} ({anomaly_pct:.1%})
  Highest Detection Confidence: {highest_confidence:.1%}
  Highest Severity Observed: {highest_severity}
  Top Threat Categories:
{cat_lines}

Write exactly 4 short analyst observations using these labels:

🔴 Most Common Attack Type:
⚠️ Highest Risk Finding:
📈 Emerging Trend:
🎯 Recommended Analyst Focus:
"""

    try:
        raw = _call_granite(prompt, max_new_tokens=250, temperature=0.3)
        result = sanitise_granite_output(raw, ml_verdict="normal")
        _cache_set(key, result)
        return result
    except OutputGuardrailError as exc:
        return f"⚠️ Insights blocked by output guardrail: {exc}"
    except Exception as exc:
        logger.error("generate_security_insights error: %s", exc)
        return f"⚠️ IBM watsonx.ai error: {exc}"


# ── Attack type classifier (local, no Granite) ────────────────────────────────

def classify_attack_type(prediction: dict, record: dict) -> str:
    """
    Return the attack category from the 5-class ML verdict.
    If the verdict is already one of the 5 classes, return it directly.
    Falls back to a feature-heuristic for legacy binary predictions.

    Returns one of: "DoS", "Probe", "R2L", "U2R", "Normal"
    """
    verdict = prediction.get("verdict", "Normal")

    # 5-class verdict: pass through directly
    if verdict in ("Normal", "DoS", "Probe", "R2L", "U2R"):
        return verdict

    # Legacy binary fallback (verdict == "normal" / "anomaly")
    if verdict in ("normal",):
        return "Normal"

    # Binary anomaly → feature-based heuristic
    top_feats = {name for name, _ in (prediction.get("top_features") or [])}
    rec = record if isinstance(record, dict) else {}

    if (
        rec.get("serror_rate", 0) > 0.5
        or rec.get("count", 0) > 200
        or rec.get("dst_host_serror_rate", 0) > 0.5
        or any("serror" in f for f in top_feats)
    ):
        return "DoS"

    if (
        rec.get("diff_srv_rate", 0) > 0.5
        or rec.get("dst_host_diff_srv_rate", 0) > 0.3
        or any("diff_srv" in f for f in top_feats)
    ):
        return "Probe"

    if (
        rec.get("num_failed_logins", 0) > 0
        or rec.get("root_shell", 0) == 1
        or rec.get("num_compromised", 0) > 0
        or any(f in top_feats for f in ["num_failed_logins", "root_shell", "num_compromised"])
    ):
        if rec.get("root_shell", 0) == 1 or rec.get("su_attempted", 0) == 1:
            return "U2R"
        return "R2L"

    return "DoS"  # default for unknown anomaly


# ── Severity scorer (local, no Granite) ───────────────────────────────────────

def score_severity(verdict: str, confidence: float) -> str:
    """
    Compute severity level locally from verdict + confidence.
    HIGH   → attack class with confidence ≥ 0.85
    MEDIUM → attack class with confidence < 0.85
    LOW    → Normal traffic
    """
    if verdict in ("Normal", "normal"):
        return "LOW"
    return "HIGH" if confidence >= 0.85 else "MEDIUM"
