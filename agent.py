"""
agent.py – NetGuard AI agentic planner
-----------------------------------------
Granite acts as the planner/orchestrator.  For each analyst request the agent:

  1. Chooses which tools to call (predict, batch_scan, explain, recommend).
  2. Calls those tools in the right order.
  3. Collects the results and asks Granite to synthesise a final answer.

Design principles:
  - The ML classifier is the sole source of truth for the verdict.
  - Granite may ONLY explain; it cannot change the verdict.
  - All inputs pass through guardrails before tool invocation.
  - All Granite outputs pass through output guardrails.
  - An audit log entry is written for every prediction.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

import pandas as pd
from dotenv import load_dotenv

from granite_analyst import (
    cache_stats,
    classify_attack_type,
    explain_detection,
    generate_incident_report,
    generate_security_insights,
    recommend_mitigations,
    reset_token_usage,
    score_severity,
    token_usage_stats,
)
from guardrails import InputValidationError, OutputGuardrailError, validate_free_text
from tools import batch_scan, explain_alert, predict_record, recommend_action

load_dotenv()
logger = logging.getLogger(__name__)

AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG", "./audit_log.jsonl"))


# ── Audit log ─────────────────────────────────────────────────────────────────

def _write_audit(entry: dict) -> None:
    """Append a JSON line to the audit log. No raw sensitive data is stored."""
    try:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.warning("Audit log write failed: %s", exc)


def _audit_prediction(prediction: dict, record_hash: str = "N/A") -> None:
    """Write a single prediction event to the audit log."""
    prob = prediction.get("probability", 0.0)
    _write_audit({
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "event":          "prediction",
        "verdict":        prediction.get("verdict"),
        "probability":    round(prob, 4),
        "model_version":  prediction.get("model_version", "unknown"),
        "source":         prediction.get("source"),
        "record_hash":    record_hash,   # hash only, not raw data
        "low_confidence": prob < 0.6,
    })


# ── Agent ─────────────────────────────────────────────────────────────────────

class NetGuardAgent:
    """
    Lightweight agentic loop.  Granite acts as planner + explainer.
    Tools are deterministic Python functions; Granite never controls the verdict.
    """

    # Tool registry: maps tool name -> callable
    TOOLS = {
        "predict_record":   predict_record,
        "batch_scan":       batch_scan,
        "explain_alert":    explain_alert,
        "recommend_action": recommend_action,
    }

    def __init__(self):
        self._ibm_available = self._check_ibm_credentials()

    @staticmethod
    def _check_ibm_credentials() -> bool:
        api_key    = os.getenv("WATSONX_API_KEY", "")
        project_id = os.getenv("WATSONX_PROJECT_ID", "")
        return bool(api_key and project_id
                    and api_key != "your_ibm_cloud_api_key_here"
                    and project_id != "your_watsonx_project_id_here")

    # ── Single-record analysis ─────────────────────────────────────────────────

    def analyse_record(self, record: Union[dict, pd.Series]) -> dict:
        """
        Full agentic pipeline for a single network record.

        Returns
        -------
        dict with keys: verdict, probability, top_features, explanation,
                        recommendation, model_version, ibm_available
        """
        start = time.monotonic()

        # Step 1 – Predict (ML, deterministic)
        try:
            prediction = predict_record(record)
        except (InputValidationError, FileNotFoundError) as exc:
            return {"error": str(exc)}

        # Audit
        import hashlib
        rec_str  = json.dumps(record if isinstance(record, dict) else record.to_dict(), sort_keys=True)
        rec_hash = hashlib.sha256(rec_str.encode()).hexdigest()[:16]
        _audit_prediction(prediction, record_hash=rec_hash)

        # Step 2 – Explain (Granite, optional)
        explanation = ""
        if self._ibm_available:
            explanation = explain_alert(
                record     = record,
                prediction = prediction,
                top_features = prediction.get("top_features", []),
            )
        else:
            explanation = (
                "IBM watsonx.ai not configured. "
                "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env to enable "
                "Granite explanations."
            )

        # Step 3 – Recommend (deterministic)
        recommendation = recommend_action(prediction)

        elapsed = round(time.monotonic() - start, 2)
        logger.info(
            "analyse_record: verdict=%s prob=%.3f elapsed=%.2fs",
            prediction["verdict"], prediction["probability"], elapsed,
        )

        return {
            "verdict":       prediction["verdict"],
            "probability":   prediction["probability"],
            "top_features":  prediction["top_features"],
            "explanation":   explanation,
            "recommendation": recommendation,
            "model_version": prediction.get("model_version", "unknown"),
            "ibm_available": self._ibm_available,
            "elapsed_s":     elapsed,
        }

    # ── Batch analysis ─────────────────────────────────────────────────────────

    def analyse_batch(self, data: Union[bytes, str, pd.DataFrame]) -> dict:
        """
        Full agentic pipeline for a CSV / DataFrame.

        Returns the batch_scan result dict plus a Granite summary
        (if IBM credentials are available).
        """
        start = time.monotonic()

        # Step 1 – Batch predict
        try:
            scan_result = batch_scan(data)
        except (InputValidationError, FileNotFoundError) as exc:
            return {"error": str(exc)}

        summary = scan_result["summary"]

        # Audit the batch event (counts only, no raw data)
        _write_audit({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event":     "batch_scan",
            "total":     summary["total"],
            "normal":    summary.get("normal", 0),
            "anomaly":   summary.get("anomaly", 0),
            "dos":       summary.get("dos", 0),
            "probe":     summary.get("probe", 0),
            "r2l":       summary.get("r2l", 0),
            "u2r":       summary.get("u2r", 0),
        })

        # Step 2 – Granite batch summary (optional)
        batch_summary_text = ""
        if self._ibm_available:
            batch_summary_text = self._granite_batch_summary(summary)
        else:
            anomaly = summary.get("anomaly", 0)
            normal  = summary.get("normal", 0)
            batch_summary_text = (
                f"Batch scan complete: {summary['total']} records analysed, "
                f"{anomaly} attacks detected "
                f"(DoS: {summary.get('dos',0)}, Probe: {summary.get('probe',0)}, "
                f"R2L: {summary.get('r2l',0)}, U2R: {summary.get('u2r',0)}), "
                f"{normal} normal. "
                "Enable IBM watsonx.ai for a detailed AI summary."
            )

        elapsed = round(time.monotonic() - start, 2)
        logger.info(
            "analyse_batch: total=%d anomaly=%d elapsed=%.2fs",
            summary["total"], summary["anomaly"], elapsed,
        )

        scan_result["batch_summary"] = batch_summary_text
        scan_result["ibm_available"] = self._ibm_available
        scan_result["elapsed_s"]     = elapsed
        return scan_result

    def _granite_batch_summary(self, summary: dict) -> str:
        """Ask Granite to summarise a batch scan result in plain English."""
        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        api_key    = os.getenv("WATSONX_API_KEY", "")
        project_id = os.getenv("WATSONX_PROJECT_ID", "")
        url        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

        total   = summary["total"]
        anomaly = summary.get("anomaly", 0)
        normal  = summary.get("normal", 0)
        dos     = summary.get("dos", 0)
        probe   = summary.get("probe", 0)
        r2l     = summary.get("r2l", 0)
        u2r     = summary.get("u2r", 0)
        pct     = anomaly / total * 100 if total > 0 else 0

        prompt = f"""You are a network security assistant summarising a batch intrusion-detection scan.

RULES:
- Do NOT invent statistics. Use only the numbers provided.
- Use hedged language: "may indicate", "suggests", etc.
- Do NOT provide attack instructions or CVE references.
- Keep the response under 150 words.

SCAN RESULTS:
- Total records analysed: {total}
- Normal traffic: {normal}
- Total attacks detected: {anomaly} ({pct:.1f}%)
  - DoS: {dos}
  - Probe: {probe}
  - R2L: {r2l}
  - U2R: {u2r}

Write a 2-sentence summary for the security team, noting the attack breakdown and
recommending whether to escalate to the IR team.
"""

        try:
            credentials = Credentials(api_key=api_key, url=url)
            client      = APIClient(credentials=credentials)
            model       = ModelInference(
                model_id   = "ibm/granite-4-h-small",
                api_client = client,
                project_id = project_id,
                params     = {"max_new_tokens": 200, "temperature": 0.2},
            )
            response     = model.generate(prompt=prompt)
            result_block = response.get("results", [{}])[0]
            raw          = result_block.get("generated_text", "")
            # Track token usage
            from granite_analyst import _record_token_usage
            _record_token_usage(
                result_block.get("input_token_count", 0),
                result_block.get("generated_token_count", 0),
            )
            # Treat the batch summary as "normal" for guardrail purposes
            # (it's about counts, not a single-record verdict)
            from guardrails import sanitise_granite_output
            return sanitise_granite_output(raw, ml_verdict="normal")
        except OutputGuardrailError as exc:
            return f"⚠️ AI summary blocked by guardrail: {exc}"
        except Exception as exc:
            logger.error("Granite batch summary error: %s", exc)
            return (
                f"Batch scan complete: {total} records, "
                f"{anomaly} anomalies ({pct:.1f}%). "
                f"AI summary unavailable: {exc}"
            )

    # ── Free-text query (optional analyst chat) ───────────────────────────────

    def handle_query(self, text: str) -> str:
        """
        Handle a free-text analyst question (not tied to a specific record).
        Passes through input guardrails, then asks Granite.
        Returns a plain-string answer.
        """
        try:
            safe_text = validate_free_text(text, field_name="analyst query")
        except InputValidationError as exc:
            return f"⚠️ Input blocked: {exc}"

        if not self._ibm_available:
            return (
                "IBM watsonx.ai is not configured. "
                "Please set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env."
            )

        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        from guardrails import sanitise_granite_output

        api_key    = os.getenv("WATSONX_API_KEY", "")
        project_id = os.getenv("WATSONX_PROJECT_ID", "")
        url        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

        prompt = f"""You are a network security assistant for the NetGuard AI system.
Answer the following analyst question about network intrusion detection.
Do NOT provide attack instructions. Use clear, professional language.
Keep your answer under 200 words.

Question: {safe_text}
"""
        try:
            credentials = Credentials(api_key=api_key, url=url)
            client      = APIClient(credentials=credentials)
            model       = ModelInference(
                model_id   = "ibm/granite-4-h-small",
                api_client = client,
                project_id = project_id,
                params     = {"max_new_tokens": 300, "temperature": 0.4},
            )
            response     = model.generate(prompt=prompt)
            result_block = response.get("results", [{}])[0]
            raw          = result_block.get("generated_text", "")
            in_tok  = result_block.get("input_token_count", 0)
            out_tok = result_block.get("generated_token_count", 0)
            from granite_analyst import _record_token_usage, _audit_granite_call
            _record_token_usage(in_tok, out_tok)
            _audit_granite_call("handle_query", in_tok, out_tok)
            return sanitise_granite_output(raw, ml_verdict="normal")
        except OutputGuardrailError as exc:
            return f"⚠️ Response blocked by guardrail: {exc}"
        except Exception as exc:
            logger.error("Granite query error: %s", exc)
            return f"⚠️ IBM watsonx.ai error: {exc}"


    # ── AI SOC Analyst methods ─────────────────────────────────────────────────
    # These are called ONLY on explicit user button click (never auto-triggered).

    def ai_explain_detection(self, prediction: dict, record: dict) -> dict:
        """
        Feature 1 – AI Threat Explanation.
        Classify attack type and severity locally, then call Granite.

        Returns dict with keys: explanation, attack_type, severity, ibm_available
        """
        attack_type = classify_attack_type(prediction, record)
        severity    = score_severity(prediction["verdict"], prediction["probability"])

        explanation = explain_detection(
            predicted_class = prediction["verdict"],
            confidence      = prediction["probability"],
            severity        = severity,
            top_features    = prediction.get("top_features", []),
            attack_type     = attack_type,
        )
        return {
            "explanation":    explanation,
            "attack_type":    attack_type,
            "severity":       severity,
            "ibm_available":  self._ibm_available,
        }

    def ai_recommend_mitigations(self, prediction: dict, record: dict) -> dict:
        """
        Feature 2 – AI Mitigation Advisor.
        Classify locally, then call Granite for actionable guidance.

        Returns dict with keys: mitigations, attack_type, severity, ibm_available
        """
        attack_type = classify_attack_type(prediction, record)
        severity    = score_severity(prediction["verdict"], prediction["probability"])

        mitigations = recommend_mitigations(
            attack_type = attack_type,
            severity    = severity,
            confidence  = prediction["probability"],
        )
        return {
            "mitigations":   mitigations,
            "attack_type":   attack_type,
            "severity":      severity,
            "ibm_available": self._ibm_available,
        }

    def ai_generate_report(self, batch_result: dict) -> dict:
        """
        Feature 3 – Executive Incident Report.
        Compute all aggregates locally, then call Granite for the narrative.

        Returns dict with keys: report, stats, ibm_available
        """
        predictions = batch_result.get("predictions", [])
        summary     = batch_result.get("summary", {})

        total    = summary.get("total", 0)
        attacks  = summary.get("anomaly", 0)

        # Compute severity counts locally (any non-Normal verdict is an attack)
        high   = sum(1 for p in predictions if p["verdict"] != "Normal" and p["probability"] >= 0.85)
        medium = sum(1 for p in predictions if p["verdict"] != "Normal" and p["probability"] <  0.85)
        low    = summary.get("normal", 0)

        # Tally attack categories directly from 5-class verdicts
        from collections import Counter
        cat_counter: Counter = Counter()
        for p in predictions:
            if p["verdict"] != "Normal":
                cat_counter[p["verdict"]] += 1

        top_categories = cat_counter.most_common(5)

        stats = {
            "total":          total,
            "attacks":        attacks,
            "high":           high,
            "medium":         medium,
            "low":            low,
            "top_categories": top_categories,
        }

        report = generate_incident_report(
            total_records         = total,
            attacks_detected      = attacks,
            severity_counts       = {"HIGH": high, "MEDIUM": medium, "LOW": low},
            top_attack_categories = top_categories,
        )
        return {
            "report":        report,
            "stats":         stats,
            "ibm_available": self._ibm_available,
        }

    def ai_security_insights(self, batch_result: dict) -> dict:
        """
        Feature 4 – Security Insights Panel.
        Aggregate stats locally, then call Granite for short observations.

        Returns dict with keys: insights, ibm_available
        """
        predictions = batch_result.get("predictions", [])
        summary     = batch_result.get("summary", {})

        total   = summary.get("total", 1)
        attacks = summary.get("anomaly", 0)

        anomaly_pct = attacks / max(total, 1)
        normal_pct  = 1.0 - anomaly_pct

        # Highest confidence
        anomaly_preds = [p for p in predictions if p["verdict"] != "Normal"]
        highest_conf  = max((p["probability"] for p in anomaly_preds), default=0.0)
        highest_sev   = score_severity("anomaly", highest_conf) if anomaly_preds else "LOW"

        # Tally attack categories directly from 5-class verdicts
        from collections import Counter
        cat_counter: Counter = Counter()
        for p in anomaly_preds:
            cat_counter[p["verdict"]] += 1
        top_cats = cat_counter.most_common(5)

        insights = generate_security_insights(
            total_records          = total,
            attacks_detected       = attacks,
            top_attack_categories  = top_cats,
            highest_confidence     = highest_conf,
            highest_severity       = highest_sev,
            normal_pct             = normal_pct,
            anomaly_pct            = anomaly_pct,
        )
        return {
            "insights":      insights,
            "ibm_available": self._ibm_available,
        }

    def ai_cache_stats(self) -> dict:
        """Return current Granite response cache and token usage statistics."""
        stats = cache_stats()
        stats.update(token_usage_stats())
        return stats

    def ai_reset_token_usage(self) -> None:
        """Reset the cumulative token usage counters to zero."""
        reset_token_usage()


# ── Module-level convenience singleton ────────────────────────────────────────
_agent = None


def get_agent() -> NetGuardAgent:
    """Return the module-level NetGuardAgent singleton."""
    global _agent
    if _agent is None:
        _agent = NetGuardAgent()
    return _agent
