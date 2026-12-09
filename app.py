"""
app.py – NetGuard AI Streamlit UI
-----------------------------------
Three-tab interface:
  Tab 1 – Single-record analysis (manual form or sample selector)
  Tab 2 – CSV batch scan
  Tab 3 – Self-Test (offline model validation, no Granite)

Shows verdict badge, probability, top features, Granite explanation, and
recommended actions. Falls back gracefully if IBM is unavailable.

AI Security Analyst module (IBM Granite):
  🧠 Explain Detection      – per-prediction AI threat explanation
  🛡 Recommended Actions    – AI mitigation advisor
  📑 Generate Incident Report – executive AI report + PDF export
  📊 Security Insights       – aggregate AI observations

Run:  streamlit run app.py
"""

import base64
import datetime
import io
import json
import os
import textwrap
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "NetGuard AI – Network Intrusion Detection",
    page_icon  = "🛡️",
    layout     = "wide",
)
st.markdown(f"<style>{Path('style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("""
<div class="ng-hero">
  <h1>🛡️ NetGuard AI</h1>
  <span class="live">LIVE · Network Intrusion Monitor</span>
</div>""", unsafe_allow_html=True)

# ── Load agent (lazy, cached) ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def _get_agent():
    from agent import get_agent
    return get_agent()


@st.cache_data(show_spinner=False)
def _load_metadata() -> dict:
    meta_path = Path(os.getenv("MODEL_DIR", "./model")) / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {}


# 5-class verdict colours and icons
_VERDICT_STYLE: dict = {
    "Normal": ("#2e7d32", "✅ NORMAL"),
    "DoS":    ("#b71c1c", "🚨 DoS ATTACK"),
    "Probe":  ("#e65100", "🔎 PROBE / SCAN"),
    "R2L":    ("#6a1b9a", "🔑 R2L ATTACK"),
    "U2R":    ("#880e4f", "💀 U2R PRIVILEGE ESCALATION"),
}


# ── Helper: verdict badge ─────────────────────────────────────────────────────
def _verdict_badge(verdict: str, probability: float) -> str:
    color, label = _VERDICT_STYLE.get(verdict, ("#d32f2f", f"🚨 {verdict.upper()}"))
    pct = f"{probability:.1%}"
    return (
        f'<div style="display:inline-block;padding:8px 18px;border-radius:6px;'
        f'background:{color};color:#fff;font-size:1.1rem;font-weight:bold;">'
        f'{label} &nbsp;|&nbsp; Confidence: {pct}</div>'
    )


def _severity_badge(severity: str) -> str:
    colors = {"HIGH": "#b71c1c", "MEDIUM": "#e65100", "LOW": "#1b5e20"}
    color  = colors.get(severity, "#424242")
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:4px;'
        f'background:{color};color:#fff;font-size:0.85rem;font-weight:bold;">'
        f'{severity}</span>'
    )


# ── Helper: feature bar chart ─────────────────────────────────────────────────
def _feature_chart(top_features: list) -> go.Figure:
    if not top_features:
        return None
    names  = [f[0].replace("cat__", "").replace("num__", "") for f in top_features]
    scores = [f[1] for f in top_features]
    fig = go.Figure(go.Bar(
        x          = scores,
        y          = names,
        orientation= "h",
        marker_color = "#1565c0",
    ))
    fig.update_layout(
        title      = "Top Contributing Features",
        xaxis_title= "Importance × Activation",
        yaxis      = dict(autorange="reversed"),
        height     = 280,
        margin     = dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ── Helper: batch counts chart ────────────────────────────────────────────────
def _batch_chart(summary: dict) -> go.Figure:
    # Build per-class slices; collapse zero-count classes for readability
    class_data = [
        ("Normal", summary.get("normal", 0), "#2e7d32"),
        ("DoS",    summary.get("dos",    0), "#b71c1c"),
        ("Probe",  summary.get("probe",  0), "#e65100"),
        ("R2L",    summary.get("r2l",    0), "#6a1b9a"),
        ("U2R",    summary.get("u2r",    0), "#880e4f"),
    ]
    labels = [c[0] for c in class_data if c[1] > 0]
    values = [c[1] for c in class_data if c[1] > 0]
    colors = [c[2] for c in class_data if c[1] > 0]

    fig = go.Figure(go.Pie(
        labels        = labels,
        values        = values,
        marker_colors = colors,
        hole          = 0.4,
    ))
    fig.update_layout(
        title  = f"Scan Results – {summary['total']} records",
        height = 300,
        margin = dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ── Helper: severity distribution chart ───────────────────────────────────────
def _severity_chart(high: int, medium: int, low: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x = ["HIGH", "MEDIUM", "LOW (Normal)"],
        y = [high, medium, low],
        marker_color = ["#b71c1c", "#e65100", "#2e7d32"],
    ))
    fig.update_layout(
        title  = "Severity Distribution",
        height = 250,
        margin = dict(l=10, r=10, t=40, b=10),
        yaxis_title = "Count",
    )
    return fig


# ── Helper: AI card styled container ─────────────────────────────────────────
def _ai_card_header(icon: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<div style="font-size:0.8rem;color:#57606a;margin-top:2px;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""<div style="border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;
        background:#f7f8fa;margin-bottom:8px;">
        <span style="font-size:1.3rem;">{icon}</span>
        <span style="font-size:1.05rem;font-weight:600;margin-left:8px;color:#1f2328;">{title}</span>
        {sub_html}
        </div>""",
        unsafe_allow_html=True,
    )


# ── Helper: generate PDF bytes from markdown text ─────────────────────────────
def _report_to_pdf_bytes(report_text: str, stats: dict) -> bytes:
    """
    Build a simple HTML document and encode it as a downloadable file.
    Pure-Python, no external binaries needed.
    We embed everything in an HTML file that the browser can print-to-PDF.
    """
    total   = stats.get("total", 0)
    attacks = stats.get("attacks", 0)
    high    = stats.get("high", 0)
    medium  = stats.get("medium", 0)
    low     = stats.get("low", 0)

    # Convert markdown headers to HTML
    html_body = ""
    for line in report_text.splitlines():
        line = line.rstrip()
        if line.startswith("## "):
            html_body += f"<h2>{line[3:]}</h2>\n"
        elif line.startswith("# "):
            html_body += f"<h1>{line[2:]}</h1>\n"
        elif line.startswith("- ") or line.startswith("* "):
            html_body += f"<li>{line[2:]}</li>\n"
        elif line == "":
            html_body += "<br>\n"
        else:
            html_body += f"<p>{line}</p>\n"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>NetGuard AI – Incident Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 800px;
         margin: 40px auto; color: #1f2328; font-size: 14px; line-height: 1.6; }}
  h1   {{ color: #1565c0; border-bottom: 2px solid #1565c0; padding-bottom: 6px; }}
  h2   {{ color: #0d47a1; margin-top: 24px; }}
  li   {{ margin: 4px 0; }}
  .stats-table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  .stats-table th, .stats-table td {{
       border: 1px solid #e5e7eb; padding: 8px 12px; text-align: left; }}
  .stats-table th {{ background: #f7f8fa; font-weight: 600; }}
  .footer {{ margin-top: 40px; border-top: 1px solid #e5e7eb;
             padding-top: 10px; color: #57606a; font-size: 12px; }}
</style>
</head>
<body>
<h1>🛡️ NetGuard AI – Security Incident Report</h1>
<table class="stats-table">
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Total Records Scanned</td><td>{total:,}</td></tr>
  <tr><td>Attacks / Anomalies Detected</td><td>{attacks:,} ({attacks/max(total,1):.1%})</td></tr>
  <tr><td>HIGH Severity</td><td>{high}</td></tr>
  <tr><td>MEDIUM Severity</td><td>{medium}</td></tr>
  <tr><td>Normal Traffic (LOW)</td><td>{low:,}</td></tr>
</table>
{html_body}
<div class="footer">
  Generated by NetGuard AI · Powered by IBM Granite · For decision-support only.
  A qualified security analyst must review all findings before action.
</div>
</body>
</html>"""
    return html.encode("utf-8")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ NetGuard AI")
    st.markdown("**Network Intrusion Detection Agent**")
    st.divider()

    # ── View toggle ───────────────────────────────────────────────────────────
    _view_role = st.radio("👤 View", ["Analyst", "Manager"], horizontal=True, key="view_role")
    st.divider()

    meta = _load_metadata()
    if meta:
        st.markdown("### Model Info")
        st.markdown(f"- **Algorithm:** {meta.get('model_name', 'N/A')}")
        st.markdown(f"- **Version:** {meta.get('version', 'N/A')}")
        st.markdown(f"- **Best F1:** {meta.get('best_f1', 'N/A')}")
        st.markdown(f"- **Features:** {len(meta.get('feature_cols', []))}")
    else:
        st.warning("Model not trained yet. Run `python train.py` first.")

    st.divider()
    st.markdown("### IBM watsonx.ai")
    api_key = os.getenv("WATSONX_API_KEY", "")
    if api_key and api_key != "your_ibm_cloud_api_key_here":
        st.success("Connected ✓")
    else:
        st.error("Not configured – set .env")

    # Cache stats
    try:
        agent_instance = _get_agent()
        c_stats = agent_instance.ai_cache_stats()
        st.markdown("### 🗄️ AI Cache")
        st.caption(f"{c_stats['cached_entries']} / {c_stats['max_entries']} entries cached")
        if st.button("Clear AI Cache", key="clear_cache_btn"):
            from granite_analyst import _CACHE
            _CACHE.clear()
            st.success("Cache cleared.")
    except Exception:
        pass

    # Granite token usage
    _GRANITE_SESSION_BUDGET = 20_000
    try:
        from granite_analyst import _TOKEN_USAGE
        st.divider()
        st.markdown("### 📊 Granite Token Usage")
        calls        = _TOKEN_USAGE["api_calls"]
        in_tokens    = _TOKEN_USAGE["prompt_tokens"]
        out_tokens   = _TOKEN_USAGE["generated_tokens"]
        total_tokens = _TOKEN_USAGE["total_tokens"]
        st.caption(f"Calls: **{calls}**")
        st.caption(f"Input tokens: **{in_tokens:,}**")
        st.caption(f"Output tokens: **{out_tokens:,}**")
        budget_pct = total_tokens / _GRANITE_SESSION_BUDGET
        st.progress(min(budget_pct, 1.0), text=f"{total_tokens:,} / {_GRANITE_SESSION_BUDGET:,} tokens")
        if budget_pct >= 0.80:
            st.warning(
                f"⚠️ Token budget {budget_pct:.0%} used. "
                "Granite calls will be skipped at 100%."
            )
    except Exception:
        pass

    st.divider()
    st.markdown(
        "### ⚠️ Disclaimer\n"
        "_Decision-support tool for **education and demonstration** only. "
        "Not a replacement for professional security monitoring. "
        "A qualified analyst must review all alerts before taking action._"
    )
    st.divider()
    st.markdown(
        "### Ethics & Fairness\n"
        "- Dataset is based on KDD Cup 99 / NSL-KDD (synthetic, 1998–1999 traffic). "
        "It **may not reflect modern attack patterns**.\n"
        "- False positives and false negatives can occur.\n"
        "- **Human-in-the-loop** – the analyst makes the final decision.\n"
        "- No real personal data or IP addresses are stored."
    )


# ── Main title ────────────────────────────────────────────────────────────────
st.title("🛡️ NetGuard AI – Network Intrusion Detection Agent")
st.caption(
    "Powered by scikit-learn + IBM Granite 4 · "
    "Dataset: NSL-KDD (5-class: Normal, DoS, Probe, R2L, U2R)"
)

# ── Default sample records ────────────────────────────────────────────────────
SAMPLE_RECORDS = {
    "Normal HTTP": {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 232, "dst_bytes": 8153, "land": 0, "wrong_fragment": 0,
        "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 8, "srv_count": 8, "serror_rate": 0.0, "srv_serror_rate": 0.0,
        "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 9,
        "dst_host_srv_count": 9, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.11,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    },
    "DoS SYN Flood (anomaly)": {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0,
        "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 0,
        "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 511, "srv_count": 511, "serror_rate": 1.0, "srv_serror_rate": 1.0,
        "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 255,
        "dst_host_srv_count": 255, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 1.0,
        "dst_host_srv_serror_rate": 1.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    },
}

# ── Label mapping (mirrors train.py) ─────────────────────────────────────────
_ATTACK_TO_CLASS = {
    "normal": "Normal",
    "neptune": "DoS", "smurf": "DoS", "back": "DoS", "teardrop": "DoS",
    "pod": "DoS", "land": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}
_CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
_LABEL_COL   = "attack_type"
_FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]


def _self_test_load_data(data_dir: Path) -> tuple:
    """
    Return (df, filename, used_train_flag).
    Priority: KDDTest+.txt (hold-out) → KDDTrain+.txt (warn if used).
    """
    col_names  = _FEATURE_NAMES + [_LABEL_COL, "difficulty_level"]
    test_path  = data_dir / "KDDTest+.txt"
    train_path = data_dir / "KDDTrain+.txt"
    if test_path.exists():
        df = pd.read_csv(test_path, header=None, names=col_names)
        return df.drop(columns=["difficulty_level"]), test_path.name, False
    elif train_path.exists():
        df = pd.read_csv(train_path, header=None, names=col_names)
        return df.drop(columns=["difficulty_level"]), train_path.name, True
    raise FileNotFoundError(
        "No labeled data file found. Place KDDTest+.txt or KDDTrain+.txt in ./data/."
    )


def _self_test_map_labels(series: pd.Series) -> pd.Series:
    """Map raw attack_type strings to 5-class names (same logic as train.py)."""
    return series.str.strip().str.lower().map(
        lambda v: _ATTACK_TO_CLASS.get(v, "DoS")
    )


def _self_test_build_sample(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    """Stratified sample: up to n_per_class rows per 5-class group, shuffled."""
    parts = []
    for cls in _CLASS_NAMES:
        subset = df[df["_true_class"] == cls]
        take   = min(n_per_class, len(subset))
        if take:
            parts.append(subset.sample(n=take, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _self_test_html_report(
    model_file: str, data_file: str, sample_size: int, seed: int,
    accuracy: float, report_df: pd.DataFrame,
    cm_df: pd.DataFrame, misclassified: pd.DataFrame,
) -> str:
    """Build a self-contained HTML report for download."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mis_html = misclassified.head(20).to_html(index=False, border=1) if len(misclassified) else "<p>None</p>"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NetGuard AI – Self-Test Report</title>
<style>
  body{{font-family:sans-serif;max-width:900px;margin:40px auto;color:#1f2328;}}
  h1{{color:#1a237e;}} h2{{color:#283593;border-bottom:1px solid #ccc;}}
  table{{border-collapse:collapse;width:100%;margin-bottom:1em;}}
  th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left;}}
  th{{background:#e8eaf6;}} tr:nth-child(even){{background:#f5f5f5;}}
  .meta{{background:#f7f8fa;padding:12px 16px;border-radius:6px;margin-bottom:1em;}}
  .disc{{color:#c62828;border-left:4px solid #c62828;padding:8px 12px;}}
</style></head><body>
<h1>🛡️ NetGuard AI – Self-Test Report</h1>
<div class="meta">
  <strong>Generated:</strong> {ts}<br>
  <strong>Model file:</strong> {model_file}<br>
  <strong>Data file:</strong> {data_file}<br>
  <strong>Sample size:</strong> {sample_size} rows (stratified, seed={seed})<br>
  <strong>Overall accuracy:</strong> {accuracy:.2%}
</div>
<h2>Per-Class Metrics</h2>{report_df.to_html(index=True, border=1)}
<h2>Confusion Matrix</h2>{cm_df.to_html(border=1)}
<h2>First 20 Misclassified Rows</h2>{mis_html}
<h2>Disclaimer</h2>
<div class="disc">
  <p><strong>⚠️ Decision-support tool for education and demonstration only.</strong>
  Not a replacement for professional security monitoring.
  A qualified analyst must review all alerts before taking action.</p>
  <p>Small-sample results may not reflect real-world performance.
  Dataset is based on 1998–1999 lab traffic (NSL-KDD).</p>
</div>
</body></html>"""


def render_self_test() -> None:
    """Render the Self-Test tab – pure ML, no Granite calls."""
    st.subheader("🧪 Self-Test – Offline Model Validation")
    st.markdown(
        "Runs the **saved ML pipeline** against a stratified sample of labeled data "
        "and reports accuracy, per-class metrics, and a confusion matrix. "
        "**No Granite / token usage.**"
    )

    data_dir   = Path(os.getenv("DATA_DIR",  "./data"))
    model_dir  = Path(os.getenv("MODEL_DIR", "./model"))
    model_path = model_dir / "best_pipeline.joblib"

    # ── Controls ──────────────────────────────────────────────────────────────
    col_sl, col_sd = st.columns(2)
    with col_sl:
        n_per_class = st.slider("Rows per class", 5, 200, 20, 5, key="st_n")
    with col_sd:
        seed = st.number_input("Random seed", value=42, step=1, key="st_seed")

    if st.button("▶ Generate test sample and run test", type="primary", key="st_run"):
        # ── Pre-condition checks ──────────────────────────────────────────────
        if not model_path.exists():
            st.error(f"Model not found at `{model_path}`. Run `python train.py` first.")
            return
        try:
            df_full, data_file, used_train = _self_test_load_data(data_dir)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return
        if _LABEL_COL not in df_full.columns:
            st.error(f"Label column `{_LABEL_COL}` not found in {data_file}.")
            return
        if used_train:
            st.warning(
                f"⚠️ Using **{data_file}** (training data). "
                "Results are optimistic because this data was seen during training."
            )

        with st.spinner("Loading model and running predictions…"):
            # Map labels and build stratified sample
            df_full["_true_class"] = _self_test_map_labels(df_full[_LABEL_COL])
            sample   = _self_test_build_sample(df_full, int(n_per_class), int(seed))
            X_sample = sample[_FEATURE_NAMES]
            y_true   = sample["_true_class"].tolist()

            # Predict
            pipeline     = joblib.load(model_path)
            cls_to_idx   = {c: i for i, c in enumerate(_CLASS_NAMES)}
            y_true_int   = np.array([cls_to_idx[c] for c in y_true])
            y_pred_int   = pipeline.predict(X_sample)
            y_pred       = [_CLASS_NAMES[i] for i in y_pred_int]

            # Confidence (predict_proba may not exist on all estimators)
            try:
                proba_all  = pipeline.predict_proba(X_sample)
                confidence = proba_all[np.arange(len(y_pred_int)), y_pred_int]
                has_proba  = True
            except AttributeError:
                confidence = [None] * len(y_pred_int)
                has_proba  = False

            # Metrics
            correct  = [t == p for t, p in zip(y_true, y_pred)]
            accuracy = sum(correct) / len(correct)
            n_wrong  = len(correct) - sum(correct)

            # Per-class report
            report_dict = classification_report(
                y_true_int, y_pred_int,
                labels=list(range(len(_CLASS_NAMES))),
                target_names=_CLASS_NAMES,
                output_dict=True, zero_division=0,
            )
            report_df = pd.DataFrame(report_dict).T.round(3)

            # Confusion matrix
            cm    = confusion_matrix(y_true_int, y_pred_int, labels=list(range(len(_CLASS_NAMES))))
            cm_df = pd.DataFrame(cm, index=_CLASS_NAMES, columns=_CLASS_NAMES)

            # Row-level DataFrame
            rows_data = {"true_label": y_true, "predicted": y_pred, "correct": correct}
            if has_proba:
                rows_data["confidence"] = [round(float(c), 4) for c in confidence]
            df_rows       = pd.DataFrame(rows_data)
            misclassified = df_rows[~df_rows["correct"]].copy()

            # Persist to session state so reruns preserve results
            st.session_state["st_results"] = {
                "model_path":    str(model_path),
                "data_file":     data_file,
                "sample_size":   len(sample),
                "seed":          int(seed),
                "accuracy":      accuracy,
                "n_wrong":       n_wrong,
                "report_df":     report_df,
                "cm_df":         cm_df,
                "df_rows":       df_rows,
                "misclassified": misclassified,
                "y_pred":        y_pred,
            }

            # Audit log entry – no raw data stored
            try:
                from agent import _write_audit
                _write_audit({
                    "timestamp":   datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "event":       "self_test",
                    "sample_size": len(sample),
                    "accuracy":    round(accuracy, 4),
                    "seed":        int(seed),
                })
            except Exception:
                pass  # audit failure must not block the UI

    # ── Render results (always from session state) ────────────────────────────
    if "st_results" not in st.session_state:
        return

    r = st.session_state["st_results"]

    # Metric cards
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Sample size",  r["sample_size"])
    mc2.metric("Accuracy",     f"{r['accuracy']:.2%}")
    mc3.metric("Misclassified", r["n_wrong"])

    # Per-class table
    st.markdown("### Per-Class Precision / Recall / F1")
    st.dataframe(r["report_df"], use_container_width=True)

    # Confusion matrix
    st.markdown("### Confusion Matrix")
    st.dataframe(r["cm_df"], use_container_width=True)

    # Predicted class bar chart
    st.markdown("### Predicted Class Distribution")
    pred_counts = pd.Series(r["y_pred"]).value_counts().reindex(_CLASS_NAMES, fill_value=0)
    fig_bar = go.Figure(go.Bar(
        x=pred_counts.index.tolist(),
        y=pred_counts.values.tolist(),
        marker_color=["#2e7d32", "#b71c1c", "#e65100", "#6a1b9a", "#880e4f"],
    ))
    fig_bar.update_layout(xaxis_title="Predicted class", yaxis_title="Count",
                          margin=dict(t=20, b=20), height=300)
    st.plotly_chart(fig_bar, use_container_width=True)

    # Row-level expander
    with st.expander("📋 Row-Level Results"):
        st.dataframe(r["df_rows"], use_container_width=True, height=300)

    # Downloads
    dl1, dl2 = st.columns(2)
    with dl1:
        html_report = _self_test_html_report(
            r["model_path"], r["data_file"], r["sample_size"], r["seed"],
            r["accuracy"], r["report_df"], r["cm_df"], r["misclassified"],
        )
        st.download_button(
            "⬇️ Download HTML Report",
            data=html_report.encode(), file_name="netguard_selftest_report.html",
            mime="text/html", key="st_dl_html",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Row Results (CSV)",
            data=r["df_rows"].to_csv(index=False).encode(),
            file_name="netguard_selftest_rows.csv", mime="text/csv", key="st_dl_csv",
        )

    # Disclaimer
    st.caption(
        "⚠️ Disclaimer: Decision-support tool for education and demonstration only. "
        "Not a replacement for professional security monitoring. "
        "A qualified analyst must review all alerts before taking action. "
        "Small-sample results may not reflect real-world performance."
    )


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Single Record Analysis", "📊 CSV Batch Scan", "🧪 Self-Test"])


# ═══════════════════════════════════════════════════════════════
# TAB 1 – Single Record
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Analyse a Single Network Record")

    input_mode = st.radio(
        "Input method",
        ["Use sample record", "Enter values manually"],
        horizontal=True,
    )

    record = {}

    if input_mode == "Use sample record":
        sample_name = st.selectbox("Select sample", list(SAMPLE_RECORDS.keys()))
        record = SAMPLE_RECORDS[sample_name].copy()
        st.json(record, expanded=False)

    else:
        st.markdown("Fill in key fields (others default to 0 / 'SF'):")
        col1, col2, col3 = st.columns(3)

        with col1:
            duration = st.number_input("duration", min_value=0, value=0)
            protocol = st.selectbox("protocol_type", ["tcp", "udp", "icmp"])
            service  = st.selectbox("service", ["http", "ftp", "smtp", "ssh", "domain", "other"])
            flag     = st.selectbox("flag", ["SF", "S0", "S1", "REJ", "RSTO", "RSTOS0", "OTH"])

        with col2:
            src_bytes = st.number_input("src_bytes", min_value=0, value=100)
            dst_bytes = st.number_input("dst_bytes", min_value=0, value=1000)
            count     = st.number_input("count",     min_value=0, value=1)
            srv_count = st.number_input("srv_count", min_value=0, value=1)

        with col3:
            serror_rate     = st.slider("serror_rate",     0.0, 1.0, 0.0, 0.01)
            rerror_rate     = st.slider("rerror_rate",     0.0, 1.0, 0.0, 0.01)
            same_srv_rate   = st.slider("same_srv_rate",   0.0, 1.0, 1.0, 0.01)
            logged_in       = st.selectbox("logged_in",    [0, 1])

        # Build full record dict – defaults for omitted fields
        base = SAMPLE_RECORDS["Normal HTTP"].copy()
        base.update({
            "duration": duration, "protocol_type": protocol,
            "service": service, "flag": flag,
            "src_bytes": src_bytes, "dst_bytes": dst_bytes,
            "count": count, "srv_count": srv_count,
            "serror_rate": serror_rate, "srv_serror_rate": serror_rate,
            "rerror_rate": rerror_rate, "srv_rerror_rate": rerror_rate,
            "same_srv_rate": same_srv_rate, "logged_in": logged_in,
        })
        record = base

    if st.button("🔍 Analyse Record", type="primary", key="analyse_single"):
        with st.spinner("Running analysis…"):
            try:
                agent  = _get_agent()
                result = agent.analyse_record(record)
            except Exception as exc:
                st.error(f"Agent error: {exc}")
                st.stop()

        if "error" in result:
            st.error(result["error"])
        else:
            # Store in session state so AI buttons can access it
            st.session_state["single_result"] = result
            st.session_state["single_record"] = record

    # ── Render results (always from session state) ────────────────────────────
    if "single_result" in st.session_state:
        result = st.session_state["single_result"]
        record = st.session_state.get("single_record", {})

        if "error" not in result:
            _is_manager = st.session_state.get("view_role", "Analyst") == "Manager"

            # ── Verdict ──────────────────────────────────────────────────────
            st.markdown("### Verdict")
            st.markdown(
                _verdict_badge(result["verdict"], result["probability"]),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Source: ML Classifier · Model: {result['model_version']} · "
                f"Elapsed: {result['elapsed_s']}s"
            )

            # Task 1 – low-confidence warning
            if result["probability"] < 0.6:
                st.warning("⚠️ Low confidence – analyst review required")

            # ── Manager view: compact summary ─────────────────────────────────
            if _is_manager:
                from granite_analyst import score_severity
                _verdict_str  = result["verdict"]
                _prob_str     = f"{result['probability']:.1%}"
                _sev          = score_severity(_verdict_str, result["probability"])
                _sev_badge    = _severity_badge(_sev)
                _expl         = result.get("explanation", "")
                # Trim to two sentences for the manager summary
                _sentences    = [s.strip() for s in _expl.replace("\n", " ").split(".") if s.strip()]
                _summary_2    = ". ".join(_sentences[:2]) + ("." if _sentences[:2] else "")
                st.markdown(
                    f"**Verdict:** {_verdict_str} ({_prob_str}) &nbsp; "
                    f"**Severity:** {_sev_badge}",
                    unsafe_allow_html=True,
                )
                if _summary_2:
                    st.info(_summary_2)
            else:
                # ── Analyst view: full detail ─────────────────────────────────
                col_feat, col_rec = st.columns([1, 1])

                # ── Top features ───────────────────────────────────────────────
                with col_feat:
                    fig = _feature_chart(result.get("top_features", []))
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Feature details not available.")

                # ── Recommendation ─────────────────────────────────────────────
                with col_rec:
                    rec = result.get("recommendation", {})
                    priority = rec.get("priority", "N/A")
                    p_color: Literal['🔴', '🟡', '🟢']  = "🔴" if priority == "HIGH" else ("🟡" if priority == "MEDIUM" else "🟢")
                    st.markdown(f"### {p_color} Priority: {priority}")
                    for action in rec.get("actions", []):
                        st.markdown(f"- {action}")
                    if rec.get("escalate"):
                        st.warning("⚠️ Escalation recommended – notify IR team.")
                    st.caption(rec.get("note", ""))

                # ── Granite explanation (existing, auto-shown) ─────────────────
                st.markdown("### 🤖 AI Explanation (IBM Granite)")
                if not result.get("ibm_available"):
                    st.warning(result.get("explanation", "IBM watsonx.ai not configured."))
                else:
                    explanation = result.get("explanation", "")
                    if explanation.startswith("⚠️"):
                        st.warning(explanation)
                    else:
                        st.info(explanation)

            # ── Escalate to senior analyst ────────────────────────────────────
            import hashlib as _hl
            _rec_hash = _hl.sha256(
                json.dumps(record if isinstance(record, dict) else dict(record), sort_keys=True).encode()
            ).hexdigest()[:16]
            if st.button("🚨 Escalate to Senior Analyst", key="btn_escalate"):
                from agent import _write_audit as _wa
                import datetime as _dt
                _wa({
                    "timestamp":  _dt.datetime.now(_dt.timezone.utc).isoformat(),
                    "event":      "escalation",
                    "verdict":    result["verdict"],
                    "probability": round(result["probability"], 4),
                    "record_hash": _rec_hash,
                    "escalated":  True,
                })
                st.success("Escalation logged.")

            if not _is_manager:
                # ══════════════════════════════════════════════════════════════
                # AI SECURITY ANALYST PANEL – Feature 1 & 2
                # ══════════════════════════════════════════════════════════════
                st.divider()
                st.markdown("## 🧠 AI Security Analyst")
                st.caption(
                    "These AI actions call IBM Granite only when you click them. "
                    "All local analysis (features, scores, severity) is computed without sending data to Granite."
                )

            if not _is_manager:
                ai_col1, ai_col2 = st.columns(2)

                # ── Feature 1: Explain Detection ──────────────────────────────
                with ai_col1:
                    _ai_card_header(
                        "🧠", "Explain Detection",
                        "AI threat explanation · Minimal Granite tokens"
                    )
                    if st.button("🧠 Explain Detection", key="btn_explain", use_container_width=True):
                        from granite_analyst import _TOKEN_USAGE as _TU
                        if _TU["total_tokens"] >= 20_000:
                            st.warning("⚠️ Session token budget exhausted. Showing ML-only results.")
                        else:
                            with st.spinner("Generating AI threat explanation…"):
                                try:
                                    agent = _get_agent()
                                    pred_ctx = {
                                        "verdict":      result["verdict"],
                                        "probability":  result["probability"],
                                        "top_features": result.get("top_features", []),
                                    }
                                    explain_res = agent.ai_explain_detection(pred_ctx, record)
                                    st.session_state["ai_explain"] = explain_res
                                except Exception as exc:
                                    st.error(f"AI explain error: {exc}")

                    if "ai_explain" in st.session_state:
                        exp = st.session_state["ai_explain"]
                        attack_type = exp.get("attack_type", "Unknown")
                        severity    = exp.get("severity", "LOW")
                        st.markdown(
                            f"**Attack Category:** {attack_type} &nbsp; "
                            f"**Severity:** {_severity_badge(severity)}",
                            unsafe_allow_html=True,
                        )
                        explanation_txt = exp.get("explanation", "")
                        if explanation_txt.startswith("⚠️"):
                            st.warning(explanation_txt)
                        else:
                            st.info(explanation_txt)

                # ── Feature 2: Recommended Actions ────────────────────────────
                with ai_col2:
                    _ai_card_header(
                        "🛡", "Recommended Actions",
                        "AI mitigation advisor · Cached by attack type"
                    )
                    if st.button("🛡 Recommended Actions", key="btn_mitigate", use_container_width=True):
                        from granite_analyst import _TOKEN_USAGE as _TU
                        if _TU["total_tokens"] >= 20_000:
                            st.warning("⚠️ Session token budget exhausted. Showing ML-only results.")
                        else:
                            with st.spinner("Generating AI mitigation advice…"):
                                try:
                                    agent = _get_agent()
                                    pred_ctx = {
                                        "verdict":      result["verdict"],
                                        "probability":  result["probability"],
                                        "top_features": result.get("top_features", []),
                                    }
                                    mitigate_res = agent.ai_recommend_mitigations(pred_ctx, record)
                                    st.session_state["ai_mitigate"] = mitigate_res
                                except Exception as exc:
                                    st.error(f"AI mitigate error: {exc}")

                    if "ai_mitigate" in st.session_state:
                        mit = st.session_state["ai_mitigate"]
                        attack_type = mit.get("attack_type", "Unknown")
                        severity    = mit.get("severity", "LOW")
                        st.markdown(
                            f"**Attack Category:** {attack_type} &nbsp; "
                            f"**Severity:** {_severity_badge(severity)}",
                            unsafe_allow_html=True,
                        )
                        mitigation_txt = mit.get("mitigations", "")
                        if mitigation_txt.startswith("⚠️"):
                            st.warning(mitigation_txt)
                        else:
                            st.markdown(mitigation_txt)

                # ── Ask the agent ──────────────────────────────────────────────
                st.divider()
                st.markdown("### 💬 Ask the Agent")
                agent_query = st.text_area(
                    "Ask a question about this detection or network security",
                    placeholder="e.g. What does a high serror_rate indicate?",
                    key="agent_query_input",
                    height=80,
                )
                if st.button("Ask", key="btn_ask_agent"):
                    if not agent_query.strip():
                        st.info("Please enter a question.")
                    else:
                        from granite_analyst import _TOKEN_USAGE as _TU
                        if _TU["total_tokens"] >= 20_000:
                            st.warning("⚠️ Session token budget exhausted. Showing ML-only results.")
                        else:
                            import re as _re
                            _pii_redacted = _re.sub(
                                r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[IPv4-REDACTED]",
                                agent_query,
                            )
                            _pii_redacted = _re.sub(
                                r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
                                "[EMAIL-REDACTED]",
                                _pii_redacted,
                            )
                            from guardrails import InputValidationError, validate_free_text
                            try:
                                validate_free_text(_pii_redacted, field_name="analyst query")
                            except InputValidationError as exc:
                                st.warning(f"⚠️ Request blocked: {exc}")
                            else:
                                with st.spinner("Asking the agent…"):
                                    try:
                                        _agent_inst = _get_agent()
                                        agent_reply = _agent_inst.handle_query(_pii_redacted)
                                        st.session_state["agent_reply"] = agent_reply
                                    except Exception as exc:
                                        st.error(f"Agent error: {exc}")
                if "agent_reply" in st.session_state:
                    reply = st.session_state["agent_reply"]
                    if reply.startswith("⚠️"):
                        st.warning(reply)
                    else:
                        st.info(reply)

            # ── Ethics note ────────────────────────────────────────────────────
            with st.expander("ℹ️ Fairness & Limitations"):
                st.markdown(
                    "- Trained on KDD Cup 99 / NSL-KDD (1998–1999 data). "
                    "May not generalise to modern traffic.\n"
                    "- False positives and false negatives are possible.\n"
                    "- **The analyst makes the final decision.** This tool is advisory only.\n"
                    "- No IP addresses or personal data are stored in the audit log."
                )


# ═══════════════════════════════════════════════════════════════
# TAB 2 – Batch CSV Scan
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Batch CSV Scan")
    st.markdown(
        "Upload a CSV with the 41 NSL-KDD features. "
        "Accepts files **with or without headers** (41–43 columns). "
        "If no header is present, feature names are assigned automatically. "
        "Max 50,000 rows / 20 MB."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        raw_bytes = uploaded.read()
        st.caption(f"File: {uploaded.name}  |  Size: {len(raw_bytes)/1024:.1f} KB")

        if st.button("📊 Run Batch Scan", type="primary", key="batch_scan_btn"):
            with st.spinner("Scanning all records…"):
                try:
                    agent  = _get_agent()
                    result = agent.analyse_batch(raw_bytes)
                except Exception as exc:
                    st.error(f"Agent error: {exc}")
                    st.stop()

            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state["batch_result"] = result

    # ── Render batch results ──────────────────────────────────────────────────
    if "batch_result" in st.session_state:
        result  = st.session_state["batch_result"]
        summary = result["summary"]

        # ── Summary metrics ───────────────────────────────────────────────────
        col_a, col_b, col_c, col_d, col_e, col_f = st.columns(6)
        col_a.metric("Total",   summary["total"])
        col_b.metric("✅ Normal",  summary.get("normal", 0))
        col_c.metric("🚨 DoS",    summary.get("dos", 0))
        col_d.metric("🔎 Probe",  summary.get("probe", 0))
        col_e.metric("🔑 R2L",    summary.get("r2l", 0))
        col_f.metric("💀 U2R",    summary.get("u2r", 0))

        # ── Pie chart ─────────────────────────────────────────────────────────
        fig = _batch_chart(summary)
        st.plotly_chart(fig, use_container_width=True)

        # ── AI batch summary (existing) ───────────────────────────────────────
        st.markdown("### 🤖 AI Summary (IBM Granite)")
        batch_text = result.get("batch_summary", "")
        if batch_text.startswith("⚠️") or not result.get("ibm_available"):
            st.warning(batch_text or "IBM watsonx.ai not configured.")
        else:
            st.info(batch_text)

        # ── Detailed results table ────────────────────────────────────────────
        with st.expander("📋 Per-row Results"):
            preds = result.get("predictions", [])
            if preds:
                df_res = pd.DataFrame(preds)[["row", "verdict", "probability"]]
                df_res["probability"] = df_res["probability"].map("{:.3f}".format)
                st.dataframe(df_res, use_container_width=True, height=300)

        # ════════════════════════════════════════════════════════════════════════
        # AI SECURITY ANALYST PANEL – Features 3 & 4 (Batch)
        # ════════════════════════════════════════════════════════════════════════
        st.divider()
        st.markdown("## 🧠 AI Security Analyst – Batch Analysis")
        st.caption(
            "AI actions below call IBM Granite only when clicked. "
            "All aggregation, scoring, and analytics are computed locally."
        )

        # Compute local severity distribution (no Granite needed)
        preds_all = result.get("predictions", [])
        high_count   = sum(1 for p in preds_all if p["verdict"] != "Normal" and p["probability"] >= 0.85)
        medium_count = sum(1 for p in preds_all if p["verdict"] != "Normal" and p["probability"] <  0.85)
        low_count    = summary.get("normal", 0)

        # Severity chart (local, always visible)
        st.plotly_chart(
            _severity_chart(high_count, medium_count, low_count),
            use_container_width=True,
        )
        sev_col1, sev_col2, sev_col3 = st.columns(3)
        sev_col1.metric("🔴 HIGH Severity",   high_count)
        sev_col2.metric("🟠 MEDIUM Severity", medium_count)
        sev_col3.metric("🟢 LOW (Normal)",    low_count)

        st.markdown("---")

        ai_b_col1, ai_b_col2 = st.columns(2)

        # ── Feature 3: Generate Incident Report ───────────────────────────────
        with ai_b_col1:
            _ai_card_header(
                "📑", "Generate Incident Report",
                "Executive AI report · Stats only sent to Granite · PDF export"
            )
            if st.button("📑 Generate AI Report", key="btn_report", use_container_width=True):
                with st.spinner("Generating executive incident report…"):
                    try:
                        agent      = _get_agent()
                        report_res = agent.ai_generate_report(result)
                        st.session_state["ai_report"] = report_res
                    except Exception as exc:
                        st.error(f"AI report error: {exc}")

            if "ai_report" in st.session_state:
                rep = st.session_state["ai_report"]
                report_txt = rep.get("report", "")
                if report_txt.startswith("⚠️"):
                    st.warning(report_txt)
                else:
                    with st.expander("📑 View Full Executive Report", expanded=True):
                        st.markdown(report_txt)

                    # PDF export
                    report_stats = rep.get("stats", {})
                    pdf_bytes = _report_to_pdf_bytes(report_txt, report_stats)
                    st.download_button(
                        label     = "⬇️ Download Report (HTML→PDF)",
                        data      = pdf_bytes,
                        file_name = "netguard_incident_report.html",
                        mime      = "text/html",
                        help      = "Open in browser and use File → Print → Save as PDF",
                        key       = "download_report_btn",
                    )

        # ── Feature 4: Security Insights ─────────────────────────────────────
        with ai_b_col2:
            _ai_card_header(
                "📊", "Security Insights",
                "AI analyst observations · Aggregate stats only sent to Granite"
            )
            if st.button("📊 Security Insights", key="btn_insights", use_container_width=True):
                with st.spinner("Generating security insights…"):
                    try:
                        agent       = _get_agent()
                        insight_res = agent.ai_security_insights(result)
                        st.session_state["ai_insights"] = insight_res
                    except Exception as exc:
                        st.error(f"AI insights error: {exc}")

            if "ai_insights" in st.session_state:
                ins = st.session_state["ai_insights"]
                insights_txt = ins.get("insights", "")
                if insights_txt.startswith("⚠️"):
                    st.warning(insights_txt)
                else:
                    st.markdown(insights_txt)

        # ── Ethics / Disclaimer ───────────────────────────────────────────────
        st.caption(
            "⚠️ Disclaimer: These predictions are decision-support only. "
            "Human analyst review is required before any action."
        )
        st.caption(
            f"Elapsed: {result.get('elapsed_s', 'N/A')}s"
        )


# ═══════════════════════════════════════════════════════════════
# TAB 3 – Self-Test
# ═══════════════════════════════════════════════════════════════
with tab3:
    render_self_test()
