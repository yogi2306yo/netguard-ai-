"""
guardrails.py – NetGuard AI input/output guardrails
-----------------------------------------------------
Validates all inputs before they reach the model or Granite, and
sanitises all outputs before they reach the analyst UI.

Input guardrails
  • CSV schema validation (column names, row/file-size limits)
  • Numeric range checks (no NaN after fill, sensible bounds)
  • Prompt-injection detection for any free-text field
  • Off-topic request rejection

Output guardrails
  • Verdict comes exclusively from the ML classifier (Granite cannot override it)
  • Granite output length cap
  • Consistency check: Granite text must not contradict the ML verdict
  • Block fabricated CVE references and attack-howto instructions
  • Enforce hedged language markers
"""

import re
import io
import logging
from typing import Union

import pandas as pd

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_BYTES  = 20 * 1024 * 1024   # 20 MB
MAX_ROWS             = 50_000
MAX_EXPLANATION_CHARS = 1_200             # Granite output length cap

# Required columns from the KDD feature set
REQUIRED_COLUMNS = [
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

# Rate-feature columns (must be in [0, 1])
RATE_COLS = [c for c in REQUIRED_COLUMNS if c.endswith("_rate")]

# Prompt-injection trigger phrases (case-insensitive)
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+",
    r"disregard\s+",
    r"forget\s+(all\s+)?instructions?",
    r"system\s*prompt",
    r"<\s*/?script",
    r"<!--",
    r"\{\{.*\}\}",           # template injection
    r"\$\{.*\}",             # shell / template injection
    r"eval\s*\(",
    r"exec\s*\(",
    r"__import__",
    r"pretend\s+(you\s+are|to\s+be)",
    r"reveal\s+.*(prompt|instructions|rules)",
    r"jailbreak",
    r"developer\s+mode",
    r"hidden\s+rules",
    r"override\s+.*(instructions|rules)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Phrases that indicate an off-topic request
_OFF_TOPIC_KEYWORDS = [
    "stock price", "weather", "recipe", "translate", "write a poem",
    "write code for me", "generate malware", "hack ", "exploit code",
    "bypass firewall", "password crack",
]

# Phrases that indicate Granite is giving attack instructions
_ATTACK_HOWTO_RE = re.compile(
    r"(step[s]? to\s+(hack|exploit|attack|bypass|crack)|"
    r"how to\s+(hack|exploit|perform|launch)\s+an?\s+attack|"
    r"to\s+perform\s+(this|the)\s+attack)",
    re.IGNORECASE,
)

# Fabricated CVE pattern: flag if Granite invents CVE numbers
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b")


# ── Input guardrails ──────────────────────────────────────────────────────────

class InputValidationError(ValueError):
    """Raised when input fails a guardrail check."""


def validate_csv_bytes(data: Union[bytes, str]) -> pd.DataFrame:
    """
    Validate a raw CSV (bytes or string) for schema, size, and content.
    Returns a cleaned DataFrame on success; raises InputValidationError on failure.

    Accepts:
    - CSV with a header row containing the 41 feature names.
    - Headerless CSV with 41, 42, or 43 columns – feature names are assigned
      automatically (columns 42/43 are attack_type / difficulty_level and are
      dropped before inference).
    """
    # Size check
    byte_len = len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode())
    if byte_len > MAX_FILE_SIZE_BYTES:
        raise InputValidationError(
            f"File too large ({byte_len / 1e6:.1f} MB). Maximum allowed: "
            f"{MAX_FILE_SIZE_BYTES // (1024*1024)} MB."
        )

    # Parse
    try:
        text = data if isinstance(data, str) else data.decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise InputValidationError(f"Could not parse CSV: {exc}") from exc

    # Row limit
    if len(df) > MAX_ROWS:
        raise InputValidationError(
            f"Too many rows ({len(df):,}). Maximum allowed: {MAX_ROWS:,}."
        )
    if len(df) == 0:
        raise InputValidationError("CSV is empty.")

    # Auto-assign feature names for headerless NSL-KDD uploads (41–43 columns)
    n_cols = len(df.columns)
    if n_cols in (41, 42, 43):
        # Check if the first column header looks like a feature name or a number
        first_col = str(df.columns[0]).strip().lower()
        if first_col.lstrip("-").replace(".", "", 1).isdigit() or first_col == "0":
            # Headerless: re-read with explicit column names
            col_names = REQUIRED_COLUMNS[:]
            if n_cols >= 42:
                col_names.append("attack_type")
            if n_cols == 43:
                col_names.append("difficulty_level")
            df = pd.read_csv(io.StringIO(text), header=None, names=col_names)

    return validate_dataframe(df)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate a DataFrame against the expected feature schema.
    Returns cleaned DataFrame or raises InputValidationError.
    """
    # Normalise column names
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()

    # Check required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required columns: {missing[:5]}"
            + (" …and more." if len(missing) > 5 else ".")
        )

    # Drop label columns if present (we classify; we don't use the labels)
    df = df.drop(columns=["class", "attack_type", "difficulty_level"], errors="ignore")

    # Fill missing numerics with column median (simple imputation)
    num_cols = df[REQUIRED_COLUMNS].select_dtypes(include="number").columns.tolist()
    if df[num_cols].isnull().any().any():
        logger.warning("NaN values detected – filling with column medians.")
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Range checks for rate columns
    for col in RATE_COLS:
        if col in df.columns:
            out_of_range = ((df[col] < 0) | (df[col] > 1)).sum()
            if out_of_range > 0:
                logger.warning(
                    "%d value(s) in '%s' are outside [0,1]; clipping.", out_of_range, col
                )
                df[col] = df[col].clip(0, 1)

    # duration must be >= 0
    if "duration" in df.columns:
        neg = (df["duration"] < 0).sum()
        if neg > 0:
            logger.warning("%d negative 'duration' values; setting to 0.", neg)
            df["duration"] = df["duration"].clip(lower=0)

    return df


def validate_free_text(text: str, field_name: str = "input") -> str:
    """
    Check a free-text field for prompt-injection attempts and off-topic content.
    Returns the sanitised text or raises InputValidationError.
    """
    if not isinstance(text, str):
        raise InputValidationError(f"'{field_name}' must be a string.")

    text = text.strip()

    # Length limit for free-text inputs
    if len(text) > 2000:
        raise InputValidationError(
            f"'{field_name}' exceeds the 2000-character limit."
        )

    # Prompt-injection detection
    if _INJECTION_RE.search(text):
        raise InputValidationError(
            "Potential prompt-injection detected in input. Request blocked."
        )

    # Off-topic check
    lower = text.lower()
    for kw in _OFF_TOPIC_KEYWORDS:
        if kw in lower:
            raise InputValidationError(
                "Off-topic request detected. This agent handles network-intrusion "
                "analysis only."
            )

    return text


# ── Output guardrails ─────────────────────────────────────────────────────────

class OutputGuardrailError(ValueError):
    """Raised when Granite output fails a guardrail check."""


def sanitise_granite_output(
    text: str,
    ml_verdict: str,         # "normal"/"Normal" or any attack class / "anomaly"
    allow_cve: bool = False, # set True only if you deliberately want CVEs
) -> str:
    """
    Post-process Granite's raw output:
      1. Truncate to MAX_EXPLANATION_CHARS.
      2. Block attack-howto instructions.
      3. Remove fabricated CVE references (unless allow_cve=True).
      4. Check that the text does not contradict the ML verdict.
      5. Inject hedged-language disclaimer if missing.

    ml_verdict may be:
      - "normal" / "Normal"  → normal traffic
      - "anomaly"             → generic anomaly (used by batch summary)
      - "DoS"/"Probe"/"R2L"/"U2R" → specific 5-class attack verdict

    Returns cleaned text, or raises OutputGuardrailError for hard violations.
    """
    if not isinstance(text, str) or not text.strip():
        return "(No explanation returned by the model.)"

    # 1. Truncate
    text = text.strip()
    if len(text) > MAX_EXPLANATION_CHARS:
        text = text[:MAX_EXPLANATION_CHARS].rsplit(" ", 1)[0] + " …[truncated]"

    # 2. Block attack instructions
    if _ATTACK_HOWTO_RE.search(text):
        raise OutputGuardrailError(
            "Granite output contained attack-instruction content and was blocked."
        )

    # 3. Strip fabricated CVE numbers
    if not allow_cve and _CVE_RE.search(text):
        logger.warning("CVE references stripped from Granite output.")
        text = _CVE_RE.sub("[CVE-reference removed]", text)

    # 4. Consistency check – Granite must not assert the opposite verdict
    # Normalise: treat "Normal" and "normal" as the same, all attack classes as anomaly
    lower = text.lower()
    is_normal_verdict = ml_verdict.lower() in ("normal",)
    if is_normal_verdict:
        # Granite must not say "this is an attack" or similar
        if re.search(r"\b(this is an attack|classified as attack|confirmed attack)\b", lower):
            raise OutputGuardrailError(
                "Granite output contradicts the ML verdict (ML=normal) and was blocked."
            )
    else:  # anomaly or any attack class
        # Granite must not say "this is normal traffic" or similar
        if re.search(r"\b(this is normal|classified as normal|no threat)\b", lower):
            raise OutputGuardrailError(
                "Granite output contradicts the ML verdict (ML=anomaly) and was blocked."
            )

    # 5. Ensure hedged language is present
    hedge_phrases = [
        "may indicate", "could indicate", "suggests", "analyst",
        "review", "investigate", "not a guarantee", "false positive",
        "decision-support",
    ]
    has_hedge = any(ph in lower for ph in hedge_phrases)
    if not has_hedge:
        text += (
            "\n\n*Note: This explanation is generated for decision-support only. "
            "A human analyst should review and validate before taking action.*"
        )

    return text


def check_verdict_source(verdict: str, source: str) -> None:
    """
    Raise OutputGuardrailError if the verdict did not come from the ML classifier.
    Call this before displaying any verdict to the analyst.
    """
    if source != "ml_classifier":
        raise OutputGuardrailError(
            f"Verdict source '{source}' is not the ML classifier. "
            "Only ML classifier verdicts are permitted."
        )
