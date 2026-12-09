"""
train.py – NetGuard AI training script
---------------------------------------
Loads KDDTrain+.txt and KDDTest+.txt from ./data/, builds a Random Forest
Pipeline, evaluates it, and saves the model to model/best_pipeline.joblib
together with the feature list and model metadata.

Usage:
    python train.py --data_dir ./data --model_dir ./model

Expected files in data_dir:
    KDDTrain+.txt  – 43 columns (41 features + attack_type + difficulty_level), no header
    KDDTest+.txt   – same schema
"""

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ── Column definitions (NSL-KDD feature set) ──────────────────────────────────
FEATURE_NAMES = [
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

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
LABEL_COL        = "attack_type"

# ── 5-class label mapping ──────────────────────────────────────────────────────
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

_ATTACK_TO_CLASS = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "smurf": "DoS", "back": "DoS", "teardrop": "DoS",
    "pod": "DoS", "land": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load KDDTrain+.txt and KDDTest+.txt (no header, 43 columns)."""
    train_path = data_dir / "KDDTrain+.txt"
    test_path  = data_dir / "KDDTest+.txt"

    for p in (train_path, test_path):
        if not p.exists():
            sys.exit(
                f"[ERROR] File not found: {p}\n"
                "Download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html\n"
                "and place KDDTrain+.txt and KDDTest+.txt in the data/ directory."
            )

    col_names = FEATURE_NAMES + ["attack_type", "difficulty_level"]
    train_df = pd.read_csv(train_path, header=None, names=col_names)
    test_df  = pd.read_csv(test_path,  header=None, names=col_names)

    # Drop difficulty_level (not a feature)
    train_df.drop(columns=["difficulty_level"], inplace=True)
    test_df.drop( columns=["difficulty_level"], inplace=True)

    return train_df, test_df


def prepare_labels(series: pd.Series) -> np.ndarray:
    """
    Map raw attack_type strings to 5-class integer labels.
    0=Normal, 1=DoS, 2=Probe, 3=R2L, 4=U2R.
    Unseen labels default to the nearest DoS class (1) with a warning.
    """
    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}

    cleaned = series.str.strip().str.lower()
    classes = cleaned.map(lambda v: _ATTACK_TO_CLASS.get(v, "DoS"))

    unknowns = set(cleaned.unique()) - set(_ATTACK_TO_CLASS.keys())
    if unknowns:
        print(f"[WARN] Unknown attack labels mapped to 'DoS': {unknowns}")

    return classes.map(class_to_idx).to_numpy(dtype=int)


def train(data_dir: Path, model_dir: Path) -> None:
    print("=" * 60)
    print("NetGuard AI – 5-Class Training Pipeline (NSL-KDD)")
    print("=" * 60)

    train_df, test_df = load_data(data_dir)

    all_feature_cols = FEATURE_NAMES
    numeric_cols     = [c for c in all_feature_cols if c not in CATEGORICAL_COLS]

    print(f"\nTotal features : {len(all_feature_cols)}")
    print(f"Categorical    : {CATEGORICAL_COLS}")
    print(f"Numeric        : {len(numeric_cols)} columns")
    print(f"Classes        : {CLASS_NAMES}")

    y_train = prepare_labels(train_df[LABEL_COL])
    X_train = train_df[all_feature_cols]
    y_test  = prepare_labels(test_df[LABEL_COL])
    X_test  = test_df[all_feature_cols]

    print(f"\nTrain rows: {len(X_train)} | Test rows: {len(X_test)}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {int((y_train == i).sum())}")

    # ── Build preprocessor ────────────────────────────────────────────────────
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )

    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf)])

    print("\n-- Training RandomForest (5-class) --")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    f1 = f1_score(y_test, y_pred, average="weighted")

    report_str = classification_report(y_test, y_pred, target_names=CLASS_NAMES)
    print(report_str)
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"\n[OK] Weighted F1 = {f1:.4f}")

    # Build per-class metrics dict for metadata
    report_dict = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    class_report = {
        cls: {
            "precision": round(report_dict[cls]["precision"], 4),
            "recall":    round(report_dict[cls]["recall"],    4),
            "f1":        round(report_dict[cls]["f1-score"],  4),
            "support":   int(report_dict[cls]["support"]),
        }
        for cls in CLASS_NAMES
    }

    # ── Save artifacts ────────────────────────────────────────────────────────
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = model_dir / "best_pipeline.joblib"
    joblib.dump(pipeline, pipeline_path)

    metadata = {
        "model_name":      "RandomForest",
        "feature_cols":    all_feature_cols,
        "numeric_cols":    numeric_cols,
        "categorical_cols": CATEGORICAL_COLS,
        "label_col":       LABEL_COL,
        "class_names":     CLASS_NAMES,
        "best_f1":         round(f1, 4),
        "class_report":    class_report,
        "version":         "2.0.0",
    }
    meta_path = model_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved  : {pipeline_path}")
    print(f"Metadata     : {meta_path}")
    print("=" * 60)
    print("Training complete. Run:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NetGuard AI 5-class intrusion detection model")
    parser.add_argument("--data_dir",  default="./data",  help="Directory containing KDDTrain+.txt / KDDTest+.txt")
    parser.add_argument("--model_dir", default="./model", help="Directory to save trained model")
    args = parser.parse_args()

    train(Path(args.data_dir), Path(args.model_dir))
