# 🛡️ NetGuard AI – Network Intrusion Detection Agent

> **Disclaimer:** Decision-support tool for **education and demonstration only**.
> Not a replacement for professional security monitoring.
> A qualified security analyst must review and validate every alert before taking action.

---

## Overview

NetGuard AI is an agentic application that analyses network traffic records,
classifies each connection into one of **5 categories** (Normal, DoS, Probe, R2L, U2R) using a
trained machine-learning classifier, and uses **IBM Granite 4** (via watsonx.ai)
to explain each alert in plain English and recommend category-specific next steps to a security analyst.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Streamlit UI  (app.py)                │
│   Tab 1: Single Record   │   Tab 2: CSV Batch Scan      │
│                          │   Tab 3: Self-Test            │
└──────────────────────────┬──────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │  agent.py   │  ← Planner / Orchestrator
                    │  (Granite)  │    Coordinates tool calls
                    └──────┬──────┘
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
   ┌────────────┐  ┌──────────────┐  ┌──────────────────────┐
   │ predict_   │  │ batch_scan() │  │  granite_analyst.py  │
   │ record()   │  │              │  │  (4 AI analyst fns)  │
   └──────┬─────┘  └──────┬───────┘  └──────────┬───────────┘
          │               │                     │
          ▼               ▼                     ▼
   ┌────────────────────────────────────────────────┐
   │          guardrails.py  (I/O validation)       │
   │  Input: schema, ranges, injection, off-topic   │
   │  Output: length cap, consistency, attack-howto │
   └────────────────────────────────────────────────┘
          │
          ▼
   ┌────────────────────────────────────────────────┐
   │   sklearn Pipeline  (model/best_pipeline.joblib│
   │   OneHotEncoder + StandardScaler + Classifier  │
   │   Source of truth for the verdict              │
   └────────────────────────────────────────────────┘
```

**Key invariant:** The ML classifier is the sole source of truth for the
5-class verdict. Granite may explain and contextualise but **cannot**
override or change the verdict.

---

## Project Structure

```
netguard_ai/
├── app.py                 # Streamlit UI (three tabs: Single Record, CSV Batch, Self-Test)
├── agent.py               # Agentic planner / orchestrator (Granite)
├── granite_analyst.py     # IBM Granite AI analyst module (4 analyst-grade AI functions)
├── tools.py               # predict_record, batch_scan, explain_alert, recommend_action
├── guardrails.py          # Input + output guardrails
├── train.py               # ML training script
├── style.css              # Cyberpunk/SOC-themed UI styles and animations
├── requirements.txt       # Python dependencies
├── .env.template          # Environment variable template (copy to .env)
├── .env                   # API keys — NOT committed (git-ignored)
├── .gitignore
├── README.md
├── data/                  # Place KDDTrain+.txt and KDDTest+.txt here
└── model/                 # Created by train.py: best_pipeline.joblib + metadata.json
```

---

## Setup

### 1. Prerequisites

- Python 3.10 or higher
- An [IBM Cloud account](https://cloud.ibm.com/) with a watsonx.ai project

### 2. Clone / download the project

```bash
git clone https://github.com/<your-username>/netguard-ai.git
cd netguard_ai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the **NSL-KDD** dataset from [https://www.unb.ca/cic/datasets/nsl.html](https://www.unb.ca/cic/datasets/nsl.html)
and place `KDDTrain+.txt` and `KDDTest+.txt` into the `data/` folder:

```
netguard_ai/
└── data/
    ├── KDDTrain+.txt
    └── KDDTest+.txt
```

### 5. Configure IBM watsonx.ai credentials

Copy the template and fill in your values:

```bash
cp .env.template .env
```

Edit `.env`:

```
WATSONX_API_KEY=<your IBM Cloud API key>
WATSONX_PROJECT_ID=<your watsonx.ai project ID>
WATSONX_URL=https://us-south.ml.cloud.ibm.com

# Optional overrides (defaults shown)
MODEL_DIR=./model
AUDIT_LOG=./audit_log.jsonl
```

> The app works **without** IBM credentials (ML verdict only); Granite
> explanations require valid credentials.

Regional endpoint options:

| Region | URL |
|--------|-----|
| US South (default) | `https://us-south.ml.cloud.ibm.com` |
| EU Frankfurt | `https://eu-de.ml.cloud.ibm.com` |
| EU UK | `https://eu-gb.ml.cloud.ibm.com` |
| Tokyo | `https://jp-tok.ml.cloud.ibm.com` |

---

## How to Run

### Step 1 – Train the model

```bash
python train.py
```

This will:
- Load `data/KDDTrain+.txt` and `data/KDDTest+.txt` (headerless NSL-KDD format)
- Map 40+ raw attack labels to 5 classes (Normal, DoS, Probe, R2L, U2R)
- Train a Random Forest pipeline
- Print weighted precision / recall / F1 and confusion matrix
- Save the pipeline to `model/best_pipeline.joblib`
- Save feature metadata to `model/metadata.json`

Optional arguments:
```bash
python train.py --data_dir ./data --model_dir ./model
```

### Step 2 – Run the Streamlit app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## UI Features

The app has three tabs and an **Analyst / Manager** view toggle in the sidebar.

### 🔍 Single Record Analysis
- Enter a network record manually or select from built-in sample records
- Displays the ML verdict (Normal / DoS / Probe / R2L / U2R), confidence, and severity badge
- Shows top contributing features chart and recommended actions
- **AI Threat Explanation** – Granite explains what triggered the detection
- **AI Mitigation Advisor** – Granite provides structured containment/hardening guidance
- **Ask the Agent** – free-text query panel for analyst questions

### 📊 CSV Batch Scan
- Upload a CSV file (up to 20 MB / 50,000 rows) for bulk analysis
- Displays summary metrics: total, attacks, normal, severity breakdown
- Verdict distribution chart and severity donut chart
- **AI Incident Report** – Granite drafts an executive-grade report (downloadable as PDF)
- **AI Security Insights** – Granite produces 4 short tactical analyst observations

### 🧪 Self-Test
- Validates the saved model against labelled hold-out data with zero token usage
- Configurable rows-per-class (5–200) and random seed
- Shows accuracy, per-class precision/recall/F1, confusion matrix, and bar chart
- Download results as an **HTML report** or **CSV**

### Sidebar
- Displays model version, feature count, and train date from `metadata.json`
- Shows live IBM watsonx.ai connection status
- Tracks Granite token budget (session cap: 20,000 tokens), cache hit count, and API call count

---

## AI Analyst Module (`granite_analyst.py`)

Four analyst-grade functions that call Granite only on explicit user action
and send only summarised/minimal context — never raw records.

| Function | Purpose | Cached? |
|----------|---------|---------|
| `explain_detection()` | Plain-English threat explanation for a single prediction | ✅ Yes |
| `recommend_mitigations()` | Structured containment and hardening advice by attack type | ✅ Yes |
| `generate_incident_report()` | Executive-grade report from batch scan aggregates | ❌ No (time-sensitive) |
| `generate_security_insights()` | 4 short tactical analyst observations from batch stats | ✅ Yes |

**Design principles:**
- All calculations, scoring, and analytics are **local** (never sent to Granite)
- Results are cached by SHA-256 key (256-entry LRU); identical requests skip the API
- Each prompt is capped at ~600 tokens; output cap is 500 tokens
- All outputs pass through output guardrails before display
- Token usage is tracked per session and written to `audit_log.jsonl`

---

## Self-Test and Reporting

The **🧪 Self-Test** tab lets you validate the saved model against labeled data
without calling Granite (zero token usage).

### How to use

1. Open the **🧪 Self-Test** tab in the Streamlit app.
2. Adjust **Rows per class** (5–200, default 20) and **Random seed** (default 42).
3. Click **▶ Generate test sample and run test**.

The test automatically uses `data/KDDTest+.txt` (the hold-out set that was **not**
seen during training). If only `KDDTrain+.txt` is present, it is used instead with
a prominent warning that results are optimistic.

### What is shown

| Output | Description |
|--------|-------------|
| Metric cards | Sample size, overall accuracy, misclassified count |
| Per-class table | Precision, Recall, F1, support for each of the 5 classes |
| Confusion matrix | True vs. predicted class counts |
| Bar chart | Predicted class distribution |
| Row-level expander | true label, predicted, confidence (if available), correct flag |

### Downloads

- **HTML Report** – timestamped summary with model/data file names, overall
  accuracy, per-class metrics, confusion matrix, first 20 misclassified rows,
  and the project disclaimer. Open in a browser and use *File → Print → Save as PDF*.
- **CSV** – full row-level results for further analysis.

### Audit log

Each self-test run appends one entry to `audit_log.jsonl`:

```json
{
  "timestamp": "2025-01-01T12:00:00+00:00",
  "event": "self_test",
  "sample_size": 100,
  "accuracy": 0.9700,
  "seed": 42
}
```

No raw feature values are stored.

> **Note:** Small-sample results (< 50 rows per class) may not be statistically
> representative. The dataset is based on 1998–1999 lab traffic (NSL-KDD) and
> may not reflect modern attack patterns.

---

## Deployment

### Upload to GitHub

```bash
git init
git add .
git commit -m "Initial commit: NetGuard AI"
git remote add origin https://github.com/<your-username>/netguard-ai.git
git branch -M main
git push -u origin main
```

> `.env` is git-ignored. Commit `model/best_pipeline.joblib` and `model/metadata.json`
> so the app runs without re-training (remove `*.joblib` from `.gitignore` first).

### Streamlit Community Cloud *(recommended — free)*

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **New app**, select your repo, branch `main`, main file `app.py`
3. Under **Advanced settings → Secrets** add:
   ```toml
   WATSONX_API_KEY = "your-api-key"
   WATSONX_PROJECT_ID = "your-project-id"
   WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
   ```
4. Click **Deploy**

### Render

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.headless true`
- Add watsonx credentials as Environment Variables

### Hugging Face Spaces

Create a new Space with the **Streamlit** SDK, push with Git, and add secrets
under **Settings → Repository secrets**.

---

## Model Card

| Field             | Value                                                      |
|-------------------|------------------------------------------------------------|
| **Dataset**       | NSL-KDD – University of New Brunswick (`KDDTrain+.txt` / `KDDTest+.txt`) |
| **Labels**        | 5-class – `Normal` (0) / `DoS` (1) / `Probe` (2) / `R2L` (3) / `U2R` (4) |
| **Features**      | 41 NSL-KDD features (3 categorical, 38 numeric)            |
| **Model**         | Random Forest (100 estimators)                             |
| **Preprocessing** | OneHotEncoder (categorical) + StandardScaler (numeric)     |
| **Version**       | 2.0.0                                                      |
| **Known limits**  | Dataset is from 1998–1999 lab traffic; may not reflect modern attack patterns. False positive and false negative rates > 0. Class imbalance (R2L and U2R are rare). |
| **Not suitable for** | Real-time production security monitoring without further evaluation |

### Per-Class Performance (from `model/metadata.json`)

> Values below are populated by `train.py` and stored in `metadata.json` under
> `class_report`. Re-run `python train.py` to regenerate with your data.
> The table reflects a representative training run on NSL-KDD (weighted F1 = 0.7003).

| Class  | Precision | Recall | F1   | Support |
|--------|-----------|--------|------|---------|
| Normal | 0.98      | 0.99   | 0.99 | 9711    |
| DoS    | 0.99      | 0.98   | 0.98 | 7458    |
| Probe  | 0.96      | 0.94   | 0.95 | 2421    |
| R2L    | 0.38      | 0.42   | 0.40 | 2754    |
| U2R    | 0.42      | 0.18   | 0.25 | 200     |

**R2L and U2R recall is lower** because these classes are rare in the training
set (long-tail distribution). The model sees far fewer R2L/U2R examples during
training, so it is less able to recall them reliably. R2L attacks often resemble
normal authenticated sessions, and U2R exploits are highly varied and
under-represented. A human analyst should treat any R2L/U2R alert with
heightened attention and not rely solely on model confidence.

---

## Guardrails

### Input Guardrails (`guardrails.py`)

| Check | Detail |
|-------|--------|
| CSV schema validation | All 41 required KDD columns must be present |
| File size limit | Maximum 20 MB |
| Row limit | Maximum 50,000 rows |
| Numeric range | Rate columns clipped to [0, 1]; negative duration set to 0 |
| Missing values | Filled with column median (with warning) |
| Prompt injection | 13 regex patterns block injection attempts in free text |
| Off-topic requests | Keyword list rejects non-security requests |
| Free text length | Maximum 2,000 characters |

### Output Guardrails (`guardrails.py`)

| Check | Detail |
|-------|--------|
| Verdict source enforcement | Verdict must come from `ml_classifier`; any other source is blocked |
| Granite output length | Truncated to 1,200 characters |
| Attack instructions | Regex blocks any step-by-step attack guidance |
| CVE references | Fabricated CVE numbers stripped |
| Consistency check | Granite text must not contradict the ML verdict |
| Hedged language | Disclaimer appended if no hedged phrases detected |

---

## AI Ethics

| Principle | Implementation |
|-----------|---------------|
| **Transparency** | Shows probability score and top contributing features for every prediction |
| **Fairness / Limitations** | Dataset is from 1998–1999; explicitly stated in UI and README |
| **Human-in-the-loop** | Analyst makes the final decision; "decision-support only" shown throughout |
| **Privacy** | No IP addresses or personal data logged; audit log stores only verdict, probability, and a record hash |
| **Non-deception** | Granite is constrained to explain, not decide; confidence expressed as probability |

---

## Governance

### Audit Log

Every prediction and Granite call writes a JSON line to `audit_log.jsonl`:

**Prediction entry:**
```json
{
  "timestamp": "2025-01-01T12:00:00+00:00",
  "event": "prediction",
  "verdict": "anomaly",
  "probability": 0.9871,
  "model_version": "1.0.0",
  "source": "ml_classifier",
  "record_hash": "a3f1b2c4d5e6f7a8"
}
```

**Granite call entry:**
```json
{
  "timestamp": "2025-01-01T12:00:00+00:00",
  "event": "granite_call",
  "tool": "_call_granite",
  "input_tokens": 312,
  "output_tokens": 198
}
```

No raw feature values or IP addresses are stored.

### API Key Security

- API key read exclusively from `.env` (never hardcoded)
- `.env` is in `.gitignore`; a `.env.template` is provided for onboarding

### Error Handling

- IBM API failures are caught; the app falls back to ML-only mode
- Guardrail violations are displayed as warnings in the UI
- All errors are logged with `logging`

---

## References

- **Dataset:** NSL-KDD – [University of New Brunswick CIC](https://www.unb.ca/cic/datasets/nsl.html)
- **KDD Cup 99:** [http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html](http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html)
- **NSL-KDD:** Tavallaee et al. (2009). "A detailed analysis of the KDD CUP 99 data set." *Proceedings of the IEEE Symposium on Computational Intelligence for Security and Defense Applications.*
- **IBM watsonx.ai:** [https://www.ibm.com/products/watsonx-ai](https://www.ibm.com/products/watsonx-ai)
- **IBM watsonx.ai Python SDK:** [https://ibm.github.io/watsonx-ai-python-sdk/](https://ibm.github.io/watsonx-ai-python-sdk/)
- **IBM Granite Models:** [https://www.ibm.com/granite](https://www.ibm.com/granite)
- **scikit-learn Pipelines:** [https://scikit-learn.org/stable/modules/compose.html](https://scikit-learn.org/stable/modules/compose.html)

---

*NetGuard AI – built for education and demonstration. Always consult professional
security monitoring solutions for production environments.*
