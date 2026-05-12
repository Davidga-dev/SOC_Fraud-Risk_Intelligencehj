# AI Fraud Detection & Risk Intelligence Platform

Professional portfolio project designed for fraud teams in banks, fintechs, AML units, and financial crime investigation departments.

## What This Platform Demonstrates

- Fraud detection and suspicious transaction monitoring.
- Financial crime analytics and anomaly detection.
- Hybrid ML + rules engine for explainable risk intelligence.
- Entity network analysis across users, accounts, devices, and IPs.
- Real-time monitoring simulation with SOC-style alerts.

## Architecture

```text
ai-fraud-detection-risk-intelligence-platform/
  app/
    backend/
      config.py
      data/synthetic_data.py
      features/engineering.py
      rules/fraud_rules.py
      ml/train.py
      ml/inference.py
      risk/scoring.py
      network/graph_analysis.py
      realtime/simulator.py
      utils/io.py
    frontend/dashboard.py
    pipeline.py
  data/        # generated datasets
  models/      # trained models and feature schema
  run_pipeline.py
  requirements.txt
  README.md
```

## Dataset Strategy (Realistic + Expandable)

This project ships with realistic synthetic data generation. You can easily replace it with real/public fraud datasets:

- Kaggle credit card fraud datasets
- IEEE-CIS fraud detection data
- AML transaction monitoring datasets
- Open banking transaction logs

To use a real dataset, place a CSV in `data/external/` with one of these names:

- `financial_fraud.csv`
- `creditcard.csv`
- `transactions.csv`

Generated fields include:

- transaction amount and type
- country and geolocation
- user/account/merchant relationships
- IP and device fingerprint category
- channel behavior (mobile/web/atm/pos)
- fraud label (for supervised training)

## Fraud Analysis Logic

Implemented controls:

- anomaly signals via Isolation Forest
- behavioral drift (country/device changes)
- velocity checks (rapid repeated activity)
- high-risk amount checks
- risky geography and risky device profiling
- rules score + ML probability fusion

## Machine Learning Stack

- **Random Forest** for supervised classification
- **XGBoost** for boosted fraud probability modeling (if package available)
- **Isolation Forest** for unsupervised anomaly detection
- Ensemble averaging for robust fraud probability

Model metrics logged:

- ROC-AUC per model
- classification report (Random Forest)
- confusion matrix per model
- feature importance rankings
- confidence score (`0-1`) for each prediction

## Risk Scoring Engine

Risk score range: `0-100`, with categorical tiering:

- `Low Risk` (0-40)
- `Medium Risk` (41-70)
- `High Risk` (71-100)

Score inputs:

- amount profile
- frequency profile
- country/device risk
- behavior deviation
- network centrality risk
- ML fraud probability
- rules-based score

## Network Intelligence

The platform builds an entity graph linking:

- users
- accounts
- devices
- IPs
- merchants

Using `NetworkX`, it estimates centrality-based network risk and highlights hub entities typical of mule networks or fraud rings.

## Real-Time Fraud Detection (Simulated)

The dashboard includes a live monitoring mode:

- incoming transaction stream simulation
- instant scoring and risk labeling
- automatic high-risk alert table
- SOC-style monitoring view

## Dashboard (Streamlit + Plotly)

Features:

- fintech/cyber dark mode UX
- core KPIs (fraud rate, alerts, average risk)
- risk distribution charts
- geolocation risk heatmap
- transaction velocity chart
- suspicious entity network panel
- live alerting simulation

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

1. Train and build dataset/models:

```bash
python run_pipeline.py
```

2. Launch dashboard:

```bash
streamlit run app/frontend/dashboard.py
```

3. Launch real-time scoring API:

```bash
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

API docs:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `GET /health`
- Single score: `POST /score`
- Batch score: `POST /score/batch`
- Simulated real-time alerts: `GET /realtime/simulated-alerts`

ML evaluation artifacts generated after training:

- `models/model_leaderboard.csv`
- `models/roc_curve.csv`
- `models/confusion_matrices.csv`
- `models/feature_importance.csv`

Windows troubleshooting:

- If `uvicorn` is not recognized, always use `python -m uvicorn ...` instead of `uvicorn ...`.
- Open `http://127.0.0.1:8000/docs` only after the API process is running in the terminal.
- If port 8000 is busy, run: `python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8010 --reload` and open `http://127.0.0.1:8010/docs`.

## Technical Methodology

1. Ingest transactions.
2. Engineer behavior and velocity features.
3. Apply rule-based fraud controls.
4. Build graph-based relationship risk.
5. Train ensemble models.
6. Generate unified risk score and tier.
7. Trigger visual alerts for high-risk activity.

## LinkedIn Portfolio Copy

### Professional Headline
`Senior Fraud Analytics | Financial Crime Intelligence | AI/ML Risk Engineering`

### Project Description (Ready to Post)

Built an **AI Fraud Detection & Risk Intelligence Platform** that simulates how modern banks and fintechs detect suspicious activity in near real-time.  
The solution combines **machine learning (Random Forest, XGBoost, Isolation Forest)**, **behavioral analytics**, **graph-based entity intelligence**, and a **risk scoring engine** to identify fraudulent transactions and prioritize investigations.

Key capabilities include anomaly detection, velocity checks, geolocation risk profiling, suspicious device/IP patterns, and SOC-style automated alerting via an interactive dashboard.

### Skills Demonstrated

- Fraud Detection
- Financial Crime Investigation
- AML Monitoring
- Risk Intelligence
- Behavioral Analytics
- Machine Learning for Fraud
- Python Data Engineering
- Streamlit / Plotly Visualization
- Network Analysis (NetworkX)

### Suggested Screenshot/Demo Set

- Executive KPI overview in dark mode
- High-risk alert queue table
- Global geolocation risk heatmap
- Transaction velocity + anomaly trend
- Suspicious entity network/hub nodes
- Real-time alert feed simulation

## Future Enhancements

- Kafka/Flink for true streaming pipelines
- Neo4j for large graph investigation workflows
- SHAP explainability for model governance
- Case management workflow integration (SAR/STR-ready)
- API-first microservice deployment (FastAPI)
