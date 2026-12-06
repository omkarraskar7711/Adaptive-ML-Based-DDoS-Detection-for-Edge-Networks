# Project Report Template — Adaptive ML-Based DDoS Detection for Edge Networks

Fill every table ONLY from your own `reports/*.json` and terminal output. Do not copy numbers from elsewhere.

## Abstract
(150-200 words: problem, dataset, models, adaptive mechanism, what you measured, main finding including any trade-off such as higher false positives, key limitation.)

## 1. Introduction and objectives
- Why DDoS detection matters at the network edge (limited CPU/memory, need for low latency).
- Objectives: (1) classify benign vs attack flows, (2) compare Decision Tree / Random Forest / XGBoost, (3) monitor drift, (4) validated retraining, (5) report accuracy, latency, resource use.

## 2. Dataset
CIC-DDoS2019, 01-12 training day. Source: Canadian Institute for Cybersecurity. Describe: flow features (~80), label meaning, size, how you sampled (`--max-per-class`), cleaning steps, removed columns and why.

## 3. Methodology
3.1 Preprocessing and leakage controls  3.2 Chronological split (table from `data/processed/split_summary.json`)
3.3 Models and selection rule (validation F1)  3.4 Drift monitoring (PSI)  3.5 Controlled retraining and guards
3.6 Evaluation metrics: accuracy, precision, recall, F1, false-positive rate, latency, CPU, memory.

## 4. Results (from your runs)
| Model | Val F1 | Val recall | Val FPR | Train s | Latency ms/row |
|---|---|---|---|---|---|
| DecisionTree | | | | | |
| RandomForest | | | | | |
| XGBoost | | | | | |

| Split | Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| test | static | | | | | |
| test | adaptive | | | | | |
| final_test | static | | | | | |
| final_test | adaptive | | | | | |

Adaptation events table (batch, drift share, flags, decision, reason). Resource table (latency, CPU s, memory MB).
Include the confusion-matrix screenshots from the dashboard.

## 5. Discussion
Did adaptation help? On which families? What happened to false positives? What did the guards reject and why? What happened in the poison-rate stress test?

## 6. Limitations
(Copy and extend the README limitations.)

## 7. Future scope
Live flow export (CICFlowMeter/Zeek) and streaming inference; session-aware splits; other CIC-DDoS2019 day (03-11) as an external test; online/incremental learners; stronger poisoning defences; deployment on real edge hardware; integration with rate limiting or firewall rules.

## References
CIC-DDoS2019 dataset paper (Sharafaldin et al., 2019); scikit-learn; XGBoost; Streamlit.
