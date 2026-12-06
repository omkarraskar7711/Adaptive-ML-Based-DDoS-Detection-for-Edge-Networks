# 🛡️ Adaptive ML-Based DDoS Detection for Edge Networks

An intelligent machine learning system that detects DDoS attacks and adapts to new attack patterns using drift detection and automated retraining.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.56%25-brightgreen.svg)](reports/)

## 🌟 Key Features

- ✅ **99.56% Accuracy** on known attacks
- ✅ **99.79% Accuracy** on novel attacks (adaptive model)
- ✅ **Zero False Alarms** on test set
- ✅ **6.36ms Inference Time** - suitable for edge deployment
- ✅ **Adaptive Learning** - automatically retrains on new patterns
- ✅ **Interactive Dashboard** - React + Flask REST API
- ✅ **Drift Detection** - PSI-based monitoring
- ✅ **Guard Set Validation** - prevents bad model updates

## 🎯 Project Overview

This project implements an adaptive machine learning system for DDoS detection that:
- Trains on CIC-DDoS2019 dataset with 11,272 network flows
- Compares 3 ML algorithms (Decision Tree, Random Forest, XGBoost)
- Monitors incoming data for drift using Population Stability Index (PSI)
- Automatically retrains when drift or performance degradation detected
- Validates new models with guard sets before deployment
- Provides real-time predictions via interactive web dashboard

## 📊 Performance Results

| Metric | Test Set | Novel Attacks |
|--------|----------|---------------|
| **Accuracy** | 99.56% | 99.79% (adaptive) |
| **Precision** | 100% | 99.86% |
| **Recall** | 99.44% | 99.90% |
| **F1-Score** | 99.72% | 99.88% |
| **False Positive Rate** | 0% | 0.85% |
| **Inference Time** | 6.36ms | 6.36ms |

### Novel Attack Improvement:
- Static Model: 96.63% accuracy
- **Adaptive Model: 99.79% accuracy** (+3.16% improvement!)
- Catches **109 more attacks** than static model

## 🏗️ Architecture

```
Raw Data (CIC-DDoS2019)
    ↓
Data Preprocessing (prepare_data.py)
    ↓
Model Training (train.py) → 3 algorithms compared
    ↓
Static Model (Decision Tree selected)
    ↓
Adaptive Learning (adapt.py)
    ├── Drift Detection (PSI)
    ├── Performance Monitoring
    ├── Controlled Retraining
    └── Guard Set Validation
    ↓
Web Dashboard (Flask + React)
    ├── Real-time Predictions
    ├── Model Comparison
    ├── Evaluation Metrics
    └── Adaptation History
```

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.9+
Node.js 16+
npm or yarn
```

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/omkarraskar7711/Adaptive-ML-Based-DDoS-Detection-for-Edge-Networks.git
cd Adaptive-ML-Based-DDoS-Detection-for-Edge-Networks
```

2. **Set up Python environment:**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

3. **Install frontend dependencies:**
```bash
cd frontend
npm install
npm run build
cd ..
```

4. **Copy frontend to backend:**
```bash
# Windows
xcopy /E /I frontend\dist backend\static

# Linux/Mac
cp -r frontend/dist/* backend/static/
```

### Running the Dashboard

**Option 1: Simple Start**
```bash
python backend/api.py
```

**Option 2: Clean Start (Recommended)**
```bash
.\start_fresh.ps1  # Windows
./start_fresh.sh   # Linux/Mac
```

Then open: **http://localhost:5000**

## 📂 Project Structure

```
ddos-adaptive/
├── backend/
│   ├── api.py                 # Flask REST API
│   └── static/                # Built React frontend
├── frontend/
│   ├── src/
│   │   ├── components/        # React components
│   │   ├── App.tsx
│   │   └── Dashboard.tsx
│   └── package.json
├── src/
│   ├── common.py              # Shared utilities
│   ├── prepare_data.py        # Data preprocessing
│   ├── train.py               # Model training
│   ├── evaluate.py            # Model evaluation
│   ├── drift.py               # Drift detection
│   └── adapt.py               # Adaptive learning
├── data/
│   ├── raw/                   # CIC-DDoS2019 dataset
│   └── processed/             # Cleaned data
├── models/                    # Trained models
├── reports/                   # Analysis reports
├── requirements.txt           # Python dependencies
└── README.md
```

## 📊 Dataset

**CIC-DDoS2019** from Canadian Institute for Cybersecurity
- **Training:** 11,272 flows (79% attack, 21% benign)
- **Test:** 2,252 flows
- **Features:** 65 network flow characteristics
- **Attack Types:** 10+ different DDoS attack families

**Data Processing:**
- ✅ 0 missing values (median imputation)
- ✅ 0 duplicates (removed)
- ✅ Chronological split (no data leakage)
- ✅ Clean column names
- ✅ Balanced across splits

## 🤖 Machine Learning Models

### Models Compared:

1. **Decision Tree** ⭐ (Selected)
   - Accuracy: 99.87%
   - Latency: 6.36ms
   - Training: 0.71s
   - **Why:** Best balance of speed and accuracy

2. **Random Forest**
   - Accuracy: 99.73%
   - Latency: 15.32ms
   - Training: 0.46s
   - Not selected: Slower inference

3. **XGBoost**
   - Accuracy: 99.87%
   - Latency: 5.94ms
   - Training: 4.33s
   - Not selected: Much slower training

### Adaptive Mechanism:

**Drift Detection:**
- Population Stability Index (PSI) on top 20 features
- Triggers when 30% of features have PSI > 0.25

**Retraining:**
- Controlled retraining with new data (capped at 50%)
- Guard set validation before deployment
- Frozen validation set check

**Deployment Criteria:**
- Must improve guard set by ≥0.5%
- Must not degrade validation F1 by >1%
- Must not increase FPR by >3%

## 📈 Dashboard Features

### 4 Interactive Panels:

1. **Overview**
   - System metrics (CPU, Memory)
   - Available models
   - Quick statistics

2. **Predictions**
   - Upload CSV or use test sample
   - Real-time predictions
   - Confusion matrix
   - Performance metrics

3. **Evaluation**
   - Model comparison charts
   - ROC curves
   - Latency analysis
   - Resource usage

4. **Adaptation**
   - Adaptation history
   - Drift detection events
   - Static vs Adaptive comparison
   - Performance trends

## 🧪 Testing

### Run Tests:
```bash
# Test model accuracy
python test_model_accuracy.py

# Check data quality
python check_data.py

# Test API
curl http://localhost:5000/api/models
```

### Expected Results:
- ✅ All 3 models loaded
- ✅ 99%+ accuracy on test set
- ✅ 0 false alarms
- ✅ Fast inference (<10ms)

## 📚 Documentation

- [Quick Start Guide](QUICKSTART.md)
- [Dashboard Features](DASHBOARD_FEATURES.md)
- [Deployment Guide](DEPLOYMENT.md)
- [Viva Questions](docs/VIVA_QUESTIONS.md)
- [Project Overview](docs/PROJECT_OVERVIEW.md)

## 🎓 Academic Use

This project was developed as a final year project for ML course. Key contributions:

1. **Adaptive Learning Mechanism** - Novel approach to handle evolving attacks
2. **Guard Set Validation** - Prevents bad model updates
3. **Production-Ready Dashboard** - Interactive React + Flask architecture
4. **Comprehensive Evaluation** - Tests on novel attacks never seen in training

### Results Published:
- Accuracy: 99.56% on known attacks
- Novel Attack Detection: 99.79% (adaptive)
- Inference: 6.36ms (edge-ready)

## 🛠️ Technologies Used

**Backend:**
- Python 3.14
- Flask (REST API)
- scikit-learn (ML)
- pandas, NumPy (Data processing)
- XGBoost (Gradient boosting)

**Frontend:**
- React 18
- TypeScript
- Vite (Build tool)
- Recharts (Visualization)

**ML Algorithms:**
- Decision Tree (CART)
- Random Forest (Ensemble)
- XGBoost (Gradient Boosting)

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@misc{ddos-adaptive-2024,
  author = {Omkar Raskar},
  title = {Adaptive ML-Based DDoS Detection for Edge Networks},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/omkarraskar7711/Adaptive-ML-Based-DDoS-Detection-for-Edge-Networks}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## ⚠️ Limitations

- Offline system (not real-time traffic capture)
- Assumes labeled data available after delay
- Tested on CIC-DDoS2019 only
- No live firewall integration
- Detection only (no blocking)

## 🔮 Future Work

- [ ] Real-time traffic integration (Zeek/Suricata)
- [ ] Deep learning models (LSTM/CNN)
- [ ] Multi-class classification (specific attack types)
- [ ] Explainable AI (SHAP values)
- [ ] Distributed deployment (Docker/K8s)
- [ ] Federated learning

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## 👤 Author

**Omkar Raskar**
- GitHub: [@omkarraskar7711](https://github.com/omkarraskar7711)
- Project: [Adaptive ML-Based DDoS Detection](https://github.com/omkarraskar7711/Adaptive-ML-Based-DDoS-Detection-for-Edge-Networks)

## 🙏 Acknowledgments

- CIC-DDoS2019 dataset from Canadian Institute for Cybersecurity
- scikit-learn and XGBoost communities
- React and Flask frameworks

## 📞 Support

For questions or issues:
1. Open an issue on GitHub
2. Check [Documentation](docs/)
3. Review [FAQ](docs/FAQ.md)

---

**⭐ If you find this project useful, please give it a star!**

**Made with ❤️ for Network Security Research**
