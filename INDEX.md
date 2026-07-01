# FundingSignal Project Index

Complete index and navigation guide for the FundingSignal project scaffold.

## Quick Links

| Purpose | File | Read Time |
|---------|------|-----------|
| **Get Started** | [QUICKSTART.md](QUICKSTART.md) | 5 min |
| **Install** | [INSTALLATION.md](INSTALLATION.md) | 10 min |
| **Architecture** | [PROJECT_SUMMARY.txt](PROJECT_SUMMARY.txt) | 10 min |
| **Full Docs** | [README.md](README.md) | 20 min |
| **Run Demo** | `python main.py` | 2 min |

## Directory Structure

```
fundingsignal/
├── src/                          # Source code (1,693 lines)
│   ├── data/                    # Data loading
│   │   └── loader.py            # DataLoader class
│   ├── features/                # Feature engineering
│   │   ├── network_features.py  # Investor network analysis
│   │   ├── nlp_features.py      # Text-based features
│   │   ├── macro_features.py    # Economic indicators
│   │   └── orchestrator.py      # Feature pipeline
│   ├── models/                  # Model training
│   │   ├── cox_model.py         # Cox Proportional Hazards
│   │   └── predictor.py         # Prediction interface
│   ├── api/                     # FastAPI backend
│   │   ├── app.py               # Application factory
│   │   └── routes.py            # API endpoints
│   └── dashboard/               # Streamlit UI
│       └── app.py               # Interactive dashboard
├── notebooks/                   # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   └── 02_feature_engineering.ipynb
├── scripts/                     # CLI tools
│   ├── train_model.py           # Training script
│   └── predict.py               # Prediction script
├── data/                        # Data directory
│   ├── raw/                     # CSV input data
│   └── processed/               # Processed cache
├── tests/                       # Unit tests (placeholder)
└── Documentation
    ├── README.md                # Complete guide (307 lines)
    ├── QUICKSTART.md            # Quick start (293 lines)
    ├── INSTALLATION.md          # Setup guide (376 lines)
    ├── PROJECT_SUMMARY.txt      # Architecture overview
    ├── requirements.txt         # Dependencies
    ├── pyproject.toml           # Poetry config
    └── main.py                  # Quick start demo
```

## 📚 Documentation Guide

### For Beginners
1. Start with **QUICKSTART.md** (5 min overview)
2. Run **`python main.py`** (see it work)
3. Choose your interface (Dashboard/API/Notebooks)

### For Understanding
1. Read **README.md** (comprehensive documentation)
2. Review **PROJECT_SUMMARY.txt** (architecture decisions)
3. Explore notebooks/ (working examples)

### For Development
1. Check **INSTALLATION.md** (detailed setup)
2. Examine **src/** structure (implementation details)
3. Review **pyproject.toml** (dependencies)

### For Troubleshooting
1. See **INSTALLATION.md** (common issues section)
2. Check README.md FAQ section
3. Examine source code comments

## 🚀 Quick Start (3 Steps)

### 1. Install
```bash
poetry install
poetry shell
```

### 2. Run Demo
```bash
python main.py
```

### 3. Choose Interface
```bash
# Interactive Dashboard
streamlit run src/dashboard/app.py

# REST API (with docs)
uvicorn src.api.app:app --reload

# Jupyter Notebooks
jupyter notebook notebooks/

# CLI Training
python scripts/train_model.py
```

## 📁 Module Guide

### src/data/ - Data Loading
**File:** `loader.py`
- `DataLoader` class: Load/create company and investor data
- `load_company_data()`: Quick load function
- `load_investor_data()`: Quick load function

**Use:** For loading CSV data or creating sample data

### src/features/ - Feature Engineering
**Files:**
- `network_features.py`: Investor network analysis (centrality, graph metrics)
- `nlp_features.py`: Text signal extraction
- `macro_features.py`: Economic indicators
- `orchestrator.py`: Unified feature pipeline

**Use:** Create feature matrix from raw data

### src/models/ - Model Training
**Files:**
- `cox_model.py`: Cox Proportional Hazards implementation
- `predictor.py`: High-level prediction interface

**Use:** Train model and make predictions

### src/api/ - FastAPI Backend
**Files:**
- `app.py`: FastAPI application setup
- `routes.py`: API endpoints (training, prediction, stats)

**Use:** REST API for predictions
**Access:** http://localhost:8000/docs

### src/dashboard/ - Streamlit UI
**File:** `app.py`

**Use:** Interactive web interface
**Run:** `streamlit run src/dashboard/app.py`

## 📖 Notebooks

### notebooks/01_data_exploration.ipynb
- Data distributions and statistics
- Funding stage analysis by sector
- Data quality checks
- **Purpose:** Understand the data

### notebooks/02_feature_engineering.ipynb
- Feature matrix creation
- Feature statistics and correlations
- Network feature visualization
- **Purpose:** Understand features

## 🛠️ CLI Scripts

### scripts/train_model.py
Train model from command line:
```bash
python scripts/train_model.py --model-path models/cox_model.pkl
```

### scripts/predict.py
Make batch predictions:
```bash
python scripts/predict.py companies.csv --output predictions.csv
```

## 📊 Key Features

| Feature | Location | Purpose |
|---------|----------|---------|
| Cox Model | `src/models/cox_model.py` | Time-to-event prediction |
| Network Analysis | `src/features/network_features.py` | Investor relationships |
| NLP Features | `src/features/nlp_features.py` | Text signals |
| Macro Features | `src/features/macro_features.py` | Market indicators |
| Dashboard | `src/dashboard/app.py` | Interactive UI |
| FastAPI | `src/api/routes.py` | REST API |
| Notebooks | `notebooks/` | Interactive examples |

## 🔧 Technology Stack

| Category | Technologies |
|----------|---------------|
| **Data Science** | pandas, numpy, scikit-learn |
| **Survival Analysis** | lifelines (Cox PH) |
| **NLP** | transformers, torch |
| **Networks** | networkx |
| **Visualization** | matplotlib, seaborn, SHAP |
| **API** | FastAPI, uvicorn |
| **Dashboard** | Streamlit |
| **Python** | 3.11+ |

## 📋 API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/train` | Train model |
| POST | `/api/predict` | Make predictions |
| GET | `/api/model/stats` | Get model statistics |
| GET | `/api/model/summary` | Get model summary |
| GET | `/api/health` | Health check |
| GET | `/docs` | Interactive API docs |

## 🎯 Use Cases

### Interactive Development
Use **Jupyter notebooks** for:
- Data exploration
- Feature engineering experimentation
- Model analysis

### Production Predictions
Use **FastAPI backend** for:
- REST API integration
- Batch processing
- Real-time predictions

### User Interface
Use **Streamlit dashboard** for:
- Non-technical users
- Visual model training
- Result interpretation

### Command Line
Use **CLI scripts** for:
- Automation
- Batch processing
- Server workflows

## 🧪 Testing & Validation

- Sample data: 500 companies, 200 investors, 30% event rate
- Model concordance: ~0.72
- Feature count: 20+ engineered features
- Training time: <1 minute on laptop

## 📞 Getting Help

1. **Quick answers:** QUICKSTART.md
2. **Setup issues:** INSTALLATION.md
3. **Architecture questions:** PROJECT_SUMMARY.txt
4. **Detailed info:** README.md
5. **Code examples:** notebooks/
6. **Implementation details:** src/ source code

## 🔄 Workflow Examples

### Train and Predict (Python)
```python
from src.models.predictor import FundingPredictor

predictor = FundingPredictor()
stats = predictor.train_on_sample_data()
predictions = predictor.predict(feature_matrix)
```

### Train and Predict (CLI)
```bash
python scripts/train_model.py
python scripts/predict.py companies.csv --output predictions.csv
```

### Train and Predict (API)
```bash
curl -X POST http://localhost:8000/api/train
curl -X POST http://localhost:8000/api/predict -d '[...]'
```

### Explore Data (Notebook)
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## 📌 Key Concepts

**Cox Proportional Hazards:** Survival analysis model for time-to-event prediction

**Hazard Ratio:** Multiplicative effect on probability per unit increase in feature

**Concordance Index:** Model performance metric (0.5=random, 1.0=perfect)

**Censoring:** Companies that haven't achieved Series A yet

**Feature Orchestration:** Automated pipeline for creating all features

## 🚀 Next Steps

1. Read QUICKSTART.md
2. Run `python main.py`
3. Explore dashboards/APIs
4. Review notebooks
5. Check README for deeper understanding

## 📞 Support

- Documentation: See README.md
- Setup issues: See INSTALLATION.md
- Quick start: See QUICKSTART.md
- Architecture: See PROJECT_SUMMARY.txt
- Code examples: See notebooks/

---

**Last Updated:** 2024
**Project Version:** 0.1.0
**Python Version:** 3.11+
