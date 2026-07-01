# FundingSignal

**Startup funding trajectory prediction model using survival analysis and machine learning.**

Predicts the probability of Series A funding within 18 months for early-stage startups by analyzing network features, founder/company text signals, and macro-economic indicators.

## Overview

FundingSignal combines:
- **Survival Analysis** (Cox Proportional Hazards) for time-to-event modeling
- **Network Analysis** (investor centrality, graph features) 
- **NLP** (text embeddings, semantic signals)
- **Macro Signals** (interest rates, VC activity, market sentiment)

## Project Structure

```
fundingsignal/
├── src/                          # Source code
│   ├── data/                    # Data loading and preprocessing
│   │   ├── loader.py           # DataLoader class
│   │   └── __init__.py
│   ├── features/               # Feature engineering modules
│   │   ├── network_features.py # Investor network features
│   │   ├── nlp_features.py     # Text-based features
│   │   ├── macro_features.py   # Economic indicators
│   │   ├── orchestrator.py     # Feature pipeline orchestrator
│   │   └── __init__.py
│   ├── models/                 # Model training and prediction
│   │   ├── cox_model.py        # Cox PH implementation
│   │   ├── predictor.py        # High-level prediction interface
│   │   └── __init__.py
│   ├── api/                    # FastAPI backend
│   │   ├── app.py              # FastAPI application
│   │   ├── routes.py           # API endpoints
│   │   └── __init__.py
│   └── dashboard/              # Streamlit dashboard
│       └── app.py              # Dashboard UI
├── notebooks/                   # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   └── 02_feature_engineering.ipynb
├── scripts/                     # CLI scripts
│   ├── train_model.py          # Train model script
│   └── predict.py              # Prediction script
├── data/                       # Data directory
│   ├── raw/                    # Raw CSV data
│   └── processed/              # Processed/cached data
├── tests/                      # Unit tests
├── pyproject.toml              # Poetry dependencies
└── README.md
```

## Installation

### Using Poetry (Recommended)

```bash
poetry install
poetry shell
```

### Using pip

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Train the Model

**Using CLI:**
```bash
python scripts/train_model.py --model-path models/cox_model.pkl
```

**Using Python:**
```python
from src.models.predictor import FundingPredictor

predictor = FundingPredictor()
stats = predictor.train_on_sample_data()
print(f"Concordance Index: {stats['model_stats']['concordance_index']:.3f}")
```

### 2. Make Predictions

**Using CLI:**
```bash
python scripts/predict.py data/companies.csv --output predictions.csv --months 18
```

**Using Python:**
```python
import pandas as pd
from src.models.predictor import FundingPredictor

predictor = FundingPredictor()
predictor.train_on_sample_data()

# Create feature matrix
companies = pd.read_csv('companies.csv')
predictions = predictor.predict(feature_matrix, months_ahead=18)
print(predictions['probabilities'])
```

### 3. Run Streamlit Dashboard

```bash
streamlit run src/dashboard/app.py
```

Then open http://localhost:8501 in your browser.

### 4. Run FastAPI Backend

```bash
uvicorn src.api.app:app --reload --port 8000
```

API docs available at http://localhost:8000/docs

## Feature Engineering

### Network Features
- **Investor Centrality**: Degree, betweenness, closeness, eigenvector centrality
- **Network Position**: Number of investors, average AUM, investor types
- **Co-investment Patterns**: Network of co-investors for each company

### NLP Features
- **Company Name**: Technical keywords, length
- **Description**: Growth signals, sentiment, embeddings
- **Sector**: Industry classification signals
- **Text Embeddings**: Low-dimensional semantic representations

### Macro Features
- **Interest Rates**: Federal funds rate, credit conditions
- **VC Activity**: Total funding volume, deal count, average deal size
- **Market Sentiment**: Investor confidence, risk appetite
- **Economic Indicators**: Inflation, tech stock performance, GDP growth

## Model: Cox Proportional Hazards

The Cox model estimates the hazard rate (instantaneous probability) of Series A funding given company characteristics:

$$h(t|X) = h_0(t) \exp(\beta^T X)$$

Where:
- $h(t|X)$ = hazard rate at time t given covariates X
- $h_0(t)$ = baseline hazard
- $\beta$ = coefficients (log hazard ratios)

**Advantages:**
- Interpretable hazard ratios
- Handles censoring (companies not yet funded)
- Proportional hazards assumption for linear covariate effects
- No distributional assumptions

## Notebooks

### 01_data_exploration.ipynb
Exploratory data analysis of companies and investors:
- Data distributions
- Funding stage breakdown
- Sector analysis
- Data quality checks

### 02_feature_engineering.ipynb
Feature engineering pipeline walkthrough:
- Feature matrix creation
- Statistical properties
- Feature importance baseline
- Correlation analysis

## API Endpoints (FastAPI)

### POST /api/train
Train the model on sample data.

```bash
curl -X POST http://localhost:8000/api/train
```

### POST /api/predict
Predict Series A probability for companies.

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '[{"company_id": "COMP_001", "company_name": "TechStartup", ...}]'
```

### GET /api/model/stats
Get model training statistics.

```bash
curl http://localhost:8000/api/model/stats
```

### GET /api/health
Health check endpoint.

```bash
curl http://localhost:8000/api/health
```

## Configuration

### Environment Variables

```bash
# Optional: Set data directory
export FUNDINGSIGNAL_DATA_DIR=data

# Optional: Set model path
export FUNDINGSIGNAL_MODEL_PATH=models/cox_model.pkl

# API
export API_HOST=0.0.0.0
export API_PORT=8000
```

## Data Format

### Companies CSV
```csv
company_id,company_name,founded_year,sector,raised_amount,num_employees,burn_rate_monthly,revenue_annual,series_a_achieved,months_since_last_funding
COMP_001,TechStartup Inc,2020,FinTech,5000000,50,50000,1000000,0,12
```

### Investors CSV
```csv
investor_id,investor_name,investor_type,num_investments,aum_millions
INV_001,Venture Capital Fund,VC,150,500
```

## Performance

- **Concordance Index**: ~0.72 (sample data baseline)
- **Training Time**: <1 minute on 500 companies
- **Prediction Latency**: ~50ms per company

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Quality
```bash
# Format code
black src/ scripts/ notebooks/

# Lint
ruff check src/

# Type checking
mypy src/
```

## Next Steps

1. **Real Data Integration**
   - Connect to Crunchbase/PitchBook APIs for real cap table data
   - Implement OAuth for investor network access
   - Add founder/company text data from LinkedIn, websites

2. **Model Improvements**
   - Implement ensemble methods (Random Forest + Cox)
   - Add time-varying covariates
   - Implement competing risks model (Series A vs acquisition vs failure)
   - Add explainability with SHAP values

3. **Production Deployment**
   - Model versioning with MLflow
   - A/B testing framework
   - Monitoring and retraining pipeline
   - Docker containerization

4. **Feature Expansion**
   - Founder background and track record
   - Patent and publication signals
   - Customer acquisition cost and retention
   - Market size and competitive landscape

## Requirements

- Python 3.11+
- Poetry (dependency management)
- pandas, numpy, scikit-learn
- lifelines (survival analysis)
- transformers (NLP)
- fastapi, uvicorn (API)
- streamlit (Dashboard)
- networkx (Graph analysis)

See `pyproject.toml` for full dependency list.

## License

MIT

## Contact

FundingSignal Team
