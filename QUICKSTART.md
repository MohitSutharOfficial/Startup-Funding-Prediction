# FundingSignal Quick Start Guide

Get up and running with FundingSignal in 5 minutes.

## Prerequisites

- Python 3.11 or higher
- pip or Poetry

## Installation (2 minutes)

### Option 1: Using Poetry (Recommended)

```bash
# Install Poetry if not already installed
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install

# Activate virtual environment
poetry shell
```

### Option 2: Using pip

```bash
pip install -r requirements.txt
```

## Run Complete Demo (1 minute)

Start with the demo script to see the entire workflow:

```bash
python main.py
```

This will:
1. Load sample company and investor data
2. Engineer features (network, NLP, macro signals)
3. Train Cox Proportional Hazards model
4. Make sample predictions
5. Display model summary and predictions

**Expected Output:**
```
Model trained successfully!
  Concordance Index: 0.723
  Companies: 500
  Investors: 200

Predictions:
  TechStartup Inc: 42.3% (Risk: Medium)
  FinTech Solutions: 65.7% (Risk: Low)

Next steps:
  • Run Streamlit dashboard: streamlit run src/dashboard/app.py
  • Start FastAPI server: uvicorn src.api.app:app --reload
  ...
```

## 3 Ways to Use FundingSignal

### Way 1: Streamlit Dashboard (Visual)

```bash
streamlit run src/dashboard/app.py
```

Then open http://localhost:8501 in your browser.

**Features:**
- Interactive model training
- Real-time predictions
- Feature importance visualization
- Model performance metrics

### Way 2: FastAPI Server (API)

```bash
uvicorn src.api.app:app --reload
```

API available at http://localhost:8000

**Key Endpoints:**
- `POST /api/train` - Train the model
- `POST /api/predict` - Make predictions
- `GET /api/model/stats` - Get model stats
- `GET /docs` - Interactive API docs

**Example Prediction:**
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '[{
    "company_id": "COMP_001",
    "company_name": "TechStartup Inc",
    "founded_year": 2020,
    "sector": "DeepTech",
    "raised_amount": 5000000,
    "num_employees": 50,
    "burn_rate_monthly": 50000,
    "revenue_annual": 1000000,
    "months_since_last_funding": 12
  }]'
```

### Way 3: Command Line (Scripts)

#### Train Model
```bash
python scripts/train_model.py --model-path models/cox_model.pkl
```

#### Make Predictions
```bash
# First, create a CSV file with company data
python scripts/predict.py companies.csv --output predictions.csv
```

**CSV Format:**
```csv
company_id,company_name,founded_year,sector,raised_amount,num_employees,burn_rate_monthly,revenue_annual,months_since_last_funding
COMP_001,TechStartup Inc,2020,DeepTech,5000000,50,50000,1000000,12
```

## Explore with Jupyter Notebooks (2 minutes)

Start Jupyter:
```bash
jupyter notebook notebooks/
```

### Available Notebooks:

1. **01_data_exploration.ipynb**
   - Understand the data
   - Visualize distributions
   - Data quality checks

2. **02_feature_engineering.ipynb**
   - See features in action
   - Explore feature correlations
   - Understand importance

## Python API (In Your Code)

Use FundingSignal directly in your Python applications:

```python
from src.models.predictor import FundingPredictor
from src.data.loader import DataLoader
import pandas as pd

# Initialize
predictor = FundingPredictor()

# Train on sample data
stats = predictor.train_on_sample_data()
print(f"Model trained! Concordance: {stats['model_stats']['concordance_index']:.3f}")

# Make predictions
companies = pd.DataFrame({
    'company_id': ['COMP_001'],
    'company_name': ['My Company'],
    'founded_year': [2020],
    # ... (other fields)
})

# Create features and predict
from src.api.routes import _create_dummy_features
features = _create_dummy_features(companies)
predictions = predictor.predict(features, months_ahead=18)

print(f"Series A Probability: {predictions['probabilities'][0]:.1%}")
```

## Project Structure

```
fundingsignal/
├── src/                    # Source code
│   ├── data/              # Data loading
│   ├── features/          # Feature engineering
│   ├── models/            # Model training
│   ├── api/               # FastAPI backend
│   └── dashboard/         # Streamlit UI
├── notebooks/             # Jupyter notebooks
├── scripts/               # CLI scripts
├── main.py                # Quick start script
├── pyproject.toml         # Dependencies
└── README.md              # Full documentation
```

## Understanding the Output

### Concordance Index
- **Range**: 0.5 to 1.0
- **0.5**: Random predictions
- **1.0**: Perfect predictions
- **0.7+**: Good model

### Risk Levels
- **Very High (< 20%)**: Low chance of Series A
- **High (20-40%)**: Below average
- **Medium (40-60%)**: Average
- **Low (60-80%)**: Above average
- **Very Low (> 80%)**: High chance of Series A

### Hazard Ratios
- **< 1**: Protective factor (decreases risk)
- **> 1**: Risk factor (increases risk)
- **Example**: HR = 1.5 means 50% increase in hazard per unit increase

## Common Issues & Solutions

### Issue: `ModuleNotFoundError: No module named 'lifelines'`
**Solution:**
```bash
poetry install
# or
pip install lifelines
```

### Issue: `Port already in use (FastAPI)`
**Solution:**
```bash
uvicorn src.api.app:app --reload --port 8001
```

### Issue: Streamlit not starting
**Solution:**
```bash
pip install --upgrade streamlit
streamlit run src/dashboard/app.py
```

## Next Steps

1. **Explore the Dashboard**
   - Train the model interactively
   - Make predictions for your companies
   - Visualize feature importance

2. **Read the Full Documentation**
   - See `README.md` for comprehensive guide
   - Understand the model architecture
   - Learn about feature engineering

3. **Try Real Data**
   - Connect to your own data sources
   - Customize feature engineering
   - Retrain with your data

4. **Deploy to Production**
   - Use FastAPI for serving predictions
   - Set up model versioning
   - Implement monitoring

## Support

For issues or questions:
1. Check the README.md for detailed docs
2. Review notebooks for examples
3. Examine source code in `src/`
4. Check API documentation at http://localhost:8000/docs

## Quick Reference

```bash
# Run everything
python main.py

# Train model
python scripts/train_model.py

# Start dashboard
streamlit run src/dashboard/app.py

# Start API
uvicorn src.api.app:app --reload

# Explore data
jupyter notebook notebooks/01_data_exploration.ipynb

# Make predictions (CLI)
python scripts/predict.py companies.csv --output predictions.csv
```

Happy modeling!
