# FundingSignal Installation Guide

Complete setup instructions for FundingSignal project.

## System Requirements

- **Python**: 3.11 or higher
- **OS**: macOS, Linux, or Windows (with WSL2 recommended)
- **RAM**: 4GB minimum, 8GB+ recommended
- **Disk Space**: 2GB for dependencies

## Step 1: Install Python

### macOS
```bash
# Using Homebrew
brew install python@3.11

# Verify installation
python3 --version  # Should be 3.11+
```

### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip

python3.11 --version
```

### Windows
Download from [python.org](https://www.python.org/downloads/) and run installer
- Check "Add Python to PATH"
- Check "Install pip"

## Step 2: Install Poetry (Recommended)

Poetry is the dependency manager for this project.

### macOS / Linux
```bash
curl -sSL https://install.python-poetry.org | python3 -

# Add to PATH
export PATH="$HOME/.local/bin:$PATH"

# Verify
poetry --version
```

### Windows
```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
```

## Step 3: Clone or Navigate to Project

```bash
cd /vercel/share/v0-project
# or
git clone <repo-url>
cd fundingsignal
```

## Step 4: Install Dependencies

### Option A: Using Poetry (Recommended)

```bash
# Install dependencies
poetry install

# Activate virtual environment
poetry shell

# Verify installation
python -c "import pandas; import lifelines; print('✓ Dependencies installed')"
```

### Option B: Using pip

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import pandas; import lifelines; print('✓ Dependencies installed')"
```

## Step 5: Verify Installation

Run the quick start script:

```bash
python main.py
```

Expected output:
```
================================================================================
FundingSignal: Startup Funding Prediction Model
================================================================================

[1/4] Initializing predictor...
[2/4] Training model on sample data...
✓ Model trained successfully!
  Concordance Index: 0.723
  Companies: 500
  Investors: 200

...
```

## Troubleshooting Installation

### Issue: `Python version too old`
**Solution:**
```bash
# Check your Python version
python3 --version

# Install Python 3.11+
# macOS: brew install python@3.11
# Ubuntu: sudo apt install python3.11
# Windows: Download from python.org
```

### Issue: `poetry: command not found`
**Solution:**
```bash
# Add Poetry to PATH
export PATH="$HOME/.local/bin:$PATH"

# Or reinstall Poetry
curl -sSL https://install.python-poetry.org | python3 -
```

### Issue: `No module named 'lifelines'`
**Solution:**
```bash
# Make sure you're in the Poetry shell
poetry shell

# Or reinstall dependencies
poetry install
```

### Issue: `Permission denied`
**Solution:**
```bash
# Make scripts executable
chmod +x scripts/*.py

# Or run with python
python scripts/train_model.py
```

### Issue: Port already in use (for API/Dashboard)
**Solution:**
```bash
# For Streamlit (change port)
streamlit run src/dashboard/app.py --server.port 8502

# For FastAPI (change port)
uvicorn src.api.app:app --port 8001
```

## Optional Installations

### Jupyter Notebook (for notebooks)
```bash
poetry add jupyter
jupyter notebook notebooks/
```

### Development Tools
```bash
# Code formatting
poetry add -D black

# Linting
poetry add -D ruff

# Type checking
poetry add -D mypy

# Testing
poetry add -D pytest pytest-cov
```

## Post-Installation Setup

### 1. Create Data Directory (Optional)
```bash
mkdir -p data/raw data/processed
```

### 2. Create Models Directory (Optional)
```bash
mkdir -p models
```

### 3. Test Each Component

**Test Data Loading:**
```python
from src.data.loader import DataLoader
loader = DataLoader()
companies, investors = loader.load_or_create_sample_data()
print(f"Loaded {len(companies)} companies")
```

**Test Feature Engineering:**
```python
from src.features.orchestrator import FeatureOrchestrator
orchestrator = FeatureOrchestrator()
# Features will be created when model is trained
```

**Test Model Training:**
```python
from src.models.predictor import FundingPredictor
predictor = FundingPredictor()
stats = predictor.train_on_sample_data()
print(f"Concordance Index: {stats['model_stats']['concordance_index']:.3f}")
```

## Running Different Interfaces

### 1. Streamlit Dashboard
```bash
streamlit run src/dashboard/app.py
# Open http://localhost:8501
```

### 2. FastAPI Server
```bash
uvicorn src.api.app:app --reload
# Open http://localhost:8000/docs
```

### 3. Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

### 4. CLI Scripts
```bash
# Train model
python scripts/train_model.py

# Make predictions
python scripts/predict.py companies.csv --output predictions.csv
```

## Virtual Environment Management

### Deactivate Environment
```bash
# If using Poetry
exit

# If using venv
deactivate
```

### Delete Environment
```bash
# If using Poetry
poetry env remove <env-name>

# If using venv
rm -rf venv
```

### List Environments
```bash
poetry env list
```

## Docker Installation (Optional)

For containerized deployment:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install Poetry
RUN pip install poetry

# Copy project files
COPY . .

# Install dependencies
RUN poetry install --no-dev

# Expose ports
EXPOSE 8000 8501

# Default to FastAPI
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0"]
```

Build and run:
```bash
docker build -t fundingsignal .
docker run -p 8000:8000 fundingsignal
```

## IDE Setup

### VS Code
1. Install "Python" extension
2. Select interpreter: Python 3.11 (Poetry)
3. Terminal uses Poetry automatically

### PyCharm
1. Settings → Project → Python Interpreter
2. Add Interpreter → Poetry Environment
3. Select "fundingsignal" project

### Jupyter Lab
```bash
poetry add jupyterlab
poetry run jupyter lab
```

## Updating Dependencies

### Update All Dependencies
```bash
poetry update
```

### Update Specific Package
```bash
poetry update pandas
```

### Add New Package
```bash
poetry add package-name
```

### Add Development Package
```bash
poetry add -D package-name
```

## Getting Help

- Check README.md for detailed documentation
- See QUICKSTART.md for common use cases
- Review PROJECT_SUMMARY.txt for architecture
- Examine source code in src/ directory

## Next Steps

1. Run `python main.py` to test installation
2. Read QUICKSTART.md for quick start guide
3. Explore notebooks/ for examples
4. Check README.md for full documentation

Happy modeling! 🚀
