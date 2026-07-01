"""API routes for FundingSignal."""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, List, Optional
import logging

from ..models.predictor import FundingPredictor
from ..features.orchestrator import FeatureOrchestrator
from ..data.loader import DataLoader

logger = logging.getLogger(__name__)
router = APIRouter()

# Global predictor instance
predictor: Optional[FundingPredictor] = None
is_training = False


class CompanyInput(BaseModel):
    """Input model for company data."""
    company_id: str
    company_name: str
    founded_year: int
    sector: str
    raised_amount: float
    num_employees: int
    burn_rate_monthly: float
    revenue_annual: float
    months_since_last_funding: int


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    company_id: str
    company_name: str
    series_a_probability: float
    confidence: str
    risk_level: str


class ModelStatsResponse(BaseModel):
    """Response model for model statistics."""
    is_trained: bool
    concordance_index: Optional[float] = None
    num_features: Optional[int] = None
    num_samples: Optional[int] = None
    event_count: Optional[int] = None


@router.post("/train")
async def train_model(background_tasks: BackgroundTasks):
    """
    Train the model using sample data.
    
    This endpoint trains the Cox Proportional Hazards model on sample data.
    Training happens in the background.
    """
    global predictor, is_training
    
    if is_training:
        raise HTTPException(status_code=400, detail="Training already in progress")
    
    is_training = True
    
    try:
        predictor = FundingPredictor()
        stats = predictor.train_on_sample_data()
        
        logger.info(f"Model training completed: {stats}")
        
        return {
            "status": "success",
            "message": "Model trained successfully",
            "stats": stats
        }
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        is_training = False


@router.get("/model/stats")
async def get_model_stats() -> Dict:
    """Get model statistics and training status."""
    if predictor is None:
        return {
            "is_trained": False,
            "message": "Model not yet trained. Call /train endpoint first."
        }
    
    if not predictor.model.is_fitted:
        return {"is_trained": False}
    
    return {
        "is_trained": True,
        "concordance_index": predictor.model.model.concordance_index_,
        "num_features": predictor.model.model.params_.shape[0],
        "num_samples": len(predictor.survival_data),
        "event_count": int(predictor.survival_data['E'].sum()),
    }


@router.post("/predict")
async def predict_funding(companies: List[CompanyInput]) -> List[PredictionResponse]:
    """
    Predict Series A funding probability for companies.
    
    Args:
        companies: List of company data
    
    Returns:
        List of predictions with probabilities and risk levels
    """
    if predictor is None or not predictor.model.is_fitted:
        raise HTTPException(
            status_code=400,
            detail="Model not trained. Call /train endpoint first."
        )
    
    try:
        # Create feature matrix for companies
        import pandas as pd
        companies_df = pd.DataFrame([c.dict() for c in companies])
        
        # For demo, create dummy features
        feature_matrix = _create_dummy_features(companies_df)
        
        # Get predictions
        predictions = predictor.predict(feature_matrix, months_ahead=18)
        probs = predictions['probabilities']
        
        # Format responses
        responses = []
        for i, company in enumerate(companies):
            prob = float(probs[i])
            responses.append(PredictionResponse(
                company_id=company.company_id,
                company_name=company.company_name,
                series_a_probability=prob,
                confidence="High" if 0.3 < prob < 0.7 else "Low",
                risk_level=_get_risk_level(prob),
            ))
        
        return responses
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/summary")
async def get_model_summary() -> Dict:
    """Get human-readable model summary."""
    if predictor is None or not predictor.model.is_fitted:
        raise HTTPException(
            status_code=400,
            detail="Model not trained yet."
        )
    
    return {
        "summary": predictor.get_model_summary(),
        "top_features": predictor.model.get_hazard_ratios().head(10).to_dict()
    }


@router.get("/health")
async def health_check() -> Dict:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_trained": predictor is not None and predictor.model.is_fitted,
    }


def _create_dummy_features(companies_df: pd.DataFrame) -> pd.DataFrame:
    """Create dummy feature matrix matching model expectations."""
    import pandas as pd
    import numpy as np
    
    # This is a placeholder - in production, use real feature engineering
    n = len(companies_df)
    
    features = pd.DataFrame({
        'avg_investor_degree_centrality': np.random.random(n),
        'max_investor_betweenness': np.random.random(n),
        'avg_investor_eigenvector': np.random.random(n),
        'num_investors': np.random.randint(1, 10, n),
        'avg_investor_aum': np.random.exponential(100, n),
        'name_length': [len(c) for c in companies_df['company_name']],
        'name_has_tech_keywords': np.random.randint(0, 2, n),
        'sector_is_deeptech': [1 if s in ['DeepTech', 'HealthTech'] else 0 for s in companies_df['sector']],
        'description_length': np.random.randint(100, 1000, n),
        'description_has_growth_signals': np.random.randint(0, 2, n),
        'text_embedding_dim_0': np.random.random(n),
        'text_embedding_dim_1': np.random.random(n),
        'text_embedding_dim_2': np.random.random(n),
        'federal_funds_rate': np.full(n, 5.0),
        'vc_funding_volume_billions': np.full(n, 2.0),
        'market_sentiment_score': np.full(n, 0.5),
        'inflation_rate': np.full(n, 0.08),
        'tech_stock_performance': np.full(n, 1.5),
        'founded_year': companies_df['founded_year'],
        'raised_amount': companies_df['raised_amount'],
        'num_employees': companies_df['num_employees'],
        'burn_rate_monthly': companies_df['burn_rate_monthly'],
        'revenue_annual': companies_df['revenue_annual'],
        'months_since_last_funding': companies_df['months_since_last_funding'],
    })
    
    return features.set_index(companies_df['company_id'])


def _get_risk_level(probability: float) -> str:
    """Map probability to risk level."""
    if probability < 0.2:
        return "Very High"
    elif probability < 0.4:
        return "High"
    elif probability < 0.6:
        return "Medium"
    elif probability < 0.8:
        return "Low"
    else:
        return "Very Low"
