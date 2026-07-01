"""High-level prediction interface for FundingSignal."""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional

from .cox_model import CoxProportionalHazardsModel
from ..features.orchestrator import FeatureOrchestrator
from ..data.loader import DataLoader

logger = logging.getLogger(__name__)


class FundingPredictor:
    """High-level interface for Series A funding predictions."""
    
    def __init__(self):
        """Initialize predictor with model and feature components."""
        self.model = CoxProportionalHazardsModel()
        self.feature_orchestrator = FeatureOrchestrator()
        self.data_loader = DataLoader()
        self.survival_data = None
    
    def train_on_sample_data(self) -> Dict:
        """
        Train model using sample/demo data.
        
        Returns:
            Dictionary with training statistics
        """
        logger.info("Loading sample data...")
        companies, investors = self.data_loader.load_or_create_sample_data()
        
        logger.info("Creating feature matrix...")
        feature_matrix = self.feature_orchestrator.create_feature_matrix(
            companies, investors, scale=True
        )
        
        logger.info("Preparing survival data...")
        survival_data = self.model.prepare_survival_data(feature_matrix, companies)
        self.survival_data = survival_data
        
        logger.info("Training Cox model...")
        stats = self.model.fit(survival_data)
        
        return {
            'status': 'success',
            'model_stats': stats,
            'companies_count': len(companies),
            'investors_count': len(investors),
        }
    
    def predict(
        self,
        company_features: pd.DataFrame,
        months_ahead: int = 18
    ) -> Dict:
        """
        Predict Series A probability for companies.
        
        Args:
            company_features: Feature matrix for companies to predict
            months_ahead: Prediction horizon in months
        
        Returns:
            Dictionary with predictions and explanations
        """
        if not self.model.is_fitted:
            raise ValueError("Model not yet trained. Call train_on_sample_data() first.")
        
        # Get predictions
        probabilities = self.model.predict_series_a_probability(
            company_features,
            months_ahead=months_ahead
        )
        
        # Get hazard ratios for feature importance
        hazard_ratios = self.model.get_hazard_ratios()
        
        return {
            'probabilities': probabilities,
            'hazard_ratios': hazard_ratios,
            'top_features': hazard_ratios.head(10),
        }
    
    def get_model_summary(self) -> str:
        """Get human-readable model summary."""
        if not self.model.is_fitted:
            return "Model not yet trained."
        
        hazard_ratios = self.model.get_hazard_ratios()
        
        summary = f"""
FundingSignal Model Summary
============================
Concordance Index: {self.model.model.concordance_index_:.3f}
Log-Likelihood: {self.model.model.log_likelihood_:.2f}
AIC: {self.model.model.AIC_:.2f}

Top 5 Protective Factors (HR < 1):
{hazard_ratios[hazard_ratios < 1].head(5)}

Top 5 Risk Factors (HR > 1):
{hazard_ratios[hazard_ratios > 1].tail(5)}

Training Data:
- Total samples: {len(self.survival_data)}
- Series A events: {self.survival_data['E'].sum()}
- Event rate: {self.survival_data['E'].mean():.1%}
        """
        
        return summary
