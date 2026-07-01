"""Cox Proportional Hazards survival analysis model."""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple, Optional
import pickle
from pathlib import Path

try:
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test
except ImportError:
    CoxPHFitter = None
    logrank_test = None

logger = logging.getLogger(__name__)


class CoxProportionalHazardsModel:
    """
    Cox Proportional Hazards model for predicting Series A funding within 18 months.
    
    This model estimates the hazard rate (instantaneous probability) of achieving
    Series A funding given company characteristics.
    """
    
    def __init__(self, duration_col: str = "months_since_founded", 
                 event_col: str = "series_a_achieved"):
        """
        Initialize Cox model.
        
        Args:
            duration_col: Name of column with time to event (months)
            event_col: Name of column indicating event (Series A achieved)
        """
        if CoxPHFitter is None:
            raise ImportError("lifelines package required: pip install lifelines")
        
        self.model = CoxPHFitter()
        self.duration_col = duration_col
        self.event_col = event_col
        self.feature_names = None
        self.is_fitted = False
    
    def prepare_survival_data(
        self,
        feature_matrix: pd.DataFrame,
        companies: pd.DataFrame,
        event_timeframe_months: int = 18
    ) -> pd.DataFrame:
        """
        Prepare survival analysis dataset.
        
        Args:
            feature_matrix: Feature matrix from FeatureOrchestrator
            companies: Original company data
            event_timeframe_months: Target timeframe for Series A (default 18 months)
        
        Returns:
            DataFrame ready for Cox regression with duration and event columns
        """
        # Merge features with company data
        survival_data = feature_matrix.copy()
        
        # Add time to event (months since founding)
        current_year = 2024
        companies_indexed = companies.set_index('company_id')
        survival_data['months_since_founded'] = (
            (current_year - companies_indexed['founded_year']) * 12 +
            companies_indexed.get('months_since_last_funding', 0)
        )
        
        # Cap at timeframe and add small noise to avoid ties
        survival_data['T'] = np.minimum(
            survival_data['months_since_founded'],
            event_timeframe_months
        )
        survival_data['T'] = survival_data['T'] + np.random.normal(0, 0.01, len(survival_data))
        survival_data['T'] = np.maximum(survival_data['T'], 0.1)
        
        # Event indicator (1 if Series A achieved, 0 if censored)
        survival_data['E'] = companies_indexed['series_a_achieved'].values
        
        logger.info(f"Prepared survival data: {survival_data.shape[0]} samples, "
                   f"Event rate: {survival_data['E'].mean():.1%}")
        
        return survival_data
    
    def fit(self, survival_data: pd.DataFrame, exclude_cols: list = None) -> Dict:
        """
        Fit Cox Proportional Hazards model.
        
        Args:
            survival_data: Prepared survival dataset
            exclude_cols: Columns to exclude from features
        
        Returns:
            Dictionary with model statistics
        """
        if exclude_cols is None:
            exclude_cols = ['T', 'E']
        
        # Select feature columns
        feature_cols = [col for col in survival_data.columns if col not in exclude_cols]
        self.feature_names = feature_cols
        
        # Fit the model
        self.model.fit(
            survival_data[feature_cols + ['T', 'E']],
            duration_col='T',
            event_col='E'
        )
        
        self.is_fitted = True
        
        # Get model statistics
        stats = {
            'concordance_index': self.model.concordance_index_,
            'log_likelihood': self.model.log_likelihood_,
            'AIC': self.model.AIC_,
            'num_features': len(feature_cols),
            'num_samples': len(survival_data),
            'event_count': survival_data['E'].sum(),
        }
        
        logger.info(f"✓ Cox model fitted. Concordance Index: {stats['concordance_index']:.3f}")
        logger.info(f"  Features: {len(feature_cols)} | Samples: {len(survival_data)} | Events: {int(stats['event_count'])}")
        
        return stats
    
    def predict_series_a_probability(
        self,
        X: pd.DataFrame,
        months_ahead: int = 18
    ) -> np.ndarray:
        """
        Predict probability of Series A funding within specified months.
        
        Args:
            X: Feature matrix for prediction
            months_ahead: Months ahead to predict (default 18)
        
        Returns:
            Array of probabilities (0-1)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Get survival function predictions
        survival_funcs = self.model.predict_survival_function(X[self.feature_names])
        
        # Interpolate at time point (use nearest if exact time not in index)
        if months_ahead in survival_funcs.index:
            survival_probs = survival_funcs.loc[months_ahead].values
        else:
            # Use interpolation
            idx = survival_funcs.index.get_indexer([months_ahead], method='nearest')[0]
            survival_probs = survival_funcs.iloc[:, idx].values
        
        # Probability of Series A = 1 - survival probability
        prob_series_a = 1 - np.maximum(np.minimum(survival_probs, 1.0), 0.0)
        
        return prob_series_a
    
    def get_hazard_ratios(self) -> pd.DataFrame:
        """Get hazard ratios for each feature."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        hazard_ratios = self.model.hazard_ratios_
        return hazard_ratios.sort_values(ascending=False)
    
    def save(self, path: str):
        """Save fitted model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load fitted model from disk."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.is_fitted = True
        
        logger.info(f"Model loaded from {path}")
