"""Orchestrator for feature engineering pipeline."""

import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler

from .network_features import NetworkFeatureEngineer
from .nlp_features import NLPFeatureEngineer
from .macro_features import MacroFeatureEngineer

logger = logging.getLogger(__name__)


class FeatureOrchestrator:
    """Orchestrates the complete feature engineering pipeline."""
    
    def __init__(self):
        """Initialize feature engineers."""
        self.network_engineer = NetworkFeatureEngineer()
        self.nlp_engineer = NLPFeatureEngineer()
        self.macro_engineer = MacroFeatureEngineer()
        self.scaler = StandardScaler()
    
    def create_feature_matrix(
        self,
        companies: pd.DataFrame,
        investors: pd.DataFrame,
        investor_connections: pd.DataFrame = None,
        scale: bool = True
    ) -> pd.DataFrame:
        """
        Create complete feature matrix from all sources.
        
        Args:
            companies: Company data
            investors: Investor data
            investor_connections: Optional investor relationship data
            scale: Whether to standardize features
        
        Returns:
            Complete feature matrix indexed by company_id
        """
        logger.info("Starting feature engineering pipeline...")
        
        # Engineer features from each source
        network_features = self.network_engineer.engineer_features(
            companies, investors, investor_connections
        )
        logger.info("✓ Network features engineered")
        
        nlp_features = self.nlp_engineer.engineer_features(companies)
        logger.info("✓ NLP features engineered")
        
        macro_features = self.macro_engineer.engineer_features(companies)
        logger.info("✓ Macro features engineered")
        
        # Combine all features
        feature_matrix = pd.concat(
            [network_features, nlp_features, macro_features],
            axis=1
        )
        
        # Add company-level features
        company_features = companies.set_index('company_id')[[
            'founded_year', 'raised_amount', 'num_employees', 
            'burn_rate_monthly', 'revenue_annual', 'months_since_last_funding'
        ]]
        
        # Handle missing values
        company_features = company_features.fillna(0)
        
        # Combine all
        feature_matrix = pd.concat([feature_matrix, company_features], axis=1)
        
        # Scale features if requested
        if scale:
            feature_matrix_scaled = self.scaler.fit_transform(feature_matrix)
            feature_matrix = pd.DataFrame(
                feature_matrix_scaled,
                index=feature_matrix.index,
                columns=feature_matrix.columns
            )
        
        logger.info(f"✓ Feature engineering complete: {feature_matrix.shape[0]} samples, {feature_matrix.shape[1]} features")
        
        return feature_matrix
    
    def get_feature_importance_baseline(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        """Get baseline feature statistics for importance."""
        importance = pd.DataFrame({
            'feature': feature_matrix.columns,
            'mean': feature_matrix.mean().values,
            'std': feature_matrix.std().values,
            'variance': feature_matrix.var().values,
        })
        
        return importance.sort_values('variance', ascending=False)
