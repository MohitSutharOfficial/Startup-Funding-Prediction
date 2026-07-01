"""Macro-economic feature engineering for interest rates and VC market signals."""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class MacroFeatureEngineer:
    """Generates macro-economic features including interest rates and VC market activity."""
    
    def __init__(self):
        """Initialize macro feature engineer."""
        pass
    
    def engineer_features(self, companies: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer macro-economic features for companies.
        
        Args:
            companies: Company data (should have 'founded_year' or timestamp columns)
        
        Returns:
            DataFrame with macro features indexed by company_id
        """
        features = []
        
        for _, company in companies.iterrows():
            founded_year = company.get('founded_year', 2020)
            funding_stage = company.get('funding_stage', 'Seed')
            
            # Get macro conditions at time of founding/last funding
            macro_features = self._get_macro_conditions(founded_year)
            
            features.append({
                'company_id': company['company_id'],
                **macro_features
            })
        
        logger.info(f"Engineered macro features for {len(features)} companies")
        return pd.DataFrame(features).set_index('company_id')
    
    def _get_macro_conditions(self, year: int) -> dict:
        """
        Get synthetic macro-economic conditions for a given year.
        
        In production, this would fetch real data from APIs:
        - Federal Reserve data for interest rates
        - PitchBook/Crunchbase for VC activity
        - Economic indicators (GDP growth, inflation)
        """
        # Synthetic interest rate data (2020-2023 historical pattern)
        interest_rate_map = {
            2020: 0.16,  # COVID pandemic lows
            2021: 0.08,  # Post-COVID recovery
            2022: 3.16,  # Fed rate hikes
            2023: 5.00,  # Continued hikes
        }
        
        # Synthetic VC funding environment
        vc_environment_map = {
            2020: 3.2,   # Funding boom
            2021: 3.8,   # Peak VC activity
            2022: 2.1,   # Funding winter begins
            2023: 1.5,   # Continued downturn
        }
        
        # Synthetic market sentiment (0-1 scale)
        sentiment_map = {
            2020: 0.6,
            2021: 0.85,
            2022: 0.4,
            2023: 0.45,
        }
        
        year = min(year, 2023)
        year = max(year, 2020)
        
        return {
            'federal_funds_rate': interest_rate_map.get(year, 2.5),
            'vc_funding_volume_billions': vc_environment_map.get(year, 2.0),
            'market_sentiment_score': sentiment_map.get(year, 0.5),
            'inflation_rate': 0.02 if year == 2020 else (0.04 if year == 2021 else 0.08),
            'tech_stock_performance': 0.3 * (year - 2019),  # Synthetic growth
        }
