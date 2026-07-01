#!/usr/bin/env python3
"""
FundingSignal: Main entry point for quick start.

This script demonstrates the complete workflow:
1. Load sample data
2. Engineer features
3. Train Cox PH model
4. Make predictions
"""

import logging
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from src.models.predictor import FundingPredictor
from src.data.loader import DataLoader


def main():
    """Run complete FundingSignal workflow."""
    
    logger.info("=" * 70)
    logger.info("FundingSignal: Startup Funding Prediction Model")
    logger.info("=" * 70)
    
    try:
        # Step 1: Initialize predictor
        logger.info("\n[1/4] Initializing predictor...")
        predictor = FundingPredictor()
        
        # Step 2: Train model
        logger.info("\n[2/4] Training model on sample data...")
        stats = predictor.train_on_sample_data()
        
        logger.info(f"\n✓ Model trained successfully!")
        logger.info(f"  Concordance Index: {stats['model_stats']['concordance_index']:.3f}")
        logger.info(f"  Companies: {stats['companies_count']}")
        logger.info(f"  Investors: {stats['investors_count']}")
        
        # Step 3: Get model summary
        logger.info("\n[3/4] Model Summary:")
        logger.info(predictor.get_model_summary())
        
        # Step 4: Make sample prediction
        logger.info("\n[4/4] Making sample predictions...")
        
        import pandas as pd
        from src.api.routes import _create_dummy_features
        
        # Create sample companies
        sample_companies = pd.DataFrame({
            'company_id': ['SAMPLE_001', 'SAMPLE_002'],
            'company_name': ['TechStartup Inc', 'FinTech Solutions'],
            'founded_year': [2020, 2019],
            'sector': ['DeepTech', 'FinTech'],
            'raised_amount': [5_000_000, 10_000_000],
            'num_employees': [50, 100],
            'burn_rate_monthly': [50_000, 100_000],
            'revenue_annual': [1_000_000, 5_000_000],
            'months_since_last_funding': [12, 6],
        })
        
        # Create features
        feature_matrix = _create_dummy_features(sample_companies)
        
        # Predict
        predictions = predictor.predict(feature_matrix)
        
        # Display results
        logger.info("\nPredictions:")
        for i, company in enumerate(sample_companies.itertuples()):
            prob = predictions['probabilities'][i]
            risk = "Very High" if prob < 0.2 else ("High" if prob < 0.4 else ("Medium" if prob < 0.6 else ("Low" if prob < 0.8 else "Very Low")))
            logger.info(f"  {company.company_name}: {prob:.1%} (Risk: {risk})")
        
        logger.info("\n" + "=" * 70)
        logger.info("✓ Complete! FundingSignal is ready to use.")
        logger.info("=" * 70)
        
        logger.info("\nNext steps:")
        logger.info("  • Run Streamlit dashboard: streamlit run src/dashboard/app.py")
        logger.info("  • Start FastAPI server: uvicorn src.api.app:app --reload")
        logger.info("  • Train model (CLI): python scripts/train_model.py")
        logger.info("  • Make predictions (CLI): python scripts/predict.py <input.csv>")
        logger.info("  • Explore notebooks: jupyter notebook notebooks/")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
