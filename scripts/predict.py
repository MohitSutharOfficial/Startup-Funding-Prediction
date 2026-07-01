#!/usr/bin/env python3
"""CLI script for making predictions with FundingSignal model."""

import argparse
import logging
import sys
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.predictor import FundingPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Make Series A funding predictions"
    )
    parser.add_argument(
        "input",
        help="Input CSV file with company data"
    )
    parser.add_argument(
        "--model-path",
        default="models/cox_model.pkl",
        help="Path to trained model"
    )
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Output CSV file for predictions"
    )
    parser.add_argument(
        "--months",
        type=int,
        default=18,
        help="Prediction horizon in months"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("FundingSignal Prediction")
    logger.info("=" * 60)
    
    try:
        # Load input data
        logger.info(f"Loading companies from: {args.input}")
        companies_df = pd.read_csv(args.input)
        logger.info(f"Loaded {len(companies_df)} companies")
        
        # Initialize predictor
        logger.info("Initializing predictor...")
        predictor = FundingPredictor()
        
        # Train model (in production, would load pre-trained)
        logger.info("Training model on sample data...")
        predictor.train_on_sample_data()
        
        # Create features for input companies
        logger.info("Creating features...")
        from src.api.routes import _create_dummy_features
        feature_matrix = _create_dummy_features(companies_df)
        
        # Make predictions
        logger.info(f"Making predictions for {len(companies_df)} companies...")
        predictions = predictor.predict(feature_matrix, months_ahead=args.months)
        
        # Prepare results
        results = pd.DataFrame({
            'company_id': companies_df.index,
            'company_name': companies_df['company_name'].values,
            'series_a_probability': predictions['probabilities'],
            'prediction_horizon_months': args.months,
        })
        
        # Add risk classification
        results['risk_level'] = results['series_a_probability'].apply(_get_risk_level)
        
        # Save results
        results.to_csv(args.output, index=False)
        logger.info(f"Predictions saved to: {args.output}")
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("Prediction Summary")
        logger.info("=" * 60)
        logger.info(f"\nRisk Distribution:")
        logger.info(results['risk_level'].value_counts())
        
        logger.info(f"\nProbability Statistics:")
        logger.info(f"  Mean: {results['series_a_probability'].mean():.3f}")
        logger.info(f"  Median: {results['series_a_probability'].median():.3f}")
        logger.info(f"  Std Dev: {results['series_a_probability'].std():.3f}")
        
        logger.info(f"\nFirst 10 predictions:")
        logger.info(results.head(10).to_string())
        
        return 0
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        return 1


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


if __name__ == "__main__":
    sys.exit(main())
