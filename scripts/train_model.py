#!/usr/bin/env python3
"""CLI script to train the FundingSignal model."""

import argparse
import logging
import sys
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
        description="Train the FundingSignal Cox PH model"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing training data"
    )
    parser.add_argument(
        "--model-path",
        default="models/cox_model.pkl",
        help="Path to save trained model"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("FundingSignal Model Training")
    logger.info("=" * 60)
    
    try:
        # Initialize predictor
        logger.info("Initializing predictor...")
        predictor = FundingPredictor()
        
        # Train on sample data
        logger.info("Training model on sample data...")
        stats = predictor.train_on_sample_data()
        
        # Save model
        model_path = Path(args.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        predictor.model.save(str(model_path))
        
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("Training Complete!")
        logger.info("=" * 60)
        
        logger.info(f"\nModel Statistics:")
        logger.info(f"  Concordance Index: {stats['model_stats']['concordance_index']:.3f}")
        logger.info(f"  Companies: {stats['companies_count']}")
        logger.info(f"  Investors: {stats['investors_count']}")
        logger.info(f"  Features: {stats['model_stats']['num_features']}")
        
        logger.info(f"\nModel saved to: {model_path}")
        
        # Print model summary
        logger.info("\n" + predictor.get_model_summary())
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
