"""Data loading utilities for company and investor data."""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional
from pathlib import Path


class DataLoader:
    """Loads and preprocesses company and investor data."""
    
    def __init__(self, data_dir: str = "data"):
        """Initialize data loader with data directory path."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_or_create_sample_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load or create sample company and investor data."""
        companies_path = self.data_dir / "raw" / "companies.csv"
        investors_path = self.data_dir / "raw" / "investors.csv"
        
        # Try to load existing data
        if companies_path.exists() and investors_path.exists():
            companies = pd.read_csv(companies_path)
            investors = pd.read_csv(investors_path)
            return companies, investors
        
        # Create sample data if not exists
        companies = self._create_sample_companies(n=500)
        investors = self._create_sample_investors(n=200)
        
        # Save sample data
        self.data_dir.joinpath("raw").mkdir(parents=True, exist_ok=True)
        companies.to_csv(companies_path, index=False)
        investors.to_csv(investors_path, index=False)
        
        return companies, investors
    
    @staticmethod
    def _create_sample_companies(n: int = 500) -> pd.DataFrame:
        """Create sample company data for development."""
        np.random.seed(42)
        
        data = {
            "company_id": [f"COMP_{i:05d}" for i in range(n)],
            "company_name": [f"Company {i}" for i in range(n)],
            "founded_year": np.random.randint(2010, 2023, n),
            "funding_stage": np.random.choice(["Pre-seed", "Seed", "Series A", "Series B"], n),
            "sector": np.random.choice(["FinTech", "HealthTech", "CleanTech", "DeepTech", "B2B SaaS"], n),
            "raised_amount": np.random.exponential(5, n) * 1_000_000,  # in dollars
            "num_employees": np.random.randint(5, 500, n),
            "burn_rate_monthly": np.random.exponential(50, n) * 1_000,  # in dollars
            "revenue_annual": np.random.exponential(2, n) * 1_000_000,
            "series_a_achieved": np.random.choice([0, 1], n, p=[0.7, 0.3]),
            "months_since_last_funding": np.random.randint(0, 36, n),
        }
        
        return pd.DataFrame(data)
    
    @staticmethod
    def _create_sample_investors(n: int = 200) -> pd.DataFrame:
        """Create sample investor data for network analysis."""
        np.random.seed(42)
        
        data = {
            "investor_id": [f"INV_{i:04d}" for i in range(n)],
            "investor_name": [f"Investor {i}" for i in range(n)],
            "investor_type": np.random.choice(["VC", "Angel", "Corporate"], n, p=[0.5, 0.3, 0.2]),
            "num_investments": np.random.randint(5, 200, n),
            "aum_millions": np.random.exponential(100, n),  # Assets Under Management
            "avg_deal_size": np.random.exponential(3, n) * 1_000_000,
        }
        
        return pd.DataFrame(data)


def load_company_data(data_dir: str = "data") -> pd.DataFrame:
    """Convenience function to load company data."""
    loader = DataLoader(data_dir)
    companies, _ = loader.load_or_create_sample_data()
    return companies


def load_investor_data(data_dir: str = "data") -> pd.DataFrame:
    """Convenience function to load investor data."""
    loader = DataLoader(data_dir)
    _, investors = loader.load_or_create_sample_data()
    return investors
