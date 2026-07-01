"""Data loading and preprocessing module for FundingSignal."""

from .loader import DataLoader, load_company_data, load_investor_data

__all__ = ["DataLoader", "load_company_data", "load_investor_data"]
