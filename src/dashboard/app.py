"""Streamlit dashboard for FundingSignal predictions."""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.predictor import FundingPredictor
from src.features.orchestrator import FeatureOrchestrator
from src.data.loader import DataLoader

# Page config
st.set_page_config(
    page_title="FundingSignal Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
    st.session_state.is_trained = False


def main():
    """Main dashboard application."""
    
    st.title("📊 FundingSignal Dashboard")
    st.markdown("Predict Series A funding probability for startups using survival analysis")
    
    # Sidebar navigation
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select page:",
            ["Dashboard", "Model Training", "Predictions", "Analysis"]
        )
    
    # Route to appropriate page
    if page == "Dashboard":
        show_dashboard()
    elif page == "Model Training":
        show_training()
    elif page == "Predictions":
        show_predictions()
    elif page == "Analysis":
        show_analysis()


def show_dashboard():
    """Show main dashboard."""
    st.header("Dashboard Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Model Status",
            "✓ Trained" if st.session_state.is_trained else "✗ Not Trained"
        )
    
    with col2:
        st.metric("Version", "0.1.0")
    
    with col3:
        st.metric("Framework", "Cox PH")
    
    st.markdown("---")
    
    if st.session_state.is_trained and st.session_state.predictor:
        predictor = st.session_state.predictor
        
        st.subheader("Model Performance")
        
        stats = {
            "Concordance Index": f"{predictor.model.model.concordance_index_:.3f}",
            "Log-Likelihood": f"{predictor.model.model.log_likelihood_:.2f}",
            "AIC": f"{predictor.model.model.AIC_:.2f}",
        }
        
        for key, value in stats.items():
            st.write(f"**{key}:** {value}")
        
        st.subheader("Top Features (Hazard Ratios)")
        
        hazard_ratios = predictor.model.get_hazard_ratios()
        
        # Protective factors
        st.write("**Protective Factors (HR < 1):**")
        protective = hazard_ratios[hazard_ratios < 1].head(5)
        if len(protective) > 0:
            st.write(protective)
        
        # Risk factors
        st.write("**Risk Factors (HR > 1):**")
        risk = hazard_ratios[hazard_ratios > 1].tail(5)
        if len(risk) > 0:
            st.write(risk)
    else:
        st.info("👈 Train the model first using the 'Model Training' tab")


def show_training():
    """Show model training interface."""
    st.header("Model Training")
    
    st.markdown("""
    Train the Cox Proportional Hazards model using sample startup data.
    
    This process will:
    1. Load sample company and investor data
    2. Engineer features (network, NLP, macro signals)
    3. Prepare survival analysis dataset
    4. Fit the Cox PH model
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🚀 Train Model", key="train_btn", use_container_width=True):
            with st.spinner("Training model... This may take a minute."):
                try:
                    predictor = FundingPredictor()
                    stats = predictor.train_on_sample_data()
                    
                    st.session_state.predictor = predictor
                    st.session_state.is_trained = True
                    
                    st.success("✓ Model training completed!")
                    
                    # Show statistics
                    st.subheader("Training Statistics")
                    stats_df = pd.DataFrame({
                        "Metric": ["Companies", "Investors", "Concordance Index", "Events"],
                        "Value": [
                            stats['companies_count'],
                            stats['investors_count'],
                            f"{predictor.model.model.concordance_index_:.3f}",
                            int(predictor.survival_data['E'].sum())
                        ]
                    })
                    st.dataframe(stats_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Training failed: {str(e)}")
    
    with col2:
        if st.button("📊 View Model Summary", key="summary_btn", use_container_width=True):
            if st.session_state.is_trained:
                st.subheader("Model Summary")
                st.text(st.session_state.predictor.get_model_summary())
            else:
                st.warning("Train the model first")


def show_predictions():
    """Show prediction interface."""
    st.header("Series A Funding Predictions")
    
    if not st.session_state.is_trained:
        st.warning("⚠️ Train the model first in the 'Model Training' tab")
        return
    
    st.markdown("""
    Enter company details to predict Series A funding probability within 18 months.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        company_name = st.text_input("Company Name", "TechStartup Inc")
        sector = st.selectbox("Sector", ["FinTech", "HealthTech", "CleanTech", "DeepTech", "B2B SaaS"])
        founded_year = st.number_input("Founded Year", 2010, 2024, 2020)
        raised_amount = st.number_input("Total Raised ($M)", 0.1, 100.0, 5.0)
    
    with col2:
        num_employees = st.number_input("Number of Employees", 1, 1000, 50)
        burn_rate = st.number_input("Monthly Burn Rate ($K)", 1.0, 500.0, 50.0)
        revenue = st.number_input("Annual Revenue ($M)", 0.0, 50.0, 0.5)
        months_since_funding = st.number_input("Months Since Last Funding", 0, 48, 12)
    
    if st.button("🔮 Predict Funding Probability", use_container_width=True):
        with st.spinner("Making prediction..."):
            try:
                import pandas as pd
                
                # Create company input
                company_data = pd.DataFrame({
                    'company_id': ['PRED_001'],
                    'company_name': [company_name],
                    'founded_year': [founded_year],
                    'sector': [sector],
                    'raised_amount': [raised_amount * 1_000_000],
                    'num_employees': [num_employees],
                    'burn_rate_monthly': [burn_rate * 1_000],
                    'revenue_annual': [revenue * 1_000_000],
                    'months_since_last_funding': [months_since_funding],
                })
                
                # Create dummy feature matrix
                predictor = st.session_state.predictor
                feature_matrix = _create_prediction_features(company_data)
                
                # Get prediction
                predictions = predictor.predict(feature_matrix)
                prob = predictions['probabilities'][0]
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Series A Probability", f"{prob:.1%}")
                
                with col2:
                    confidence = "High" if 0.3 < prob < 0.7 else "Low"
                    st.metric("Confidence", confidence)
                
                with col3:
                    if prob < 0.2:
                        risk = "Very High"
                    elif prob < 0.4:
                        risk = "High"
                    elif prob < 0.6:
                        risk = "Medium"
                    elif prob < 0.8:
                        risk = "Low"
                    else:
                        risk = "Very Low"
                    st.metric("Risk Level", risk)
                
                st.markdown("---")
                
                st.subheader("Top Influential Features")
                top_features = predictions['top_features'].head(10)
                st.dataframe(top_features, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")


def show_analysis():
    """Show analysis and insights."""
    st.header("Model Analysis")
    
    if not st.session_state.is_trained:
        st.warning("⚠️ Train the model first")
        return
    
    predictor = st.session_state.predictor
    
    st.subheader("Feature Importance")
    
    hazard_ratios = predictor.model.get_hazard_ratios()
    
    # Plot top features
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_features = pd.concat([
        hazard_ratios[hazard_ratios < 1].head(5),
        hazard_ratios[hazard_ratios > 1].tail(5)
    ]).sort_values()
    
    colors = ['green' if x < 1 else 'red' for x in top_features.values]
    top_features.plot(kind='barh', ax=ax, color=colors)
    
    ax.set_xlabel('Hazard Ratio')
    ax.set_ylabel('Feature')
    ax.axvline(x=1, color='black', linestyle='--', linewidth=1)
    ax.set_title('Top Protective and Risk Factors')
    
    st.pyplot(fig)
    
    st.subheader("Survival Data Summary")
    
    if predictor.survival_data is not None:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", len(predictor.survival_data))
        
        with col2:
            st.metric("Series A Events", int(predictor.survival_data['E'].sum()))
        
        with col3:
            st.metric("Event Rate", f"{predictor.survival_data['E'].mean():.1%}")


def _create_prediction_features(company_df: pd.DataFrame) -> pd.DataFrame:
    """Create features for prediction."""
    import pandas as pd
    import numpy as np
    
    n = len(company_df)
    
    features = pd.DataFrame({
        'avg_investor_degree_centrality': np.random.random(n),
        'max_investor_betweenness': np.random.random(n),
        'avg_investor_eigenvector': np.random.random(n),
        'num_investors': [5],
        'avg_investor_aum': [150.0],
        'name_length': [len(company_df['company_name'].values[0])],
        'name_has_tech_keywords': [1],
        'sector_is_deeptech': [1 if company_df['sector'].values[0] in ['DeepTech', 'HealthTech'] else 0],
        'description_length': [500],
        'description_has_growth_signals': [1],
        'text_embedding_dim_0': [0.5],
        'text_embedding_dim_1': [0.5],
        'text_embedding_dim_2': [0.5],
        'federal_funds_rate': [5.0],
        'vc_funding_volume_billions': [2.0],
        'market_sentiment_score': [0.5],
        'inflation_rate': [0.08],
        'tech_stock_performance': [1.5],
        'founded_year': company_df['founded_year'].values,
        'raised_amount': company_df['raised_amount'].values,
        'num_employees': company_df['num_employees'].values,
        'burn_rate_monthly': company_df['burn_rate_monthly'].values,
        'revenue_annual': company_df['revenue_annual'].values,
        'months_since_last_funding': company_df['months_since_last_funding'].values,
    })
    
    return features.set_index(company_df['company_id'])


if __name__ == "__main__":
    main()
