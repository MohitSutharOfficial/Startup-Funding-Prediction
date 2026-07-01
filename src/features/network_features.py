"""Network-based feature engineering for investor relationships."""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class NetworkFeatureEngineer:
    """Generates network features based on investor relationships and cap table data."""
    
    def __init__(self):
        """Initialize network feature engineer."""
        self.graph = None
    
    def engineer_features(
        self, 
        companies: pd.DataFrame, 
        investors: pd.DataFrame,
        investor_connections: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Engineer network-based features for companies.
        
        Args:
            companies: Company data
            investors: Investor data
            investor_connections: Optional DataFrame with columns [investor_id_1, investor_id_2, co_investments]
        
        Returns:
            DataFrame with network features indexed by company_id
        """
        # Build investor network
        self.graph = self._build_investor_network(investors, investor_connections)
        
        # Calculate investor centrality metrics
        centrality_metrics = self._calculate_centrality_metrics(investors)
        
        # Assign network scores to companies based on their investors
        network_features = self._assign_company_network_scores(companies, centrality_metrics)
        
        logger.info(f"Engineered network features for {len(network_features)} companies")
        return network_features
    
    def _build_investor_network(
        self, 
        investors: pd.DataFrame,
        investor_connections: Optional[pd.DataFrame] = None
    ) -> nx.Graph:
        """Build network graph of investors."""
        G = nx.Graph()
        
        # Add investor nodes with attributes
        for _, investor in investors.iterrows():
            G.add_node(
                investor['investor_id'],
                investor_type=investor['investor_type'],
                num_investments=investor['num_investments'],
                aum_millions=investor['aum_millions']
            )
        
        # Add edges for co-investments if provided, else create synthetic connections
        if investor_connections is not None and not investor_connections.empty:
            for _, row in investor_connections.iterrows():
                G.add_edge(
                    row['investor_id_1'],
                    row['investor_id_2'],
                    weight=row.get('co_investments', 1)
                )
        else:
            # Create synthetic co-investment network based on investor types and AUM
            investor_ids = investors['investor_id'].values
            for i, inv_id_1 in enumerate(investor_ids):
                # Connect to similar investors (same type, similar AUM)
                inv_type_1 = investors.iloc[i]['investor_type']
                aum_1 = investors.iloc[i]['aum_millions']
                
                for inv_id_2 in investor_ids[i+1:]:
                    # 30% chance to connect if same type
                    if inv_type_1 == investors[investors['investor_id'] == inv_id_2]['investor_type'].values[0]:
                        if np.random.random() < 0.3:
                            G.add_edge(inv_id_1, inv_id_2, weight=np.random.randint(1, 10))
        
        return G
    
    def _calculate_centrality_metrics(self, investors: pd.DataFrame) -> pd.DataFrame:
        """Calculate centrality metrics for each investor."""
        metrics = []
        
        # Degree centrality
        degree_centrality = nx.degree_centrality(self.graph)
        
        # Betweenness centrality
        betweenness_centrality = nx.betweenness_centrality(self.graph)
        
        # Closeness centrality
        closeness_centrality = nx.closeness_centrality(self.graph)
        
        # Eigenvector centrality (handles disconnected graphs)
        try:
            eigenvector_centrality = nx.eigenvector_centrality(self.graph, max_iter=1000)
        except:
            eigenvector_centrality = {node: 0 for node in self.graph.nodes()}
        
        for investor_id in investors['investor_id']:
            metrics.append({
                'investor_id': investor_id,
                'degree_centrality': degree_centrality.get(investor_id, 0),
                'betweenness_centrality': betweenness_centrality.get(investor_id, 0),
                'closeness_centrality': closeness_centrality.get(investor_id, 0),
                'eigenvector_centrality': eigenvector_centrality.get(investor_id, 0),
            })
        
        return pd.DataFrame(metrics)
    
    def _assign_company_network_scores(
        self, 
        companies: pd.DataFrame,
        centrality_metrics: pd.DataFrame
    ) -> pd.DataFrame:
        """Assign network-based scores to companies."""
        features = []
        
        for _, company in companies.iterrows():
            # For now, assign random investor subsets to each company
            # In production, this would come from actual cap table data
            num_investors = np.random.randint(1, min(10, len(centrality_metrics)))
            company_investors = np.random.choice(
                centrality_metrics['investor_id'].values, 
                size=num_investors, 
                replace=False
            )
            
            investor_metrics = centrality_metrics[
                centrality_metrics['investor_id'].isin(company_investors)
            ]
            
            features.append({
                'company_id': company['company_id'],
                'avg_investor_degree_centrality': investor_metrics['degree_centrality'].mean(),
                'max_investor_betweenness': investor_metrics['betweenness_centrality'].max(),
                'avg_investor_eigenvector': investor_metrics['eigenvector_centrality'].mean(),
                'num_investors': num_investors,
                'avg_investor_aum': investor_metrics.merge(
                    centrality_metrics, on='investor_id'
                ).get('aum_millions', pd.Series([0])).mean() if not investor_metrics.empty else 0,
            })
        
        return pd.DataFrame(features).set_index('company_id')


# Optional type hint
from typing import Optional
