from typing import Dict, Tuple

import networkx as nx
import pandas as pd


def build_entity_graph(df: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()

    for _, row in df.iterrows():
        user_node = f"user::{row['user_id']}"
        account_node = f"account::{row['account_id']}"
        ip_node = f"ip::{row['ip_address']}"
        device_node = f"device::{row['device_type']}"
        merchant_node = f"merchant::{row['merchant_id']}"

        graph.add_edge(user_node, account_node, relation="owns")
        graph.add_edge(user_node, ip_node, relation="uses_ip")
        graph.add_edge(user_node, device_node, relation="uses_device")
        graph.add_edge(account_node, merchant_node, relation="transacts_with")

    return graph


def compute_network_risk(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    graph = build_entity_graph(df)
    centrality = nx.degree_centrality(graph)

    user_risk = {}
    for node, score in centrality.items():
        if node.startswith("user::"):
            user_risk[node.replace("user::", "")] = min(1.0, score * 8)

    work = df.copy()
    work["network_risk"] = work["user_id"].map(user_risk).fillna(0.0)

    return work, user_risk
