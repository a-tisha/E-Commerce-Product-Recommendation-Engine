import pandas as pd

def build_feature_store():
    train = pd.read_parquet("outputs/train.parquet")
    implicit_weights = {"view": 1, "cart": 3, "purchase": 5}
    train["interaction_weight"] = train["event"].map(implicit_weights)
    
    user_features = train.groupby("user_id").agg(
        u_total_events=("event", "count"),
        u_total_weight=("interaction_weight", "sum"),
        u_unique_items=("item_id", "nunique")
    ).reset_index()
    
    item_features = train.groupby("item_id").agg(
        i_total_events=("event", "count"),
        i_total_weight=("interaction_weight", "sum"),
        i_purchase_count=("event", lambda x: sum(x == "purchase"))
    ).reset_index()
    
    user_features.to_parquet("outputs/fs_users.parquet")
    item_features.to_parquet("outputs/fs_items.parquet")