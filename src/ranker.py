import pandas as pd
import numpy as np
import lightgbm as lgb

def prepare_ranking_dataset(candidate_generator):
    val_df = pd.read_parquet("outputs/val.parquet")
    items_catalog = pd.read_csv("data/items.csv")
    all_item_ids = items_catalog["item_id"].values
    
    positives = val_df[val_df["event"].isin(["cart", "purchase"])][["user_id", "item_id"]].drop_duplicates()
    
    dataset_records = []
    for row in positives.itertuples(index=False):
        user_id, item_id = row.user_id, row.item_id
        dataset_records.append((user_id, item_id, 1))
        
        negative_pool = np.random.choice(all_item_ids, size=5, replace=False)
        sampled_count = 0
        for neg_id in negative_pool:
            if neg_id != item_id:
                dataset_records.append((user_id, neg_id, 0))
                sampled_count += 1
                if sampled_count >= 3:
                    break
                    
    training_base = pd.DataFrame(dataset_records, columns=["user_id", "item_id", "label"])
    
    u_store = pd.read_parquet("outputs/fs_users.parquet")
    i_store = pd.read_parquet("outputs/fs_items.parquet")
    
    merged_data = training_base.merge(u_store, on="user_id", how="left")
    merged_data = merged_data.merge(i_store, on="item_id", how="left")
    merged_data = merged_data.fillna(0)
    
    merged_data.to_parquet("outputs/rank_train.parquet")

def train_lambdamart_ranker():
    train_data = pd.read_parquet("outputs/rank_train.parquet")
    train_data = train_data.sort_values("user_id").reset_index(drop=True)
    
    feature_columns = [col for col in train_data.columns if col not in {"user_id", "item_id", "label"}]
    query_groups = train_data["user_id"].value_counts().sort_index().values
    
    lgb_train_set = lgb.Dataset(
        data=train_data[feature_columns], 
        label=train_data["label"], 
        group=query_groups
    )
    
    hyperparameters = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "verbose": -1
    }
    
    booster = lgb.train(hyperparameters, lgb_train_set, num_boost_round=100)
    booster.save_model("outputs/lgb_ranker.txt")