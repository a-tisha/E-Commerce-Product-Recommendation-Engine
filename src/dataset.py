import os
import pandas as pd
import numpy as np

def generate_mock_ecommerce_data():
    os.makedirs("data", exist_ok=True)
    
    np.random.seed(42)
    categories = ["Electronics", "Apparel", "Home & Kitchen", "Books", "Beauty"]
    brands = ["Nike", "Apple", "Samsung", "Sony", "Logitech", "Adidas", "Levi", "Dell"]
    
    items = []
    for idx in range(100, 250):
        item_id = f"I{idx}"
        cat = np.random.choice(categories)
        brand = np.random.choice(brands)
        price = round(float(np.random.uniform(10.0, 1200.0)), 2)
        title = f"{brand} Premium {cat} Asset"
        tags = f"{cat.lower()} {brand.lower()} premium product discount"
        items.append([item_id, title, cat, brand, price, tags])
        
    items_df = pd.DataFrame(items, columns=["item_id", "title", "category", "brand", "price", "tags"])
    items_df.to_csv("data/items.csv", index=False)

    user_ids = [f"U{i}" for i in range(1000, 1050)]
    item_ids = items_df["item_id"].values
    events_pool = ["view", "cart", "purchase"]
    event_weights = [0.70, 0.20, 0.10]
    
    base_ts = pd.Timestamp("2026-06-01 00:00:00")
    logs = []
    
    for _ in range(3000):
        uid = np.random.choice(user_ids)
        iid = np.random.choice(item_ids)
        event = np.random.choice(events_pool, p=event_weights)
        delta_seconds = np.random.randint(0, 7 * 24 * 3600)
        ts = base_ts + pd.Timedelta(seconds=delta_seconds)
        logs.append([uid, iid, event, ts])
        
    events_df = pd.DataFrame(logs, columns=["user_id", "item_id", "event", "ts"])
    events_df = events_df.sort_values("ts").reset_index(drop=True)
    events_df.to_csv("data/events.csv", index=False)

def split_data_by_time():
    ev = pd.read_csv("data/events.csv", parse_dates=["ts"])
    split_point = ev["ts"].quantile(0.80)
    train_df = ev[ev["ts"] <= split_point]
    remaining_df = ev[ev["ts"] > split_point]
    
    val_midpoint = remaining_df["ts"].quantile(0.50)
    val_df = remaining_df[remaining_df["ts"] <= val_midpoint]
    test_df = remaining_df[remaining_df["ts"] > val_midpoint]
    
    os.makedirs("outputs", exist_ok=True)
    train_df.to_parquet("outputs/train.parquet")
    val_df.to_parquet("outputs/val.parquet")
    test_df.to_parquet("outputs/test.parquet")