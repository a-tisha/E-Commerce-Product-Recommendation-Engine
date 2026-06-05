import os
import time
import random
import pandas as pd
import numpy as np
import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.dataset import generate_mock_ecommerce_data, split_data_by_time
from src.features import build_feature_store
from src.candidate_gen import CandidateGenerator
from src.ranker import prepare_ranking_dataset, train_lambdamart_ranker

app = FastAPI(title="Real-Time E-Commerce Recommendation Engine Serving Node")

# Global Cache Core References
CANDIDATE_ENGINE = None
RANKER_BOOSTER = None
ITEMS_CATALOG = None
USER_FEATURES = None
ITEM_FEATURES = None

@app.on_event("startup")
def initialize_and_warmup_subsystems():
    """Warms up core recommendation systems, training models if data lakes are missing."""
    global CANDIDATE_ENGINE, RANKER_BOOSTER, ITEMS_CATALOG, USER_FEATURES, ITEM_FEATURES
    
    if not os.path.exists("outputs/lgb_ranker.txt"):
        print("🚀 INITIAL WORKSPACE PREPARATION IN PROGRESS... GENERATING CORES.")
        generate_mock_ecommerce_data()
        split_data_by_time()
        build_feature_store()
        
        cg = CandidateGenerator()
        cg.train_co_occurrence()
        cg.train_content_similarity()
        
        prepare_ranking_dataset(cg)
        train_lambdamart_ranker()
        
    # Read persistent assets to memory caches
    ITEMS_CATALOG = pd.read_csv("data/items.csv")
    USER_FEATURES = pd.read_parquet("outputs/fs_users.parquet")
    ITEM_FEATURES = pd.read_parquet("outputs/fs_items.parquet")
    
    RANKER_BOOSTER = lgb.Booster(model_file="outputs/lgb_ranker.txt")
    
    CANDIDATE_ENGINE = CandidateGenerator()
    CANDIDATE_ENGINE.train_co_occurrence()
    CANDIDATE_ENGINE.train_content_similarity()
    print("✅ RECSYS SERVING PIPELINE ONLINE AND CORES CACHED.")

class RecommendationResponse(BaseModel):
    user_id: str
    latency_ms: float
    recommendations: list

@app.get("/recommend", response_model=RecommendationResponse)
def get_realtime_recommendations(user_id: str, recent_item_id: str = None, k: int = 10, explore_rate: float = 0.1):
    """Processes online multi-source candidate generation, model ranking, and exploration injection."""
    start_time = time.time()
    
    if CANDIDATE_ENGINE is None or RANKER_BOOSTER is None:
        raise HTTPException(status_code=503, detail="Pipeline engines initializing. Repeat attempt shortly.")
        
    # Stage 1: Candidate Generation (Retrieval Stage)
    candidates = CANDIDATE_ENGINE.retrieve_candidates(user_id, recent_item_id, top_k=50)
    if not candidates:
        return RecommendationResponse(user_id=user_id, latency_ms=0.0, recommendations=[])
        
    # Stage 2: Feature Store Matrix Joining & Inference Mapping
    scoring_records = pd.DataFrame({"user_id": [user_id] * len(candidates), "item_id": candidates})
    scoring_records = scoring_records.merge(USER_FEATURES, on="user_id", how="left")
    scoring_records = scoring_records.merge(ITEM_FEATURES, on="item_id", how="left")
    scoring_records = scoring_records.fillna(0)
    
    feature_cols = [col for col in scoring_records.columns if col not in {"user_id", "item_id"}]
    
    # Run Pointwise/Pairwise Inference Models
    predictions = RANKER_BOOSTER.predict(scoring_records[feature_cols])
    ranked_tuples = sorted(zip(candidates, predictions), key=lambda x: -x[1])
    
    # Stage 3: Post-Processing Business Constraints (Epsilon-Greedy Exploration)
    final_rankings = [item_id for item_id, _ in ranked_tuples]
    
    if random.random() < explore_rate:
        # Inject an exploration item into the top recommendations block to prevent feedback loops
        all_catalog_ids = ITEMS_CATALOG["item_id"].values
        random_exploration_item = random.choice(all_catalog_ids)
        if random_exploration_item not in final_rankings[:k]:
            final_rankings.insert(random.randint(0, min(k, 3)), random_exploration_item)
            
    # Map out metadata details for response objects
    top_items_metadata = []
    for item_id in final_rankings[:k]:
        metadata_match = ITEMS_CATALOG[ITEMS_CATALOG["item_id"] == item_id]
        if not metadata_match.empty:
            title = metadata_match["title"].values[0]
            category = metadata_match["category"].values[0]
            price = metadata_match["price"].values[0]
            top_items_metadata.append({"item_id": item_id, "title": title, "category": category, "price": price})

    latency = (time.time() - start_time) * 1000
    return RecommendationResponse(user_id=user_id, latency_ms=round(latency, 2), recommendations=top_items_metadata)