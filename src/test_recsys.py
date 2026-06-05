import os
import pytest
import pandas as pd
from src.dataset import generate_mock_ecommerce_data, split_data_by_time
from src.features import build_feature_store
from src.candidate_gen import CandidateGenerator

def test_complete_recsys_pipeline_execution():
    generate_mock_ecommerce_data()
    split_data_by_time()
    build_feature_store()
    
    assert os.path.exists("data/items.csv")
    assert os.path.exists("outputs/train.parquet")
    
    generator = CandidateGenerator()
    generator.train_co_occurrence()
    generator.train_content_similarity()
    
    sample_candidates = generator.retrieve_candidates(user_id="U1001", recent_item_id="I100", top_k=10)
    assert isinstance(sample_candidates, list)
    assert len(sample_candidates) <= 10