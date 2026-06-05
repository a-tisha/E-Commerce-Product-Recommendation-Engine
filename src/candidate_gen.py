from collections import defaultdict
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class CandidateGenerator:
    """Multi-source candidate retrieval framework balancing collaborative and content patterns."""
    def __init__(self):
        self.co_occurrence_matrix = defaultdict(lambda: defaultdict(int))
        self.items_catalog = pd.read_csv("data/items.csv")
        self.tfidf_matrix = None
        self.content_sim_df = None
        
    def train_co_occurrence(self):
        """Builds an Item-Item collaborative filtering matrix from basket session data."""
        train = pd.read_parquet("outputs/train.parquet")
        user_sessions = train.groupby("user_id")["item_id"].apply(list)
        
        for sequence in user_sessions:
            unique_items = list(dict.fromkeys(sequence))
            for i in range(len(unique_items)):
                for j in range(i + 1, len(unique_items)):
                    item_a, item_b = unique_items[i], unique_items[j]
                    self.co_occurrence_matrix[item_a][item_b] += 1
                    self.co_occurrence_matrix[item_b][item_a] += 1

    def train_content_similarity(self):
        """Constructs a textual item similarity vector space modeling product tags."""
        vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
        corpus = self.items_catalog["tags"].fillna("")
        self.tfidf_matrix = vectorizer.fit_transform(corpus)
        
        sim = cosine_similarity(self.tfidf_matrix)
        self.content_sim_df = pd.DataFrame(
            sim, 
            index=self.items_catalog["item_id"], 
            columns=self.items_catalog["item_id"]
        )

    def retrieve_candidates(self, user_id: str, recent_item_id: str = None, top_k: int = 50) -> list:
        """Fuses collaborative, content, and popularity fallbacks to generate candidate subsets."""
        candidates = set()
        
        if recent_item_id and recent_item_id in self.co_occurrence_matrix:
            sorted_co = sorted(
                self.co_occurrence_matrix[recent_item_id].items(), 
                key=lambda x: -x[1]
            )
            candidates.update([item for item, _ in sorted_co[:20]])
            
        if recent_item_id and recent_item_id in self.content_sim_df.index:
            sorted_content = self.content_sim_df[recent_item_id].sort_values(ascending=False)
            candidates.update(sorted_content.index[1:21].tolist())
            
        if len(candidates) < top_k:
            fs_items = pd.read_parquet("outputs/fs_items.parquet")
            popular_items = fs_items.sort_values(by="i_total_weight", ascending=False).head(30)["item_id"].tolist()
            candidates.update(popular_items)
            
        return list(candidates)[:top_k]