# 📊 E-Commerce Product Recommendation Engine

[cite_start]An industry-oriented, professional-grade machine learning system engineering implementation utilizing a two-stage architecture: **Multi-Source Candidate Generation (Retrieval)** and **LambdaMART Learning-to-Rank (Scoring)**[cite: 798, 913, 931]. [cite_start]This engine models implicit behavioral interactions, resolves systemic user cold-start hurdles, and surfaces highly targeted items with low network serving overhead[cite: 558, 825, 931].

---

## 🚀 Overview

[cite_start]The **E-Commerce Product Recommendation Engine** solves the fundamental discovery problem in digital commerce marketplaces[cite: 1067]. [cite_start]Traditional recommendation designs often struggle with high latency or irrelevant product matching, eroding user click-through rates (CTR) and conversion metrics[cite: 795, 1039]. 

This project addresses these scaling challenges by decoupling recommendation serving into an optimized microservices pipeline:
1. [cite_start]**Candidate Retrieval Stage:** Filters down thousaadnds of items in the catalog to dozens of relevant items using collaborative co-occurrence patterns and content-based item profiles[cite: 850, 854, 855].
2. [cite_start]**ML Ranking Stage:** Combines user and item profile metrics through a LambdaMART learning-to-rank algorithm to optimize ranking lists based on Normalized Discounted Cumulative Gain (NDCG).

### ✨ Key Features
* [cite_start]**Two-Stage RecSys Architecture:** Separates candidate retrieval from ranking to achieve stable execution performance ($\le15\text{ms}$) across large product catalogs.
* [cite_start]**Implicit Feedback Modeling:** Transforms raw user logs (`view`, `cart`, `purchase`) into structured interaction metrics using dynamic business weight factors[cite: 825].
* [cite_start]**Tree-Based Ranker Model:** Trains a custom LightGBM LambdaMART ranker that handles complex features natively and learns ranking orders directly.
* [cite_start]**Epsilon-Greedy Exploration Knobs:** Features an adjustable discovery factor ($\epsilon$-greedy) to continuously test and display long-tail items, mitigating filter bubbles and tracking blind spots[cite: 558, 805].
* [cite_start]**Cold-Start Safeguards:** Blends category popularity and text-based similarity metrics to provide reliable recommendations for new users or items with zero historical interaction logs[cite: 558, 856].

---

## 🛠️ Tech Stack
* [cite_start]**Language:** Python 3.11+ [cite: 802]
* [cite_start]**Machine Learning & Ranking Core:** LightGBM (LambdaMART Objective Matrix) [cite: 802, 913]
* [cite_start]**Feature Vector Modeling:** Scikit-learn (TF-IDF Text Vectors, Cosine Similarity Matrices) [cite: 802, 869]
* [cite_start]**Data Processing Framework:** Pandas, NumPy, Parquet File Formats [cite: 802, 823]
* [cite_start]**Inference Serving Layer:** FastAPI, Uvicorn Performance Subsystems [cite: 802, 931]

---

## 🏗️ Project Structure
```text
E-Commerce-Product-Recommendation-Engine/
├── data/                      # Local storage sandbox for uncompressed transaction logs [cite: 654]
├── outputs/                   # Parquet feature stores and trained ranker model weights [cite: 656]
├── src/                       # Modular Python system logic modules [cite: 655]
│   ├── dataset.py             # Mock data data generation and time-based splitters [cite: 677]
│   ├── features.py            # Implicit feedback scoring and feature store aggregations [cite: 849]
│   ├── candidate_gen.py       # Co-occurrence and content similarity candidate retrievers [cite: 884]
│   ├── ranker.py              # LambdaMART ranker compilation and training scripts [cite: 930]
│   └── test_recsys.py         # Pytest integration tests for verification execution
├── main.py                    # Real-time FastAPI serving app routing rules [cite: 662]
├── requirements.txt           # Unified dependency tracking parameters [cite: 660]
└── README.md                  # System overview and portfolio documentation [cite: 659]