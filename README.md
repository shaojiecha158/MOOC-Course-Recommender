# MOOC Course Sequence Recommender System (Based on SASRec)

A PyTorch implementation of a **Sequential Recommendation System** tailored for Online Education (MOOC) platforms. This project adapts the **SASRec (Self-Attentive Sequential Recommendation)** architecture to predict the next course a student is likely to enroll in based on their historical learning trajectory.

> **Status:** ✅ Active | **Model:** Transformer/Self-Attention | **Task:** Next-Item Prediction

## 🚀 Key Features

* **Robust Data Engineering Pipeline**:
    * Implemented strict **Time-Aware Sorting** logic to eliminate "look-ahead bias" (data leakage) in sequence construction.
    * Built custom **Consistency Checks** to validate integrity between user profiles and interaction logs.
* **State-of-the-Art Architecture**:
    * Utilizes **Multi-Head Self-Attention** mechanisms to capture long-term user interests effectively.
    * Optimized for sparse data typical in educational scenarios (short average sequence length).
* **Reproducible Workflow**:
    * Includes a sample dataset (`data/sample/`) to verify the pipeline out-of-the-box.
    * Modularized code structure separating `preprocessing`, `model definition`, and `training loops`.

## 📂 Project Structure

```text
MOOC-SASRec-Recommender/
├── data/
│   └── sample/              # Sample dataset for quick testing
├── preprocessing/           # ETL & Data Cleaning Scripts
│   ├── course_mismatch_count.py       # Data consistency validator
│   ├── sort_interaction_by_enroll_time.py  # Time-sequence sorter
│   └── data_process.py                # ID Encoding (str -> int)
├── src/                     # Core Algorithm Code
│   ├── model.py             # SASRec model (Transformer layers)
│   ├── main.py              # Training & Evaluation entry point
│   └── utils.py             # Data loaders & Sampling strategies
├── requirements.txt         # Dependencies
└── README.md                # Project Documentation
🛠️ Quick Start1. Environment SetupClone the repository and install dependencies:Bash# Install PyTorch and NumPy
pip install -r requirements.txt
2. Data Preprocessing (ETL)Run the preprocessing pipeline to clean and format the data.Note: This uses the sample data in data/sample/ by default.Bash# Step 1: Sort interactions by enroll_time to ensure causal order
python preprocessing/sort_interaction_by_enroll_time.py

# Step 2: Encode User/Item IDs for the model
python preprocessing/data_process.py
3. Model TrainingTrain the SASRec model using the processed data:Bashpython src/main.py --dataset=user-course_sort --train_dir=default --maxlen=20 --dropout_rate=0.2
(Note: If you have a GPU, add --device=cuda)📊 PerformancePerformance metrics on the Sample Dataset (10 epochs):MetricValueDescriptionNDCG@100.1333Normalized Discounted Cumulative GainHit Rate@100.2000Probability of the target item being in top-10Note: The metrics above are generated from a small sample dataset for demonstration. Performance on the full dataset is expected to be higher.📝 ReferenceThis implementation is based on the paper:Self-Attentive Sequential Recommendation (ICDM 2018)Wang-Cheng Kang, Julian McAuley

## 📊 Performance

Performance metrics on the **Sample Dataset** (10 epochs):

| Metric | Value | Description |
| :--- | :--- | :--- |
| **NDCG@10** | **0.1333** | Normalized Discounted Cumulative Gain |
| **Hit Rate@10** | **0.2000** | Probability of the target item being in top-10 |

*Note: The metrics above are generated from a small sample dataset for demonstration. Performance on the full dataset is expected to be higher.*

## 📝 Reference

This implementation is based on the paper:
* **Self-Attentive Sequential Recommendation** (ICDM 2018)
* *Wang-Cheng Kang, Julian McAuley*