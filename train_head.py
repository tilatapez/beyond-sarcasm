"""Train the small classifier head that the app uses, and save it to app/head.joblib.

Same model as my Phase 2a baseline (code/baselines.py): frozen WavLM-base-plus, hidden layer 4,
mean over time -> StandardScaler -> logistic regression (C=0.01, balanced class weights).
Layer 4 and C=0.01 were picked on the dev set in Phase 2a. Here the head is refit on train + dev,
the same data the Kaggle competitors had. The test set is never used for training.

Usage: python train_head.py --project PATH
PATH is my project folder with features/ (saved WavLM embeddings) and data/ (labels and split).
The dataset is not in this repo (see DATASET_CARD.md), so you only need this to retrain the head.
"""
import argparse, pathlib
import joblib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser(); ap.add_argument("--project", required=True)
ROOT = pathlib.Path(ap.parse_args().project)
OUT = pathlib.Path(__file__).resolve().parent / "head.joblib"
LAYER, C = 4, 0.01

E = np.load(ROOT / "features/wavlm_base_plus.npy")
ids = (ROOT / "features/wavlm_base_plus_ids.txt").read_text().split()
row = {c: i for i, c in enumerate(ids)}
g = pd.concat([pd.read_csv(ROOT / "data/ground_truth.csv")] +
              ([pd.read_csv(ROOT / "data/v02/ground_truth_v02.csv")] if (ROOT / "data/v02/ground_truth_v02.csv").exists() else []))
df = pd.read_csv(ROOT / "data/split.csv").merge(g[["clip_id", "label"]], on="clip_id")
trdv = df[df.split != "test"]

X = E[[row[c] for c in trdv.clip_id], LAYER]
head = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=510))
head.fit(X, trdv.label)
joblib.dump({"head": head, "layer": LAYER, "encoder": "microsoft/wavlm-base-plus"}, OUT)
print("trained on", len(trdv), "clips; classes:", list(head.classes_))
