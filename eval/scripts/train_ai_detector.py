"""Trains the AI-generated-text classifier on HC3 (Hello-SimpleAI/HC3), which
pairs the same questions answered by humans and by ChatGPT across several
domains - a good proxy for "could a student have handed this in as their own
answer".

Two feature backends (see app/ai_detector):

  lite  - language-model-free surface features; trains in seconds, no PyTorch.
          This is the model the Render deployment ships.
  gpt2  - GPT-2 perplexity/burstiness; slow (one LM pass per sentence) and
          needs PyTorch, but the stronger detector.

Usage:
    python -m eval.scripts.train_ai_detector --backend lite [--n-per-class 1000]
    python -m eval.scripts.train_ai_detector --backend gpt2 [--n-per-class 400]

Writes:
    models/ai_detector_<backend>.json             <- the trained model (plain JSON: scaler + coefficients)
    eval/results/ai_detector_<backend>_metrics.json   <- held-out precision/recall/F1/AUC, for the README

Commit the model JSON: the API loads it automatically and then reports the
AI-text signal as *calibrated* instead of an uncalibrated heuristic.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from app.ai_detector import AITextDetector
from app.ai_detector.classifier import model_path_for

RESULTS_DIR = Path("eval/results")
MIN_WORDS = 25


def load_hc3_examples(n_per_class: int, seed: int = 42) -> tuple[list[str], list[int]]:
    from datasets import load_dataset

    # HC3's original loading script is no longer supported by recent `datasets`
    # versions; load the auto-converted parquet mirror HF generates instead.
    ds = load_dataset("Hello-SimpleAI/HC3", "default", split="train", revision="refs/convert/parquet")
    rng = random.Random(seed)

    human_texts: list[str] = []
    ai_texts: list[str] = []
    for row in ds:
        human_texts += [a for a in (row.get("human_answers") or []) if a and len(a.split()) >= MIN_WORDS]
        ai_texts += [a for a in (row.get("chatgpt_answers") or []) if a and len(a.split()) >= MIN_WORDS]

    rng.shuffle(human_texts)
    rng.shuffle(ai_texts)
    human_texts, ai_texts = human_texts[:n_per_class], ai_texts[:n_per_class]
    return human_texts + ai_texts, [0] * len(human_texts) + [1] * len(ai_texts)


def extract_features_batch(detector: AITextDetector, texts: list[str]) -> np.ndarray:
    rows = []
    start = time.time()
    for i, text in enumerate(texts, start=1):
        features = detector.extract_features(text)
        rows.append([features[name] for name in detector.feature_names])
        if i % 100 == 0:
            print(f"  extracted {i}/{len(texts)} ({time.time() - start:.0f}s elapsed)")
    return np.array(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["lite", "gpt2"], default="lite")
    parser.add_argument("--n-per-class", type=int, default=None, help="default: 1000 (lite) / 400 (gpt2)")
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()
    n_per_class = args.n_per_class or (1000 if args.backend == "lite" else 400)

    print(f"Loading up to {n_per_class} human + {n_per_class} ChatGPT examples from HC3...")
    texts, labels = load_hc3_examples(n_per_class)
    print(f"Loaded {len(texts)} examples ({sum(labels)} AI, {len(labels) - sum(labels)} human).")

    detector = AITextDetector(backend=args.backend, model_path="/nonexistent")  # features only
    print(f"Extracting {args.backend} features...")
    X = extract_features_batch(detector, texts)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(X_train), y_train)

    y_pred = clf.predict(scaler.transform(X_test))
    y_proba = clf.predict_proba(scaler.transform(X_test))[:, 1]
    metrics = {
        "backend": args.backend,
        "dataset": "Hello-SimpleAI/HC3 (config=default)",
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "learned_coefficients": dict(zip(detector.feature_names, clf.coef_[0].tolist(), strict=True)),
    }
    print(json.dumps(metrics, indent=2))

    artifact = {
        "backend": args.backend,
        "trained_on": metrics["dataset"],
        "feature_names": detector.feature_names,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    model_path = model_path_for(args.backend)
    model_path.parent.mkdir(exist_ok=True)
    model_path.write_text(json.dumps(artifact, indent=2))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / f"ai_detector_{args.backend}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {model_path}\nSaved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
