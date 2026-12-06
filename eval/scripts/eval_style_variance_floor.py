"""Ablation: does flooring each feature's standard deviation improve the
stylometric drift signal when the baseline is only a handful of essays?

Setup (no Hugging Face access needed - uses the public-domain Project
Gutenberg texts that ship with NLTK, fetched once from GitHub): for each
trial, pick a book; build a baseline from 3 random ~700-word segments of it;
then score (a) a fresh segment of the SAME book (should look normal) and
(b) a segment of a book by a DIFFERENT author (should look like a different
writer - the ghostwriting case). ROC-AUC measures how well the raw drift
score separates the two.

Variants compared:
  legacy   - per-feature z-score using the raw sample std (fallback 1.0 if ~0)
  floor-X  - std floored at X * |feature mean| (and a tiny absolute epsilon)

With ``--sweep`` it repeats the comparison at 100/200/350/700-word segments,
which is where ``expected_same_author_drift`` (app/stylometry/fingerprint.py)
gets its length curve from.

Usage:
    python -m eval.scripts.eval_style_variance_floor [--trials 300] [--sweep]

Writes:
    eval/results/style_variance_floor_ablation.json
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from app.stylometry import FEATURE_NAMES, extract_style_vector
from app.stylometry.fingerprint import ABSOLUTE_STD_FLOOR

CORPUS_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
CACHE = Path("eval/datasets/raw/gutenberg")
RESULTS = Path("eval/results/style_variance_floor_ablation.json")
BOOKS = [
    "austen-emma", "austen-persuasion", "austen-sense", "chesterton-ball", "chesterton-brown",
    "chesterton-thursday", "edgeworth-parents", "melville-moby_dick", "carroll-alice",
    "bryant-stories", "burgess-busterbrown", "shakespeare-caesar", "shakespeare-hamlet",
    "shakespeare-macbeth",
]  # fmt: skip
SEGMENT_WORDS = 700
SWEEP_WORDS = (100, 200, 350, 700)
BASELINE_SEGMENTS = 3


def load_books() -> dict[str, str]:
    if not CACHE.exists():
        CACHE.mkdir(parents=True)
        with urllib.request.urlopen(CORPUS_URL, timeout=60) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(CACHE.parent)
    books = {}
    for name in BOOKS:
        text = (CACHE / f"{name}.txt").read_text(encoding="latin-1")
        books[name] = re.sub(r"[ \t]+", " ", re.sub(r"\[[^\]]*\]", " ", text))
    return books


def drift(baseline: list[dict[str, float]], vec: dict[str, float], relative_floor: float | None) -> float:
    n = len(baseline)
    z_squares = []
    for f in FEATURE_NAMES:
        mean = sum(v[f] for v in baseline) / n
        var = sum((v[f] - mean) ** 2 for v in baseline) / (n - 1)
        if relative_floor is None:  # legacy behaviour
            std = math.sqrt(var) if var > 1e-6 else 1.0
        else:
            std = max(math.sqrt(var), relative_floor * abs(mean), ABSOLUTE_STD_FLOOR)
        z_squares.append(((vec[f] - mean) / std) ** 2)
    return math.sqrt(sum(z_squares) / len(z_squares))


def run(books: dict[str, str], segment_words: int, trials: int, seed: int) -> dict[str, dict[str, float]]:
    names = list(books)
    rng = random.Random(seed)

    def segment(book: str) -> dict[str, float]:
        words = books[book].split()
        start = rng.randrange(2000, len(words) - segment_words - 1)
        return extract_style_vector(" ".join(words[start : start + segment_words]))

    variants: dict[str, float | None] = {"legacy": None, "floor-0.15": 0.15, "floor-0.25": 0.25, "floor-0.40": 0.40}
    same: dict[str, list[float]] = {v: [] for v in variants}
    different: dict[str, list[float]] = {v: [] for v in variants}

    for _ in range(trials):
        book = rng.choice(names)
        baseline = [segment(book) for _ in range(BASELINE_SEGMENTS)]
        same_vec = segment(book)
        other = rng.choice([b for b in names if b.split("-")[0] != book.split("-")[0]])
        different_vec = segment(other)
        for variant, floor in variants.items():
            same[variant].append(drift(baseline, same_vec, floor))
            different[variant].append(drift(baseline, different_vec, floor))

    results = {}
    for variant in variants:
        labels = [0] * trials + [1] * trials
        scores = same[variant] + different[variant]
        results[variant] = {
            "roc_auc": round(roc_auc_score(labels, scores), 4),
            "same_author_median_drift": round(float(np.median(same[variant])), 3),
            "same_author_p90_drift": round(float(np.percentile(same[variant], 90)), 3),
            "different_author_median_drift": round(float(np.median(different[variant])), 3),
        }
        print(f"{segment_words:>4} words  {variant:11}", results[variant])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sweep", action="store_true", help="repeat at several segment lengths")
    args = parser.parse_args()

    books = load_books()
    lengths = SWEEP_WORDS if args.sweep else (SEGMENT_WORDS,)
    by_length = {str(n): run(books, n, args.trials, args.seed) for n in lengths}

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(
        json.dumps(
            {
                "dataset": "Project Gutenberg (NLTK corpus), 14 books",
                "trials": args.trials,
                "baseline_segments": BASELINE_SEGMENTS,
                "results_by_segment_words": by_length,
            },
            indent=2,
        )
    )
    print(f"Saved {RESULTS}")


if __name__ == "__main__":
    main()
