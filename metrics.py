"""
Metrics Store and Evaluation Module
Computes ROUGE/BLEU scores and organizes benchmark results for comparison.
"""

import json
import pandas as pd
import numpy as np
from typing import List, Dict, Optional


def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

    Args:
        predictions: List of generated texts
        references: List of reference texts

    Returns:
        Dict with average ROUGE scores
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("rouge-score not installed. Run: pip install rouge-score")
        return {}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {k: round(np.mean(v), 4) for k, v in scores.items()}


def compute_bleu_score(predictions: List[str], references: List[str]) -> float:
    """
    Compute corpus-level BLEU score.

    Args:
        predictions: List of generated texts
        references: List of reference texts

    Returns:
        BLEU score as float
    """
    try:
        import sacrebleu
    except ImportError:
        print("sacrebleu not installed. Run: pip install sacrebleu")
        return 0.0

    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return round(bleu.score, 4)


def load_results(path: str) -> pd.DataFrame:
    """Load benchmark results from JSON into a DataFrame."""
    with open(path, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def compute_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute summary statistics per quantization level.

    Returns DataFrame with avg latency, throughput, memory, etc.
    """
    summary = df.groupby("quantization").agg(
        avg_latency=("latency_seconds", "mean"),
        std_latency=("latency_seconds", "std"),
        avg_tokens_per_sec=("tokens_per_second", "mean"),
        avg_memory_mb=("peak_memory_mb", "mean"),
        avg_gpu_memory_mb=("gpu_memory_mb", "mean"),
        num_prompts=("prompt_id", "count"),
    ).round(4)
    return summary


def build_comparison_table(results_paths: Dict[str, str]) -> pd.DataFrame:
    """
    Build a side-by-side comparison table from multiple result files.

    Args:
        results_paths: Dict mapping quantization labels to file paths

    Returns:
        Combined summary DataFrame
    """
    frames = []
    for label, path in results_paths.items():
        df = load_results(path)
        summary = compute_summary_stats(df)
        summary["config"] = label
        frames.append(summary)
    return pd.concat(frames)
