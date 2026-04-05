"""
Recommendation Engine
Selects optimal model configurations based on hardware constraints
and performance thresholds.
"""

import pandas as pd
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class HardwareConstraints:
    """User-specified hardware constraints."""
    max_ram_gb: float
    max_gpu_memory_gb: Optional[float] = None
    max_latency_seconds: Optional[float] = None
    min_tokens_per_second: Optional[float] = None


@dataclass
class Recommendation:
    """A deployment recommendation with reasoning."""
    quantization: str
    model_name: str
    expected_memory_mb: float
    expected_latency: float
    expected_throughput: float
    quality_score: Optional[float]
    reasoning: str
    fits_constraints: bool


def recommend_config(
    summary_df: pd.DataFrame,
    constraints: HardwareConstraints,
    quality_scores: Optional[Dict[str, float]] = None,
) -> List[Recommendation]:
    """
    Recommend model configurations based on constraints.

    Strategy:
    1. Filter configs that fit within memory constraints
    2. Filter by latency/throughput if specified
    3. Rank remaining by quality (ROUGE) then throughput

    Args:
        summary_df: Summary statistics DataFrame from metrics module
        constraints: User hardware constraints
        quality_scores: Optional dict mapping quantization -> avg ROUGE score

    Returns:
        Sorted list of Recommendation objects (best first)
    """
    recommendations = []
    max_ram_mb = constraints.max_ram_gb * 1024

    for idx, row in summary_df.iterrows():
        quant = idx if isinstance(idx, str) else row.get("quantization", "unknown")

        # Check memory constraint
        fits = True
        reasons = []

        mem_mb = row.get("avg_memory_mb", 0) or row.get("avg_gpu_memory_mb", 0)
        if mem_mb > max_ram_mb:
            fits = False
            reasons.append(f"Memory ({mem_mb:.0f} MB) exceeds limit ({max_ram_mb:.0f} MB)")

        # Check latency constraint
        if constraints.max_latency_seconds and row["avg_latency"] > constraints.max_latency_seconds:
            fits = False
            reasons.append(
                f"Latency ({row['avg_latency']:.2f}s) exceeds limit "
                f"({constraints.max_latency_seconds}s)"
            )

        # Check throughput constraint
        if constraints.min_tokens_per_second and row["avg_tokens_per_sec"] < constraints.min_tokens_per_second:
            fits = False
            reasons.append(
                f"Throughput ({row['avg_tokens_per_sec']:.1f} tok/s) below minimum "
                f"({constraints.min_tokens_per_second} tok/s)"
            )

        if fits:
            reasoning = f"Fits all constraints. Memory: {mem_mb:.0f} MB, Latency: {row['avg_latency']:.2f}s, Throughput: {row['avg_tokens_per_sec']:.1f} tok/s"
        else:
            reasoning = "; ".join(reasons)

        q_score = quality_scores.get(quant) if quality_scores else None

        rec = Recommendation(
            quantization=quant,
            model_name=row.get("model_name", "unknown"),
            expected_memory_mb=mem_mb,
            expected_latency=row["avg_latency"],
            expected_throughput=row["avg_tokens_per_sec"],
            quality_score=q_score,
            reasoning=reasoning,
            fits_constraints=fits,
        )
        recommendations.append(rec)

    # Sort: fitting configs first, then by quality (descending), then by throughput
    recommendations.sort(
        key=lambda r: (
            not r.fits_constraints,
            -(r.quality_score or 0),
            -r.expected_throughput,
        )
    )
    return recommendations
