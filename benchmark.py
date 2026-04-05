"""
Benchmarking Engine for LLM Optimization Lab
Runs model variants on standardized prompts and records performance metrics.
"""

import time
import json
import psutil
import torch
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict


@dataclass
class BenchmarkResult:
    """Stores results from a single benchmark run."""
    model_name: str
    quantization: str  # "fp16", "int8", "int4"
    prompt_id: int
    prompt_category: str
    generated_text: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    tokens_per_second: float
    peak_memory_mb: float
    gpu_memory_mb: Optional[float]


def get_system_info() -> Dict:
    """Collect current system hardware information."""
    info = {
        "cpu_count": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "gpu_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / (1024**3), 2
        )
    return info


def load_eval_prompts(path: str = "data/eval_prompts.json") -> List[Dict]:
    """Load evaluation prompts from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    return data["prompts"]


def measure_inference(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    device: str = "auto",
) -> Dict:
    """
    Run a single inference and measure performance metrics.

    Returns dict with generated_text, latency, tokens_per_second, memory stats.
    """
    # Encode input
    inputs = tokenizer(prompt, return_tensors="pt")
    if device != "cpu" and torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    input_length = inputs["input_ids"].shape[1]

    # Clear GPU cache for accurate memory measurement
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # Measure inference
    mem_before = psutil.Process().memory_info().rss / (1024**2)
    start_time = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    mem_after = psutil.Process().memory_info().rss / (1024**2)

    # Decode output
    output_ids = outputs[0][input_length:]
    generated_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    output_tokens = len(output_ids)
    latency = end_time - start_time
    tps = output_tokens / latency if latency > 0 else 0

    # GPU memory
    gpu_mem = None
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.max_memory_allocated() / (1024**2)

    return {
        "generated_text": generated_text,
        "input_tokens": input_length,
        "output_tokens": output_tokens,
        "latency_seconds": round(latency, 4),
        "tokens_per_second": round(tps, 2),
        "peak_memory_mb": round(max(mem_after, mem_before), 2),
        "gpu_memory_mb": round(gpu_mem, 2) if gpu_mem else None,
    }


def run_benchmark(
    model,
    tokenizer,
    model_name: str,
    quantization: str,
    prompts: List[Dict],
    max_new_tokens: int = 128,
) -> List[BenchmarkResult]:
    """
    Run full benchmark suite on a model variant.

    Args:
        model: Loaded HuggingFace model
        tokenizer: Corresponding tokenizer
        model_name: Name identifier for the model
        quantization: Quantization level string (fp16/int8/int4)
        prompts: List of prompt dicts from eval_prompts.json
        max_new_tokens: Maximum tokens to generate per prompt

    Returns:
        List of BenchmarkResult objects
    """
    results = []
    for prompt_data in prompts:
        metrics = measure_inference(
            model, tokenizer, prompt_data["prompt"], max_new_tokens
        )
        result = BenchmarkResult(
            model_name=model_name,
            quantization=quantization,
            prompt_id=prompt_data["id"],
            prompt_category=prompt_data["category"],
            **metrics,
        )
        results.append(result)
        print(f"  Prompt {prompt_data['id']} ({prompt_data['category']}): "
              f"{metrics['tokens_per_second']} tok/s, "
              f"{metrics['latency_seconds']}s latency")
    return results


def save_results(results: List[BenchmarkResult], path: str):
    """Save benchmark results to JSON."""
    data = [asdict(r) for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Results saved to {path}")
