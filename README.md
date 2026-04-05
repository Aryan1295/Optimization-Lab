# LLM Optimization Lab

**Efficient LLM Deployment via Quantization and Performance-Aware Optimization**

A systematic benchmarking and recommendation system that evaluates large language model (LLM) inference across multiple quantization levels (FP16, INT8, INT4) and provides hardware-aware deployment recommendations through an interactive Streamlit dashboard.

## Project Overview

Large language models like Mistral-7B require significant compute and memory, making them impractical on resource-constrained hardware. This project builds an **Optimization Lab** that:

1. **Benchmarks** quantized model variants on standardized prompts
2. **Measures** memory usage, inference latency, and token throughput
3. **Evaluates** output quality via ROUGE/BLEU metrics
4. **Recommends** the best configuration given user-specified hardware constraints

## Repository Structure

```
llm-optimization-lab/
├── data/                  # Evaluation prompts and benchmark datasets
├── notebooks/             # Jupyter notebooks (setup, exploration, benchmarks)
├── src/                   # Core modules (benchmarking, metrics, recommendation)
├── ui/                    # Streamlit dashboard application
├── results/               # Benchmark outputs, plots, comparison tables
├── docs/                  # Architecture diagrams and project documentation
├── requirements.txt       # Python dependencies
└── README.md
```

## Installation & Setup

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU recommended (CPU fallback supported)
- 16 GB+ RAM recommended

### Install

```bash
git clone https://github.com/yourusername/llm-optimization-lab.git
cd llm-optimization-lab
pip install -r requirements.txt
```

### Verify Environment

Open and run the setup notebook to confirm everything works:

```bash
jupyter notebook notebooks/setup.ipynb
```

This notebook will:
- Verify all dependencies are installed
- Load a sample model and tokenizer
- Run a quick inference test
- Display sample benchmark metrics and plots

## How to Run

### 1. Run Benchmarks

```bash
python src/benchmark.py --model mistralai/Mistral-7B-v0.1 --bits 16 8 4
```

### 2. Launch the Dashboard

```bash
streamlit run ui/app.py
```

### 3. Explore Results

Check `results/` for generated comparison tables and plots, or open `notebooks/setup.ipynb` for an interactive walkthrough.

## Dataset Information

This project uses:

- **Evaluation Prompts**: A curated set of 50 prompts spanning summarization, question answering, and reasoning tasks (stored in `data/eval_prompts.json`)
- **CNN/DailyMail** (optional): Subset used for summarization quality evaluation
- **Open QA subsets** (optional): For measuring factual accuracy under quantization

No private or sensitive data is used. All datasets are publicly available.

## Key Technologies

- **HuggingFace Transformers** — Model loading and inference
- **bitsandbytes** — INT8 and INT4 quantization
- **PyTorch** — Backend compute
- **psutil** — System resource profiling
- **ROUGE/BLEU** — Output quality metrics
- **Streamlit** — Interactive dashboard UI

## Author

**Aryan Ghogare**  
Semester Project — Applied Deep Learning, Spring 2026  
Contact: [your-email@university.edu]
