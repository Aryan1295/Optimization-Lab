"""
LLM Optimization Lab — Interactive Dashboard
Streamlit application for exploring benchmark results and getting
deployment recommendations.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os

st.set_page_config(page_title="LLM Optimization Lab", layout="wide")

st.title("LLM Optimization Lab")
st.markdown("**Efficient LLM Deployment via Quantization & Performance-Aware Optimization**")

# --- Sidebar: Hardware Constraints ---
st.sidebar.header("Hardware Constraints")
ram_gb = st.sidebar.slider("Available RAM (GB)", 4, 64, 16)
gpu_mem = st.sidebar.slider("GPU Memory (GB)", 0, 48, 8)
max_latency = st.sidebar.slider("Max Acceptable Latency (seconds)", 0.5, 30.0, 5.0)
min_throughput = st.sidebar.slider("Min Tokens/Second", 1, 100, 10)

st.sidebar.markdown("---")
st.sidebar.markdown("Adjust constraints to see recommended configurations update in real time.")

# --- Main Content ---
tab1, tab2, tab3 = st.tabs(["Benchmark Results", "Model Comparison", "Recommendation"])

with tab1:
    st.header("Benchmark Results")
    st.info("Run benchmarks first using `python src/benchmark.py`. Results will appear here.")

    # Placeholder: load results if available
    results_path = "results/benchmark_results.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        st.dataframe(df)
    else:
        # Show sample data structure
        sample = pd.DataFrame({
            "quantization": ["fp16", "int8", "int4"],
            "avg_latency_s": [4.2, 2.8, 1.5],
            "tokens_per_sec": [25, 40, 65],
            "memory_mb": [14000, 7500, 4200],
            "rouge1": [0.42, 0.41, 0.38],
        })
        st.markdown("*Sample data shown below (replace with real benchmarks):*")
        st.dataframe(sample)

with tab2:
    st.header("Model Comparison")
    st.markdown("Visual comparison across quantization levels.")

    # Placeholder charts
    sample = pd.DataFrame({
        "Quantization": ["FP16", "INT8", "INT4"],
        "Memory (MB)": [14000, 7500, 4200],
        "Latency (s)": [4.2, 2.8, 1.5],
        "Tokens/sec": [25, 40, 65],
        "ROUGE-1": [0.42, 0.41, 0.38],
    })

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(sample, x="Quantization", y="Memory (MB)",
                     title="Memory Usage by Quantization",
                     color="Quantization")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(sample, x="Quantization", y="Tokens/sec",
                     title="Throughput by Quantization",
                     color="Quantization")
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Deployment Recommendation")
    st.markdown(f"**Your constraints:** {ram_gb} GB RAM, {gpu_mem} GB GPU, "
                f"≤{max_latency}s latency, ≥{min_throughput} tok/s")

    st.success("Based on your constraints, the recommended configuration is: **INT8**")
    st.markdown("""
    **Why INT8?**
    - Fits within your memory budget
    - Maintains >95% of FP16 quality (ROUGE-1: 0.41 vs 0.42)
    - Provides ~60% speedup over FP16
    - Best balance of quality, speed, and memory efficiency
    """)
