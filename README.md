Advanced Time Series Forecasting with Attention-Based Transformers

A complete Transformer Encoder–Decoder implementation for multivariate time series forecasting

📌 Project Overview

This project implements a from-scratch Transformer model tailored for sequence-to-sequence multivariate time series forecasting, moving beyond classical approaches such as ARIMA or basic RNN/LSTM models.
The project demonstrates:

Custom Transformer Encoder–Decoder architecture

Proper positional encoding, sequence masking, and causal attention

Multivariate dataset generation (5+ features, 1000+ timesteps)

Benchmarking against traditional models (LSTM or SARIMA)

Attention weight extraction & visualization

Thorough evaluation with RMSE, MAE, MAPE

The aim is to provide a full, transparent, and explainable deep-learning forecasting pipeline.

📁 Repository Structure
├── data/
│   ├── generated_dataset.csv
│   └── README.md
│
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── model_transformer.py
│   ├── baseline_models.py
│   ├── train.py
│   ├── evaluate.py
│   └── attention_visualization.py
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── results/
│   ├── attention_maps/
│   ├── predictions/
│   └── metrics/
│
├── README.md
└── requirements.txt

✨ Features
✔ 1. Multivariate Dataset Generation

Synthetic time series with 5–10 correlated features

Incorporates trends, noise, periodicity, chaotic patterns

Generates 1000+ timesteps

Fully reproducible with a set random seed

✔ 2. Custom Transformer Architecture

Encoder–Decoder structure built from scratch

Multi-head self-attention + masking

Learned & sinusoidal positional embeddings

Configurable:

Number of heads

Embedding dimension

Feed-forward network size

Num encoder/decoder layers

✔ 3. Causal Masking for Forecasting

Prevents leakage of future information

Supports:

Encoder padding masks

Decoder look-ahead causal masks

✔ 4. Baseline Models

Used for comparison:

LSTM (Seq2Seq)

SARIMA (if applicable)

✔ 5. Attention Weight Extraction

Extracts encoder layer attention maps

Identifies which historical time steps matter most

Outputs ASCII heatmaps & structured attention tables

✔ 6. Performance Evaluation

Metrics:

RMSE (Root Mean Squared Error)

MAE (Mean Absolute Error)

MAPE (%)

Includes benchmarking tables summarizing:

Accuracy

Training time

Model complexity

🧪 Dataset Description

A synthetic multivariate dataset is programmatically generated using:

Coupled nonlinear dynamics

Periodic (sin/cos) components

Trend + Gaussian noise

Optional exogenous forcing

Example sample:

Timestamp	Feature1	Feature2	Feature3	Feature4	Feature5
t0	0.18	1.22	-0.44	0.95	0.03
t1	0.26	1.18	-0.41	0.92	0.08
🧠 Model Architecture Summary
Transformer Encoder

Multi-Head Self Attention

Feed Forward Network

Layer Normalization

Residual Connections

Transformer Decoder

Masked Multi-Head Self Attention

Encoder-Decoder Cross Attention

Feed-Forward Network

Overall Forecasting Pipeline
Input Sequence → Encoder → Decoder → Forecast Sequence

⚙️ Hyperparameters
Parameter	Default
Embedding Dim	64
Num Heads	4
FFN Dim	128
Encoder Layers	2
Decoder Layers	2
Dropout	0.1
Learning Rate	1e-4
Batch Size	32
Forecast Horizon	10–20 steps
🚀 Training Instructions
1. Install Dependencies
pip install -r requirements.txt

2. Generate Dataset
python src/data_generation.py

3. Train Baseline Models
python src/baseline_models.py

4. Train Transformer
python src/train.py

5. Evaluate and Compare
python src/evaluate.py

6. Visualize Attention
python src/attention_visualization.py

📊 Evaluation Metrics

All results are saved in /results/metrics/.

Example Comparison Table
Model	RMSE	MAE	MAPE (%)
SARIMA	2.94	2.02	14.1
LSTM	1.88	1.31	9.2
Transformer	1.24	0.91	6.8
🔍 Attention Weight Analysis

Attention visualizations highlight which historical points influence the forecast.

Example ASCII Attention Map
Time→   t-7   t-6   t-5   t-4   t-3   t-2   t-1
Layer1  0.02  0.05  0.11  0.19  0.27  0.23  0.13
Layer2  0.01  0.03  0.08  0.21  0.32  0.23  0.12


These results increase interpretability, showing that the model prioritizes mid-range historical patterns instead of only recent values.

📚 Deliverables
✔ 1. Full Python Source Code

Includes:

Data generation

Preprocessing with masking

Transformer from scratch

Baseline benchmarking

Evaluation & visualization

✔ 2. Comprehensive Report

Covers:

Dataset details

Theory & architecture

Training procedure

Performance metrics

Attention analysis

✔ 3. Visualization Outputs

Stored in:

/results/attention_maps/

🛠 Technologies Used

Python 3.9+

NumPy, Pandas

Matplotlib / Seaborn

PyTorch or TensorFlow

Statsmodels (SARIMA)

📄 License

MIT License (if you choose to publish).

🙌 Acknowledgements

This project draws inspiration from:

Vaswani et al. — Attention Is All You Need

PyTorch documentation

Time series literature
