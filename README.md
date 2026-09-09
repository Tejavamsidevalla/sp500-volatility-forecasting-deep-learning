# Comparative Analysis of Deep Learning Models for S&P 500 Volatility Forecasting with Sentiment Analysis and Explainability

MSc Data & AI dissertation — University of Wales Trinity Saint David (2026)

## Overview
Nine deep learning architectures benchmarked on forecasting 21-day realised
volatility of the S&P 500 (2008–2024), each trained twice: once on market and
technical features alone, and once with FinBERT-derived news sentiment added.
SHAP and LIME are applied to the best model to quantify what actually drives
the forecasts.

## Key Results
| Model | MAE | RMSE | QLIKE |
|---|---|---|---|
| **PatchTST + Sentiment** | **0.0140** | **0.0192** | **0.0330** |
| PatchTST | 0.0164 | 0.0223 | 0.0368 |
| TFT | 0.0166 | 0.0227 | 0.0384 |
| LSTM | 0.0179 | 0.0241 | 0.0395 |
| GARCH-LSTM | 0.0308 | 0.0338 | 0.2824 |
| CNN | 0.0476 | 0.0632 | 0.4382 |

- Attention-based transformers beat recurrent and convolutional baselines on all three metrics.
- Sentiment improved only 3 of 9 architectures — model capacity matters more than adding features.
- GARCH hybrids underperformed standalone deep learning models; conditional volatility appears redundant given the engineered features.
- SHAP (3.21%) and LIME (5.96%) agree sentiment contributes ~3–6% of feature importance, well below the 7.14% equal-weight baseline.

## Models
CNN · GRU · LSTM · Bi-LSTM · PatchTST · Temporal Fusion Transformer · CNN-LSTM · GARCH-LSTM · GARCH-GRU

## Data
- Price/volume + VIX: Yahoo Finance (`yfinance`, SPY ticker), 2008–2024
- News headlines: Kaggle S&P 500 news headlines dataset
- 26 engineered features (log/absolute/squared returns, realised volatility, Parkinson volatility, ATR, RSI, MACD, Bollinger width, skew, kurtosis, VIX), 21-day lookback

## Method
1. Feature engineering and 80:20 chronological split (test from 2021-01-01)
2. MinMax scaling fitted on train only; 21-day sequences built post-split
3. FinBERT sentiment → daily net score + 5-day moving average
4. Identical hyperparameters, callbacks, and splits across all runs
5. Evaluation: MAE, RMSE, QLIKE (rank-sum across all three)
6. SHAP GradientExplainer + LIME on PatchTST_Sentiment
