# Stock Price Prediction — RNN, LSTM & Attention
**Course:** Artificial Intelligence / Deep Learning | **Marks:** 20

---

## Setup (2 steps)

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter

# Place AAPL_stock.csv in the same folder as the notebook
jupyter notebook Stock_RNN_LSTM_Attention.ipynb
```

Run all cells top-to-bottom. The first cell auto-installs packages.

---

## Project Structure

```
stock_rnn/
├── Stock_RNN_LSTM_Attention.ipynb   ← main notebook (Parts A–F)
├── AAPL_stock.csv                   ← stock dataset (1258 rows, 2019–2024)
├── requirements.txt
├── README.md
└── outputs/
    ├── A_closing_price.png
    ├── B_normalization.png
    ├── C_rnn_training_loss.png
    ├── C_rnn_predictions.png
    ├── D_lstm_training_loss.png
    ├── D_lstm_predictions.png
    ├── D_model_comparison.png
    ├── D_comparison_table.csv
    ├── E_attention_analysis.png
    ├── E_all_models_comparison.png
    ├── E_full_comparison.csv
    └── F_final_summary.csv
```

---

## Parts Overview

### Part A — Dataset Preparation (4 marks)
- Loads `AAPL_stock.csv` (1258 rows × 6 columns)
- Target column: `Close` price
- Shows shape, first 5 rows, and descriptive statistics
- Plots closing price line chart + volume bar chart

### Part B — Preprocessing (4 marks)
- Applies `MinMaxScaler` → scales to [0, 1]
- Creates sliding window sequences: **past 10 days → predict day 11**
- Shows 3 complete input-output examples (scaled + USD)
- Splits: 80% train / 20% test

### Part C — Simple RNN Model (4 marks)
```
Input(10,1) → SimpleRNN(64) → Dense(1)
```
- 10 epochs, Adam(lr=0.001), MSE loss
- Plots training + validation loss & MAE curves
- Reports RMSE and MAE on test set
- Plots predicted vs actual prices

### Part D — LSTM Model (4 marks)
```
Input(10,1) → LSTM(64) → Dense(1)
```
- Identical hyperparameters to RNN
- Full comparison table: RMSE / MAE / Training Time
- Side-by-side loss curves and RMSE bar chart

### Part E — LSTM + Attention (2 marks bonus)
```
Input(10,1) → LSTM(64, return_sequences=True) → BahdanauAttention → Dense(32) → Dense(1)
```
- Custom Bahdanau attention layer (learnable weights per timestep)
- Visualises attention weights: shows which past days the model focuses on
- All-3-model overlay prediction plot

### Part F — Final Analysis (2 marks)
Written answers to:
1. Which model performed best?
2. Why LSTM outperforms Simple RNN (vanishing gradient + gating)
3. What is long-term dependency in time-series?

---

## Model Architecture Comparison

| Model | Layer | Parameters | Vanishing Gradient |
|-------|-------|------------|-------------------|
| Simple RNN | SimpleRNN(64) → Dense(1) | ~4,000 | ✗ Suffers badly |
| LSTM | LSTM(64) → Dense(1) | ~17,000 | ✓ Solved via cell state |
| LSTM+Attention | LSTM(64) → Attention → Dense(32) → Dense(1) | ~22,000 | ✓ + selective focus |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `AAPL_stock.csv not found` | Place CSV in same folder as notebook |
| TensorFlow install fails | Use `pip install tensorflow-cpu` on older machines |
| CUDA/GPU errors | Add `import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'` at top |
| `n_iter` TSNE error | Not used in this project |
| Slow training | Reduce `EPOCHS` to 5 or `BATCH_SIZE` to 64 |

---

## License
MIT — for academic use.
