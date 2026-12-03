# MLB Pitch Type Prediction Using Machine Learning

CS 441 Final Project — Fall 2026  
University of Illinois Urbana-Champaign

## Project Overview

This project uses machine learning to predict whether an MLB pitcher will throw a fastball, breaking ball, or off-speed pitch based on pitching history and game situations.

The project uses MLB Statcast data collected through the pybaseball library, focusing on games involving the St. Louis Cardinals.

## Models

Four approaches were evaluated:

1. Historical Pitcher/Count Frequency Baseline
2. Multinomial Logistic Regression
3. Random Forest
4. Weighted XGBoost (selected model)

## Dataset

| Split | Pitches |
|---|---:|
| Training | 22,517 |
| Validation | 11,379 |
| Test | 1,881 |

The final test set contains 12 independently selected MLB games from 2026 and was held out during model development.

Data source: https://baseballsavant.mlb.com/

## Final Test Results

| Model | Accuracy | Macro F1 | Log Loss |
|---|---:|---:|---:|
| Weighted XGBoost | 0.5205 | 0.4539 | 0.9292 |
| Frequency Baseline | 0.5295 | 0.3936 | 0.9271 |
| Random Forest | 0.5167 | 0.3264 | 0.9141 |

Weighted XGBoost achieved the highest macro F1-score, improving approximately 15.3% relative to the historical-frequency baseline.

## Project Files

- `download.py` — Download Statcast records
- `prepare.py` — Preprocess data and create splits
- `train.py` — Train initial models
- `experiments.py` — Feature ablation experiments
- `tune_xgb.py` — XGBoost hyperparameter tuning
- `validation.py` — Validation comparison and bootstrap
- `final_eval.py` — Frozen final evaluation
- `pitch_predictor_demo.ipynb` — Interactive Jupyter Notebook application
- `data/processed/` — Prepared datasets and test manifest
- `results/` — Experimental results, metrics, and figures

## Installation

Using Python 3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install notebook ipykernel ipywidgets
```

## Running the Application

```bash
jupyter notebook
```

Open `pitch_predictor_demo.ipynb` and run the cells.

The notebook provides an interactive interface where users can select a pitcher, enter a game situation, and generate pitch-category predictions.

## Reproducing Experiments

The scripts are organized in numerical order. The final test evaluation has already been completed and should not be used for additional tuning.

The historical validation experiments and their output files are provided in `results/`.

## Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, pybaseball, Matplotlib, Jupyter Notebook, ipywidgets.

## Acknowledgments

MLB Statcast / Baseball Savant provided the source data.

ChatGPT was used for debugging and documentation support.

## Author

Ben Hug — benhug2