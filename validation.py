import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CLASSES = ['Fastball', 'Breaking', 'Offspeed']
ALL_NUMERIC = ['balls', 'strikes', 'outs_when_up', 'inning', 'on_1b_flag', 'on_2b_flag', 'on_3b_flag', 'pitch_number', 'prior_pitch_count'] + [f'prior_{c.lower()}_rate' for c in CLASSES] + [f'prior_count_{c.lower()}_rate' for c in CLASSES]
ALL_CATEGORICAL = ['pitcher', 'stand', 'p_throws', 'inning_topbot', 'prev_pitch_category']
OUT = Path('results/validation_review')
OUT.mkdir(parents=True, exist_ok=True)
train = pd.read_csv('data/processed/train.csv', low_memory=False)
val = pd.read_csv('data/processed/val.csv', low_memory=False)
for frame in (train, val):
    for c in ALL_NUMERIC:
        frame[c] = pd.to_numeric(frame[c], errors='coerce')
    for c in ALL_CATEGORICAL:
        frame[c] = frame[c].fillna('Unknown').astype(str)
y_train = pd.Categorical(train.target, categories=CLASSES).codes
y_val = pd.Categorical(val.target, categories=CLASSES).codes
if (y_train < 0).any() or (y_val < 0).any():
    raise ValueError('Unknown target class detected')

selection = json.loads(Path('results/tuning/selected_xgb_config.json').read_text())
features = selection['features']
numeric = [c for c in features if c in ALL_NUMERIC]
categorical = [c for c in features if c in ALL_CATEGORICAL]

def preprocess(nums, cats):
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), nums),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cats),
    ])

freqcols = [f'prior_count_{c.lower()}_rate' for c in CLASSES]
frequency = val[freqcols].to_numpy(dtype=float)
frequency /= np.maximum(frequency.sum(axis=1, keepdims=True), 1e-12)

counts = np.bincount(y_train, minlength=3)
inv = len(y_train) / (3 * counts)
weight_strength = float(selection['class_weight_strength'])
weights = inv[y_train] ** weight_strength
weights /= weights.mean()
weighted = Pipeline([
    ('prep', preprocess(numeric, categorical)),
    ('model', XGBClassifier(objective='multi:softprob', num_class=3, eval_metric='mlogloss', random_state=441, n_jobs=4, **selection['parameters']))
])
print('Training selected weighted XGBoost...', flush=True)
weighted.fit(train[features], y_train, model__sample_weight=weights)
xgb_probs = weighted.predict_proba(val[features])

rf = Pipeline([
    ('prep', preprocess(ALL_NUMERIC, ALL_CATEGORICAL)),
    ('model', RandomForestClassifier(n_estimators=200, max_depth=18, min_samples_leaf=8, random_state=441, n_jobs=-1))
])
print('Training original random forest...', flush=True)
rf.fit(train[ALL_NUMERIC + ALL_CATEGORICAL], y_train)
rf_probs = rf.predict_proba(val[ALL_NUMERIC + ALL_CATEGORICAL])

probabilities = {'Frequency baseline': frequency, 'Random forest': rf_probs, 'Weighted XGBoost': xgb_probs}
rows = []
for name, probs in probabilities.items():
    preds = probs.argmax(axis=1)
    report = classification_report(y_val, preds, labels=[0, 1, 2], target_names=CLASSES, output_dict=True, zero_division=0)
    rows.append({'model': name, 'accuracy': accuracy_score(y_val, preds), 'macro_f1': f1_score(y_val, preds, average='macro', labels=[0, 1, 2], zero_division=0), 'log_loss': log_loss(y_val, probs, labels=[0, 1, 2]), **{f'{c.lower()}_f1': report[c]['f1-score'] for c in CLASSES}, **{f'{c.lower()}_recall': report[c]['recall'] for c in CLASSES}})
    cm = confusion_matrix(y_val, preds, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
    ax.set_title(f'Validation: {name}')
    fig.tight_layout()
    fig.savefig(OUT / f'{name.lower().replace(" ", "_")}_confusion.png', dpi=180)
    plt.close(fig)
result = pd.DataFrame(rows).sort_values('macro_f1', ascending=False)
result.to_csv(OUT / 'model_comparison.csv', index=False)
print('\nVALIDATION MODEL COMPARISON')
print(result.round(4).to_string(index=False))

#cluster bootstrap across GAME IDs: avoids treating pitches within the same game as independent.
ids = val['game_pk'].to_numpy()
games = np.unique(ids)
locations = [np.flatnonzero(ids == g) for g in games]
rng = np.random.default_rng(441)
bootstrap = []
print(f'\nGame-cluster bootstrap over {len(games)} validation games (1000 resamples)...', flush=True)
for _ in range(1000):
    sample = rng.integers(0, len(games), len(games))
    take = np.concatenate([locations[i] for i in sample])
    yy = y_val[take]
    x_f1 = f1_score(yy, xgb_probs[take].argmax(axis=1), labels=[0, 1, 2], average='macro', zero_division=0)
    b_f1 = f1_score(yy, frequency[take].argmax(axis=1), labels=[0, 1, 2], average='macro', zero_division=0)
    r_f1 = f1_score(yy, rf_probs[take].argmax(axis=1), labels=[0, 1, 2], average='macro', zero_division=0)
    bootstrap.append({'xgb_minus_frequency_f1': x_f1 - b_f1, 'xgb_minus_rf_f1': x_f1 - r_f1})
boots = pd.DataFrame(bootstrap)
summary = []
for col in boots.columns:
    a = boots[col].to_numpy()
    summary.append({'difference': col, 'observed': float(result.set_index('model').loc['Weighted XGBoost', 'macro_f1'] - result.set_index('model').loc['Frequency baseline' if 'frequency' in col else 'Random forest', 'macro_f1']), 'ci_95_lower': np.quantile(a, .025), 'ci_95_upper': np.quantile(a, .975), 'bootstrap_fraction_positive': np.mean(a > 0)})
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT / 'bootstrap_comparison.csv', index=False)
print('\nVALIDATION GAME-CLUSTER BOOTSTRAP (95% percentile intervals)')
print(summary_df.round(4).to_string(index=False))
print('\nSaved:', OUT)
print('LOCKED TEST DATA NOT READ. No final model/test evaluation performed.')