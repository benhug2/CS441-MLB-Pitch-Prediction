import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CLASSES = ['Fastball', 'Breaking', 'Offspeed']
NUMERIC = ['balls', 'strikes', 'outs_when_up', 'inning', 'on_1b_flag',
           'on_2b_flag', 'on_3b_flag', 'pitch_number', 'prior_pitch_count'] + [
           f'prior_{c.lower()}_rate' for c in CLASSES] + [
           f'prior_count_{c.lower()}_rate' for c in CLASSES]
CATEGORICAL = ['pitcher', 'stand', 'p_throws', 'inning_topbot', 'prev_pitch_category']
HISTORY = ['prior_pitch_count'] + [f'prior_{c.lower()}_rate' for c in CLASSES] + [
           f'prior_count_{c.lower()}_rate' for c in CLASSES]
FEATURES = [f for f in NUMERIC + CATEGORICAL if f not in HISTORY]

out = Path('results/tuning')
out.mkdir(parents=True, exist_ok=True)
train = pd.read_csv('data/processed/train.csv', low_memory=False)
val = pd.read_csv('data/processed/val.csv', low_memory=False)
for df in (train, val):
    for col in NUMERIC:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    for col in CATEGORICAL:
        df[col] = df[col].fillna('Unknown').astype(str)
y_train = pd.Categorical(train.target, categories=CLASSES).codes
y_val = pd.Categorical(val.target, categories=CLASSES).codes
assert (y_train >= 0).all() and (y_val >= 0).all()
counts = np.bincount(y_train, minlength=3)
inv = counts.sum() / (3.0 * counts)
print('Training class counts:', dict(zip(CLASSES, map(int, counts))))
print('Inverse-frequency class weights:', dict(zip(CLASSES, np.round(inv, 3))))

numeric = [c for c in FEATURES if c in NUMERIC]
categorical = [c for c in FEATURES if c in CATEGORICAL]

def make_model(params):
    preprocessor = ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), categorical),
    ])
    return Pipeline([
        ('prep', preprocessor),
        ('model', XGBClassifier(objective='multi:softprob', num_class=3,
                                eval_metric='mlogloss', random_state=441, n_jobs=4,
                                **params))
    ])

#moderate search size keeps CPU cost manageable under WSL.
configs = [
    {'n_estimators': 250, 'max_depth': 5, 'learning_rate': 0.07,
     'subsample': 0.8, 'colsample_bytree': 0.9},
    {'n_estimators': 300, 'max_depth': 3, 'learning_rate': 0.05,
     'subsample': 0.85, 'colsample_bytree': 0.9},
    {'n_estimators': 400, 'max_depth': 4, 'learning_rate': 0.04,
     'subsample': 0.8, 'colsample_bytree': 0.85},
]
rows = []
for k, params in enumerate(configs):
    for strength in [0.0, 0.5, 1.0]:
        # 0: none; .5: square root inverse frequency; 1: full inverse frequency.
        weights = inv[y_train] ** strength
        weights = weights / weights.mean()
        name = f'config{k+1}_weight{strength:g}'
        print('Fitting', name, flush=True)
        model = make_model(params)
        model.fit(train[FEATURES], y_train, model__sample_weight=weights)
        probs = model.predict_proba(val[FEATURES])
        preds = probs.argmax(axis=1)
        report = classification_report(y_val, preds, labels=[0, 1, 2],
                                       target_names=CLASSES, output_dict=True,
                                       zero_division=0)
        row = {'experiment': name, 'config_id': k + 1, 'class_weight_strength': strength,
               'accuracy': accuracy_score(y_val, preds),
               'macro_f1': f1_score(y_val, preds, labels=[0, 1, 2],
                                    average='macro', zero_division=0),
               'log_loss': log_loss(y_val, probs, labels=[0, 1, 2])}
        for cls in CLASSES:
            row[f'{cls.lower()}_f1'] = report[cls]['f1-score']
            row[f'{cls.lower()}_recall'] = report[cls]['recall']
        rows.append(row)

result = pd.DataFrame(rows).sort_values(['macro_f1', 'log_loss'], ascending=[False, True])
result.to_csv(out / 'xgb_tuning.csv', index=False)
print('\nVALIDATION-ONLY XGB TUNING RESULTS')
print(result.round(4).to_string(index=False))
selected = result.iloc[0]
selection = {
    'metric': 'validation_macro_f1',
    'features': FEATURES,
    'parameters': configs[int(selected.config_id) - 1],
    'class_weight_strength': float(selected.class_weight_strength),
    'validation_metrics': {x: float(selected[x]) for x in ['accuracy', 'macro_f1', 'log_loss']},
    'note': 'Validation-selected configuration; not evaluated on the locked test data.'
}
(out / 'selected_xgb_config.json').write_text(json.dumps(selection, indent=2))
print('\nSelected:', selected.experiment)
print('Saved', out / 'xgb_tuning.csv', 'and', out / 'selected_xgb_config.json')
print('Locked test set was NOT opened.')