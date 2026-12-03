import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, log_loss)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CLASSES = ['Fastball', 'Breaking', 'Offspeed']
ALL_NUMERIC = ['balls', 'strikes', 'outs_when_up', 'inning', 'on_1b_flag',
               'on_2b_flag', 'on_3b_flag', 'pitch_number', 'prior_pitch_count'] + [
                   f'prior_{c.lower()}_rate' for c in CLASSES] + [
                   f'prior_count_{c.lower()}_rate' for c in CLASSES]
ALL_CATEGORICAL = ['pitcher', 'stand', 'p_throws', 'inning_topbot', 'prev_pitch_category']
FREQUENCY_COLS = [f'prior_count_{c.lower()}_rate' for c in CLASSES]


def preprocess(numeric, categorical):
    return ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), categorical),
    ])


def normalize_frame(df):
    for c in ALL_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in ALL_CATEGORICAL:
        df[c] = df[c].fillna('Unknown').astype(str)
    return df


def labels(df):
    result = pd.Categorical(df['target'], categories=CLASSES).codes
    if (result < 0).any():
        raise ValueError('Unrecognized target class')
    return result


def summarize(y, probs):
    preds = probs.argmax(axis=1)
    report = classification_report(y, preds, labels=[0, 1, 2],
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    return {'accuracy': accuracy_score(y, preds),
            'macro_f1': f1_score(y, preds, labels=[0, 1, 2], average='macro', zero_division=0),
            'log_loss': log_loss(y, probs, labels=[0, 1, 2]),
            **{f'{c.lower()}_f1': report[c]['f1-score'] for c in CLASSES},
            **{f'{c.lower()}_recall': report[c]['recall'] for c in CLASSES}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm-final', action='store_true',
                        help='Confirm that all model choices are frozen and the test set may be opened ONCE')
    args = parser.parse_args()
    if not args.confirm_final:
        raise SystemExit('Final test is sealed. Run with --confirm-final only when ready.')

    output = Path('results/final_evaluation')
    old_final = Path('results/final_test_metrics.csv')
    if output.exists() or old_final.exists():
        raise SystemExit('A final evaluation appears to exist. Refusing to rerun the locked test.')
    selection_file = Path('results/tuning/selected_xgb_config.json')
    manifest_file = Path('data/processed/test_manifest.json')
    if not selection_file.exists() or not manifest_file.exists():
        raise SystemExit('Missing frozen configuration or test manifest.')
    config = json.loads(selection_file.read_text())
    manifest = json.loads(manifest_file.read_text())
    if config.get('metric') != 'validation_macro_f1':
        raise SystemExit('Unexpected model-selection metric.')
    features = config['features']
    numeric = [c for c in features if c in ALL_NUMERIC]
    categorical = [c for c in features if c in ALL_CATEGORICAL]
    if set(features) - set(ALL_NUMERIC + ALL_CATEGORICAL):
        raise SystemExit('Selected features include unrecognized columns.')

    #train on original training data; do not retrain on validation because that would change the model tested relative to the selection protocol.
    train = normalize_frame(pd.read_csv('data/processed/train.csv', low_memory=False))
    y_train = labels(train)
    counts = np.bincount(y_train, minlength=3)
    inv = len(y_train) / (3.0 * counts)
    weights = inv[y_train] ** float(config['class_weight_strength'])
    weights /= weights.mean()

    weighted_xgb = Pipeline([
        ('prep', preprocess(numeric, categorical)),
        ('model', XGBClassifier(objective='multi:softprob', num_class=3,
                                eval_metric='mlogloss', random_state=441, n_jobs=4,
                                **config['parameters']))
    ])
    print('Training FROZEN weighted XGBoost...', flush=True)
    weighted_xgb.fit(train[features], y_train, model__sample_weight=weights)

    rf = Pipeline([
        ('prep', preprocess(ALL_NUMERIC, ALL_CATEGORICAL)),
        ('model', RandomForestClassifier(n_estimators=200, max_depth=18,
                                         min_samples_leaf=8, random_state=441, n_jobs=-1))
    ])
    print('Training frozen random forest...', flush=True)
    rf.fit(train[ALL_NUMERIC + ALL_CATEGORICAL], y_train)

    print('Model settings frozen. Opening locked test data ONCE.', flush=True)
    test = normalize_frame(pd.read_csv('data/processed/test_LOCKED.csv', low_memory=False))
    ids = set(test.game_pk.astype(int).unique())
    if ids != set(manifest['game_ids']) or len(test) != manifest['n_test_pitches']:
        raise SystemExit('Test set does not match its frozen manifest; no evaluation run.')
    y_test = labels(test)
    baseline = test[FREQUENCY_COLS].to_numpy(dtype=float)
    baseline /= np.maximum(baseline.sum(axis=1, keepdims=True), 1e-12)
    probabilities = {
        'Frequency baseline': baseline,
        'Random forest': rf.predict_proba(test[ALL_NUMERIC + ALL_CATEGORICAL]),
        'Weighted XGBoost': weighted_xgb.predict_proba(test[features])
    }

    #write the final metrics before ancillary figures, so a plotting failure cannot silently cause a repeat test run.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'frozen_model_config.json').write_text(json.dumps(config, indent=2))
    (output / 'test_manifest_snapshot.json').write_text(json.dumps(manifest, indent=2))
    metrics = pd.DataFrame([{'model': name, **summarize(y_test, proba)}
                            for name, proba in probabilities.items()]).sort_values('macro_f1', ascending=False)
    metrics.to_csv(output / 'test_metrics.csv', index=False)
    print('\nFINAL LOCKED TEST METRICS')
    print(metrics.round(4).to_string(index=False))

    for name, proba in probabilities.items():
        pred = proba.argmax(axis=1)
        report = classification_report(y_test, pred, labels=[0, 1, 2],
                                       target_names=CLASSES, zero_division=0)
        (output / (name.lower().replace(' ', '_') + '_classification_report.txt')).write_text(report)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=[0, 1, 2]),
                               display_labels=CLASSES).plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
        ax.set_title('Final test: ' + name)
        fig.tight_layout()
        fig.savefig(output / (name.lower().replace(' ', '_') + '_confusion.png'), dpi=180)
        plt.close(fig)

    #cluster bootstrap on test games for DESCRIPTIVE uncertainty. Does not change model choices or trigger any further tuning.
    game_ids = test['game_pk'].to_numpy()
    locations = [np.flatnonzero(game_ids == g) for g in np.unique(game_ids)]
    rng = np.random.default_rng(441)
    diffs = []
    for _ in range(2000):
        draw = rng.integers(0, len(locations), size=len(locations))
        idx = np.concatenate([locations[i] for i in draw])
        yy = y_test[idx]
        f1s = {name: f1_score(yy, p[idx].argmax(axis=1), labels=[0, 1, 2],
                             average='macro', zero_division=0) for name, p in probabilities.items()}
        diffs.append({'xgb_minus_frequency_f1': f1s['Weighted XGBoost'] - f1s['Frequency baseline'],
                      'xgb_minus_rf_f1': f1s['Weighted XGBoost'] - f1s['Random forest']})
    boot = pd.DataFrame(diffs)
    rows = []
    index = metrics.set_index('model')
    for key, other in [('xgb_minus_frequency_f1', 'Frequency baseline'),
                       ('xgb_minus_rf_f1', 'Random forest')]:
        values = boot[key]
        rows.append({'difference': key,
                     'observed': index.loc['Weighted XGBoost', 'macro_f1'] - index.loc[other, 'macro_f1'],
                     'ci_95_lower': values.quantile(.025), 'ci_95_upper': values.quantile(.975),
                     'bootstrap_fraction_positive': (values > 0).mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'test_game_bootstrap.csv', index=False)
    print('\nFINAL GAME-CLUSTER BOOTSTRAP (12 TEST GAMES)')
    print(summary.round(4).to_string(index=False))
    print('\nSaved final evaluation:', output)
    print('STOP: Do not tune based on test results or rerun this evaluation.')

if __name__ == '__main__':
    main()