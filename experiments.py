from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 441
CLASSES = ['Fastball', 'Breaking', 'Offspeed']
NUMERIC = ['balls','strikes','outs_when_up','inning','on_1b_flag','on_2b_flag',
           'on_3b_flag','pitch_number','prior_pitch_count'] + [f'prior_{c.lower()}_rate' for c in CLASSES] + [f'prior_count_{c.lower()}_rate' for c in CLASSES]
CATEGORICAL = ['pitcher','stand','p_throws','inning_topbot','prev_pitch_category']
FEATURES = NUMERIC + CATEGORICAL
HISTORY = [f'prior_{c.lower()}_rate' for c in CLASSES] + [f'prior_count_{c.lower()}_rate' for c in CLASSES] + ['prior_pitch_count']

out = Path('results/experiments')
out.mkdir(parents=True, exist_ok=True)
train = pd.read_csv('data/processed/train.csv',low_memory=False)
val = pd.read_csv('data/processed/val.csv',low_memory=False)
for frame in (train, val):
    for c in NUMERIC:
        frame[c] = pd.to_numeric(frame[c], errors='coerce')
    for c in CATEGORICAL:
        frame[c] = frame[c].fillna('Unknown').astype(str)

ytr = pd.Categorical(train['target'], categories=CLASSES).codes
yv = pd.Categorical(val['target'], categories=CLASSES).codes
if np.any(ytr < 0) or np.any(yv < 0):
    raise ValueError('Unknown target class found')

def make_pipeline(algorithm, features):
    nums = [c for c in features if c in NUMERIC]
    cats = [c for c in features if c in CATEGORICAL]
    prep = ColumnTransformer([
        ('numeric', Pipeline([('imputer',SimpleImputer(strategy='median')),
                              ('scale',StandardScaler())]),nums),
        ('categorical',OneHotEncoder(handle_unknown='ignore', sparse_output=True),cats),
    ])
    if algorithm == 'XGBoost':
        model = XGBClassifier(n_estimators=250,max_depth=5,learning_rate=0.07,
                              subsample=0.8,colsample_bytree=0.9,
                              objective='multi:softprob',num_class=3,
                              eval_metric='mlogloss',random_state=SEED,n_jobs=4)
    elif algorithm == 'RandomForest':
        model = RandomForestClassifier(n_estimators=200,max_depth=18,
                                       min_samples_leaf=8,random_state=SEED,n_jobs=-1)
    else:
        raise ValueError(algorithm)
    return Pipeline([('preprocess',prep),('model',model)])

def evaluate(name, proba):
    pred = np.argmax(proba,axis=1)
    r = {'experiment':name,
         'accuracy':accuracy_score(yv,pred),
         'macro_f1':f1_score(yv,pred,average='macro',zero_division=0),
         'log_loss':log_loss(yv,proba,labels=[0,1,2])}
    report = classification_report(yv,pred,labels=[0,1,2],target_names=CLASSES,
                                   zero_division=0,output_dict=True)
    for cat in CLASSES:
        r[f'{cat.lower()}_f1'] = report[cat]['f1-score']
        r[f'{cat.lower()}_recall'] = report[cat]['recall']
    display = ConfusionMatrixDisplay.from_predictions(yv,pred,labels=[0,1,2],
                    display_labels=CLASSES,cmap='Blues',values_format='d')
    display.ax_.set_title(f'Validation: {name}')
    plt.tight_layout()
    plt.savefig(out / (name+'.png'),dpi=160)
    plt.close()
    (out/(name+'_classification_report.txt')).write_text(
        classification_report(yv,pred,labels=[0,1,2],target_names=CLASSES,zero_division=0))
    return r

results=[]
#matches train.py's Laplace-smoothed historical-frequency baseline.
prior_columns = [f'prior_count_{c.lower()}_rate' for c in CLASSES]
p = val[prior_columns].to_numpy(dtype=float)
p = p/np.maximum(p.sum(axis=1,keepdims=True),1e-12)
results.append(evaluate('PitcherCountFrequency',p))

experiments = [
    ('XGB_all_features', 'XGBoost', FEATURES),
    ('XGB_no_previous_pitch', 'XGBoost', [c for c in FEATURES if c != 'prev_pitch_category']),
    ('XGB_no_historical_rates', 'XGBoost', [c for c in FEATURES if c not in HISTORY]),
    ('XGB_game_context_only', 'XGBoost', [c for c in FEATURES if c not in HISTORY+['prev_pitch_category','pitcher']]),
    ('RF_all_features', 'RandomForest', FEATURES),
    ('RF_no_previous_pitch', 'RandomForest', [c for c in FEATURES if c != 'prev_pitch_category']),
]
for name,algorithm,features in experiments:
    print('Fitting', name,flush=True)
    model=make_pipeline(algorithm,features)
    model.fit(train[features],ytr)
    proba=model.predict_proba(val[features])
    results.append(evaluate(name,proba))
    if name=='XGB_all_features':
        feature_names=model.named_steps['preprocess'].get_feature_names_out()
        importances=model.named_steps['model'].feature_importances_
        importance_df=pd.DataFrame({'feature':feature_names,'importance':importances})
        importance_df.sort_values('importance',ascending=False).to_csv(out/'xgb_feature_importance.csv',index=False)
        top=importance_df.nlargest(15,'importance').sort_values('importance')
        plt.figure(figsize=(9,6))
        plt.barh(top.feature,top.importance)
        plt.xlabel('XGBoost feature importance (gain, normalized)')
        plt.title('Top 15 model features')
        plt.tight_layout()
        plt.savefig(out/'xgb_feature_importance.png',dpi=160)
        plt.close()

res=pd.DataFrame(results).sort_values('macro_f1',ascending=False)
res.to_csv(out/'validation_experiments.csv',index=False)
print('\nVALIDATION-ONLY EXPERIMENTS')
print(res.round(4).to_string(index=False))
print('\nSaved plots and reports under',out)
print('Locked test set was NOT opened.')