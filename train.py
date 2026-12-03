import argparse
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from importlib.machinery import SourceFileLoader
#file is called prepare.py, so use a local copy of its stable feature schema.
CLASSES=['Fastball','Breaking','Offspeed']
NUMERIC=['balls','strikes','outs_when_up','inning','on_1b_flag','on_2b_flag',
         'on_3b_flag','pitch_number','prior_pitch_count'] + [f'prior_{c.lower()}_rate' for c in CLASSES] + [f'prior_count_{c.lower()}_rate' for c in CLASSES]
CATEGORICAL=['pitcher','stand','p_throws','inning_topbot','prev_pitch_category']
FEATURES=NUMERIC+CATEGORICAL

p=argparse.ArgumentParser()
p.add_argument('--final',action='store_true',help='Evaluate the locked test set once, after all model decisions')
args=p.parse_args()
folder=Path('data/processed')
train=pd.read_csv(folder/'train.csv',low_memory=False)
val=pd.read_csv(folder/'val.csv',low_memory=False)
for frame in (train,val):
    frame['pitcher']=frame['pitcher'].astype(str)
    for c in CATEGORICAL: frame[c]=frame[c].fillna('Unknown').astype(str)
    for c in NUMERIC: frame[c]=pd.to_numeric(frame[c],errors='coerce')
label_to_id={c:i for i,c in enumerate(CLASSES)}
ytrain=train.target.map(label_to_id).to_numpy()
yval=val.target.map(label_to_id).to_numpy()
if len(np.unique(ytrain))<3: raise SystemExit('Training data has fewer than 3 categories. Download more training data.')
preprocess=ColumnTransformer([
    ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
    ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=True),CATEGORICAL)
])
models={
    'LogisticRegression':LogisticRegression(max_iter=1200,C=1.0),
    'RandomForest':RandomForestClassifier(n_estimators=200,max_depth=18,min_samples_leaf=8,
                                         random_state=441,n_jobs=-1),
    'XGBoost':XGBClassifier(n_estimators=250,max_depth=5,learning_rate=0.07,
                            subsample=0.8,colsample_bytree=0.9,objective='multi:softprob',
                            num_class=3,random_state=441,n_jobs=4,eval_metric='mlogloss')
}

def prior_probs(frame):
    """Non-ML, pitcher + current count pitch frequency, Laplace smoothed."""
    cols=[f'prior_count_{c.lower()}_rate' for c in CLASSES]
    probs=frame[cols].to_numpy(dtype=float)
    return probs/np.maximum(probs.sum(axis=1,keepdims=True),1e-12)

def scores(y,prob):
    pred=np.argmax(prob,axis=1)
    return {'accuracy':round(float(accuracy_score(y,pred)),4),
            'macro_f1':round(float(f1_score(y,pred,average='macro',labels=[0,1,2],zero_division=0)),4),
            'log_loss':round(float(log_loss(y,prob,labels=[0,1,2])),4)}

results={}
results['PitcherCountFrequency']=scores(yval,prior_probs(val))
trained={}
for name,model in models.items():
    print('Fitting',name,flush=True)
    pipeline=Pipeline([('preprocess',preprocess),('model',model)])
    pipeline.fit(train[FEATURES],ytrain)
    trained[name]=pipeline
    results[name]=scores(yval,pipeline.predict_proba(val[FEATURES]))
print('\nVALIDATION METRICS')
print(pd.DataFrame(results).T.sort_values('macro_f1',ascending=False).to_string())
Path('results').mkdir(exist_ok=True)
pd.DataFrame(results).T.sort_values('macro_f1',ascending=False).to_csv('results/validation_metrics.csv')
#choose model using validation macro F1; if tie, prefer the simpler model.
priority=['PitcherCountFrequency','LogisticRegression','RandomForest','XGBoost']
winner=max(priority,key=lambda m:(results[m]['macro_f1'],-priority.index(m)))
print('\nVALIDATION WINNER:',winner)
Path('results/model_selection.json').write_text(json.dumps({'selection_metric':'validation_macro_f1','winner':winner,'metrics':results},indent=2))
if winner in trained: joblib.dump(trained[winner],'results/selected_model.joblib')

if args.final:
    sentinel=Path('results/final_test_metrics.csv')
    if sentinel.exists():
        raise SystemExit('Final evaluation already exists; refusing to repeat testing. Preserve the locked result.')
    test=pd.read_csv(folder/'test_LOCKED.csv',low_memory=False)
    test['pitcher']=test['pitcher'].astype(str)
    for c in CATEGORICAL: test[c]=test[c].fillna('Unknown').astype(str)
    for c in NUMERIC: test[c]=pd.to_numeric(test[c],errors='coerce')
    ytest=test.target.map(label_to_id).to_numpy()
    final_results={}
    for name in priority:
        prob=prior_probs(test) if name=='PitcherCountFrequency' else trained[name].predict_proba(test[FEATURES])
        final_results[name]=scores(ytest,prob)
    pd.DataFrame(final_results).T.to_csv(sentinel)
    print('\nFINAL LOCKED TEST METRICS')
    print(pd.DataFrame(final_results).T.to_string())
    prob=prior_probs(test) if winner=='PitcherCountFrequency' else trained[winner].predict_proba(test[FEATURES])
    pred=np.argmax(prob,axis=1)
    print('\nSELECTED MODEL CLASSIFICATION REPORT\n',classification_report(ytest,pred,labels=[0,1,2],target_names=CLASSES,zero_division=0))
    ConfusionMatrixDisplay(confusion_matrix(ytest,pred,labels=[0,1,2]),display_labels=CLASSES).plot(cmap='Blues',values_format='d')
    plt.title(f'Locked 2026 test — {winner}')
    plt.tight_layout()
    plt.savefig('results/test_confusion_matrix.png',dpi=180)
    plt.close()
    print('Saved results/final_test_metrics.csv and test_confusion_matrix.png')
else:
    print('Development run only. When ready, run python 03_train.py --final ONCE.')