import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

PITCH_GROUPS = {
    'FF':'Fastball', 'FT':'Fastball', 'SI':'Fastball', 'FC':'Fastball',
    'SL':'Breaking', 'ST':'Breaking', 'SV':'Breaking', 'CU':'Breaking',
    'KC':'Breaking', 'CS':'Breaking',
    'CH':'Offspeed', 'FS':'Offspeed', 'FO':'Offspeed', 'SC':'Offspeed',
}
CLASSES = ['Fastball','Breaking','Offspeed']
NUMERIC = ['balls','strikes','outs_when_up','inning','on_1b_flag','on_2b_flag',
           'on_3b_flag','pitch_number','prior_pitch_count'] + [
               f'prior_{c.lower()}_rate' for c in CLASSES] + [
               f'prior_count_{c.lower()}_rate' for c in CLASSES]
CATEGORICAL = ['pitcher','stand','p_throws','inning_topbot','prev_pitch_category']
FEATURES = NUMERIC+CATEGORICAL

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=441)
p.add_argument('--test-games', type=int, default=12)
p.add_argument('--min-test-pitches', type=int, default=100)
args = p.parse_args()
files = sorted(Path('data/raw').glob('*.csv'))
if not files:
    raise SystemExit('No data/raw/*.csv found. Run 01_download.py first.')
required = {'game_date','game_pk','at_bat_number','pitch_number','pitch_type',
            'pitcher','stand','p_throws','balls','strikes','outs_when_up','inning',
            'inning_topbot','on_1b','on_2b','on_3b'}
parts=[]
for f in files:
    try:
        df=pd.read_csv(f, low_memory=False)
    except pd.errors.EmptyDataError:
        continue
    if not df.empty:
        absent=required-set(df.columns)
        if absent: raise ValueError(f'{f}: missing columns {absent}')
        parts.append(df[list(required)].copy())
if not parts: raise SystemExit('All downloads were empty.')
df=pd.concat(parts,ignore_index=True)
for c in ['game_pk','at_bat_number','pitch_number','pitcher','balls','strikes','outs_when_up','inning']:
    df[c]=pd.to_numeric(df[c],errors='coerce')
df['game_date']=pd.to_datetime(df['game_date'],errors='coerce')
df=df.dropna(subset=['game_date','game_pk','at_bat_number','pitch_number','pitcher'])
df=df.drop_duplicates(['game_pk','at_bat_number','pitch_number'])
df['target']=df['pitch_type'].astype(str).map(PITCH_GROUPS)
unknown=df.loc[df.target.isna(),'pitch_type'].value_counts()
print('Unmapped pitch types (excluded):',unknown.to_dict())
df=df.dropna(subset=['target']).copy()
#statcast comes newest-first from the API; reverse into pitch chronology.
df=df.sort_values(['game_date','game_pk','at_bat_number','pitch_number']).reset_index(drop=True)
for c in ['on_1b','on_2b','on_3b']:
    df[f'{c}_flag']=df[c].notna().astype(int)
df['pitcher']=df['pitcher'].astype('Int64').astype(str)
df['prev_pitch_category']=df.groupby(['game_pk','pitcher'])['target'].shift(1).fillna('Start')
#previous observations per pitcher only; current pitch is never included.
pg=df.groupby('pitcher',sort=False)
df['prior_pitch_count']=pg.cumcount()
for category in CLASSES:
    label=(df['target']==category).astype(int)
    previous=label.groupby(df['pitcher']).cumsum()-label
    df[f'prior_{category.lower()}_rate']=(previous+1)/(df['prior_pitch_count']+len(CLASSES))
    count_key=[df['pitcher'],df['balls'],df['strikes']]
    count_num=df.groupby(['pitcher','balls','strikes'],dropna=False).cumcount()
    prior_at_count=label.groupby(count_key,dropna=False).cumsum()-label
    df[f'prior_count_{category.lower()}_rate']=(prior_at_count+1)/(count_num+len(CLASSES))
#historical rate defaults use Laplace smoothing; pitcher ID is an ML feature.
for c in ['stand','p_throws','inning_topbot']:
    df[c]=df[c].fillna('Unknown').astype(str)
#strict split: 2025 and earlier => train; Apr-Jun 2026 => validation; Aug-Sep 2026 => hand-curated game-heldout evaluation; July unused in fitting.
train=df[df.game_date<'2026-01-01'].copy()
val=df[(df.game_date>='2026-04-01')&(df.game_date<='2026-06-30')].copy()
pool=df[(df.game_date>='2026-08-01')&(df.game_date<='2026-09-30')].copy()
if min(len(train),len(val),len(pool))==0:
    raise SystemExit(f'Insufficient data by split: train={len(train)}, val={len(val)}, test_pool={len(pool)}. Download training seasons plus Apr-Jun and Aug-Sep 2026.')
#fixed-seed selection of distinct entire games, not an existing ML test split.
counts=pool.groupby('game_pk').size()
eligible=counts[counts>=args.min_test_pitches].index.to_numpy()
if len(eligible)<args.test_games:
    raise SystemExit(f'Only {len(eligible)} qualifying games; reduce --test-games or --min-test-pitches, or download more data.')
rng=np.random.default_rng(args.seed)
selected=sorted(map(int,rng.choice(eligible,size=args.test_games,replace=False)))
test=pool[pool.game_pk.isin(selected)].copy()
Path('data/processed').mkdir(parents=True,exist_ok=True)
for name,sub in [('train',train),('val',val),('test_LOCKED',test)]:
    path=Path('data/processed')/f'{name}.csv'
    sub[FEATURES+['target','game_date','game_pk','at_bat_number']].to_csv(path,index=False)
    print(name, len(sub),'pitches',sub.target.value_counts(normalize=True).round(3).to_dict())
manifest={'seed':args.seed,'selection':'Fixed seed uniform sample of distinct qualifying games from Aug-Sep 2026 STL filtered raw game records','min_test_pitches':args.min_test_pitches,'game_ids':selected,'game_dates':{str(g):str(test.loc[test.game_pk==g,'game_date'].iloc[0].date()) for g in selected},'train_end':'2025-12-31','validation_period':'2026-04-01 through 2026-06-30','test_period':'2026-08-01 through 2026-09-30','pitch_mapping':PITCH_GROUPS,'discarded_unmapped':unknown.to_dict(),'n_test_pitches':int(len(test))}
Path('data/processed/test_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Test game IDs:',selected)
print('Do not use data/processed/test_LOCKED.csv until final model is selected.')