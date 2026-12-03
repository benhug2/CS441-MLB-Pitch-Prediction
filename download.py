import argparse
import time
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
from pybaseball import statcast

p = argparse.ArgumentParser()
p.add_argument('--start', default='2025-04-01')
p.add_argument('--end', default='2026-09-30')
p.add_argument('--team', default='STL', help='Team filter, e.g. STL; captures Statcast records in those games')
p.add_argument('--days', type=int, default=7)
args = p.parse_args()
assert args.days >= 1
start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
assert start <= end
folder = Path('data/raw')
folder.mkdir(parents=True, exist_ok=True)
cur = start
while cur <= end:
    stop = min(cur + timedelta(days=args.days - 1), end)
    file = folder / f'{args.team}_{cur}_{stop}.csv'
    if file.exists() and file.stat().st_size > 0:
        print('CACHED', file)
        cur = stop + timedelta(days=1)
        continue
    for attempt in range(3):
        try:
            print('DOWNLOADING', cur, stop, flush=True)
            df = statcast(start_dt=str(cur), end_dt=str(stop), team=args.team, verbose=False, parallel=False)
            if df is None:
                raise RuntimeError('No response')
            df.to_csv(file, index=False)
            print('SAVED', file, len(df), 'rows', flush=True)
            break
        except Exception as exc:
            print('ERROR', repr(exc), 'attempt', attempt+1, flush=True)
            if attempt == 2:
                raise
            time.sleep(5*(attempt+1))
    cur = stop + timedelta(days=1)
print('DONE: raw CSV files in data/raw')