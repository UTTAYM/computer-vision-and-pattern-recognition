from pathlib import Path
from tempfile import TemporaryDirectory
from metrics import evaluate
import pandas as pd
p=Path(__file__).resolve().parents[1]/'evidence/seed42'
inv=pd.read_csv(p/'inventory.csv').set_index('image')
q={a:pd.read_csv(p/(a+'.csv.gz'),float_precision='round_trip') for a in ['E1','E2','E3_R','E4_v2']}
with TemporaryDirectory() as t:
    evaluate(inv,q,Path(t))
    for n in ['metrics','thresholds','paired_exploratory','background_flags']:
        pd.testing.assert_frame_equal(pd.read_csv(p/(n+'.csv')),pd.read_csv(Path(t)/(n+'.csv')))
print('Seed 42 metrics, thresholds, paired tests and background flags reproduced.')
