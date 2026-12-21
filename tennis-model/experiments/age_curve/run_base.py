import pandas as pd
from elo_model import load_matches, run_elo
from evaluate import scored, TUNE_START, TEST_START
df = load_matches()
p = {"k_scale":300,"surface_weight":0.25,"margin_weight":1.0,"margin_source":"points"}
preds,_ = run_elo(df,p)
preds["tune"]=scored(preds,TUNE_START,TEST_START); preds["test"]=scored(preds,TEST_START)
preds.to_pickle("/home/user/work/preds.pkl")
print(preds.tune.sum(), preds.test.sum())
