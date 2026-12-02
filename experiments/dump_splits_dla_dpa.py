"""Saves the exact E1/E2 data parts to dpa_parts/ so that DPA can be run in a separate numpy<2 environment
(run_dpa_chmura.py). Run from the repository root."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'experiments'))
import e1_benchmark_v2 as e1, e3_noise_v2 as e3
from splits import stratified_parts, class_table
out = str(ROOT / 'dpa_parts') + '/'
Path(out).mkdir(exist_ok=True)
tabs=[]
for ds in e1.ALL_DATASETS:
    X,y,it,iv,tests,tab=e1.get_data(ds)
    np.savez_compressed(out+f'e1_{ds}.npz',Xt=X[it],yt=y[it],Xv=X[iv],yv=y[iv],**{f'Xs{r}':X[t] for r,t in enumerate(tests)},**{f'ys{r}':y[t] for r,t in enumerate(tests)})
    tabs.append(tab); print(ds,len(it),len(iv),len(tests[0]),flush=True)
mine=pd.concat(tabs); fil=pd.read_csv(ROOT / 'results' / 'e1_splits.csv')
m=mine.merge(fil,on=['dataset','part','cls'],suffixes=('_m','_f'))
print('splits zgodne z Filipem:', (m.n_m==m.n_f).all(), len(m), len(fil))
for sc in e3.SCENARIOS:
    X,y=e3.scenario(sc,e3.N_TUNE+e3.N_VAL+e3.N_TEST)
    tot=e3.N_TUNE+e3.N_VAL+e3.N_TEST; f=min(1.0,len(X)/tot)
    (it,iv,its),_=stratified_parts(y,[int(e3.N_TUNE*f),int(e3.N_VAL*f),int(e3.N_TEST*f)],12345)
    np.savez_compressed(out+f'e3_{sc}.npz',Xt=X[it],yt=y[it],Xv=X[iv],yv=y[iv],Xs=X[its],ys=y[its])
print('e3 ok')
