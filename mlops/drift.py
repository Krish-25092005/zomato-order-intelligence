"""Reference-quantile PSI and two-sample KS, with a deterministic shift."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.features import RAW_INPUTS
from mlops.reporting import REPORT,LOG,update,table

NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
WEATHER=['clear','rain','heavy_rain','missing']

def psi(expected_counts,actual_counts):
    e=np.asarray(expected_counts,dtype=float); a=np.asarray(actual_counts,dtype=float)
    if e.sum()==0 or a.sum()==0: raise ValueError('Empty reference or comparison')
    e=e/e.sum(); a=a/a.sum()
    e[e==0]+=1e-4; a[a==0]+=1e-4
    return float(np.sum((a-e)*np.log(a/e)))

def numeric_metrics(reference,actual):
    r=reference.dropna().to_numpy(dtype=float); a=actual.dropna().to_numpy(dtype=float)
    edges=np.unique(np.quantile(r,np.linspace(0,1,11)))
    if len(edges)<=2: bins=np.array([-np.inf,np.inf])
    else: bins=np.r_[-np.inf,edges[1:-1],np.inf]
    p=psi(np.histogram(r,bins=bins)[0],np.histogram(a,bins=bins)[0]); k=ks_2samp(r,a)
    return len(bins)-1,float(k.statistic),float(k.pvalue),p

def weather_counts(s):
    a=s.fillna('missing'); assert set(a.unique())<=set(WEATHER)
    return a.value_counts().reindex(WEATHER,fill_value=0).to_numpy()

def classify(p):
    return 'no drift' if p<.1 else 'monitor' if p<=.2 else 'significant drift'

def shifted_copy(test):
    shifted=test.copy(); shifted['distance_km']+=4
    target=round(.25*len(shifted)); before=int(shifted.weather.eq('heavy_rain').sum()); n=target-before
    eligible=shifted.index[~shifted.weather.eq('heavy_rain').fillna(False)]
    assert 0<=n<=len(eligible)
    selected=np.random.default_rng(42).choice(eligible,size=n,replace=False)
    shifted.loc[selected,'weather']='heavy_rain'
    assert shifted.weather.eq('heavy_rain').sum()==target
    return shifted,before,n,target

def comparison(train,actual):
    rows=[]
    for c in NUMERIC:
        bins,ks,pv,p=numeric_metrics(train[c],actual[c]); rows.append((c,'model feature' if c in RAW_INPUTS else 'not a model feature',bins,f'{ks:.8f}',f'{pv:.8g}',p,classify(p)))
    p=psi(weather_counts(train.weather),weather_counts(actual.weather)); rows.append(('weather','model feature' if 'weather' in RAW_INPUTS else 'not a model feature',4,'N/A','N/A',p,classify(p)))
    return rows

def main():
    train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv'); shifted,before,n,target=shifted_copy(test)
    assert train.weather.isna().sum()==193 and test.weather.isna().sum()==46
    print(f'Reference rows: {len(train)}; test rows: {len(test)}; weather missing: {train.weather.isna().sum()}/{test.weather.isna().sum()}')
    print(f'Heavy rain: {before} -> {target}; relabelled: {n}; seed=42; distance shift +4 km')
    headers=['Feature','Model usage','Bins','KS statistic','KS p-value','PSI','Status']
    base=comparison(train,test); moved=comparison(train,shifted)
    def render(rows): return table(headers,[(*r[:5],f'{r[5]:.8f}',r[6]) for r in rows])
    for title,rows in [('Original test vs training',base),('Shifted test vs training',moved)]: print(title+'\n'+render(rows))
    assert all(r[5]<=.2 for r in base), 'Unexpected significant unshifted drift'
    assert next(r[5] for r in moved if r[0]=='distance_km')>.2, 'Expected distance drift missing'
    assert next(r[2] for r in base if r[0]=='promo_used')==1
    body='## E5. Drift detection\n\nReference: train.csv; comparison: test.csv. Missing numeric values are ignored. Duplicate reference decile edges are removed; outer edges are extended to infinity so out-of-range values are counted. Add 1e-4 to empty-bin proportions. The single-bin promo_used PSI is zero by definition; the KS test still measures binary distribution changes. Weather uses four categories including missing. KS p-values for discrete data are descriptive and may be conservative; PSI is the operational decision rule.\n\n'+f'Weather missing: train={train.weather.isna().sum()}, test={test.weather.isna().sum()}; shifted heavy_rain={target}/{len(test)} (from {before}, relabelled {n}). Shift uses seed 42 and +4 km on observed distances; source files unchanged.\n\n### Original test versus reference\n\n'+render(base)+'\n\n### Shifted test versus reference\n\n'+render(moved)+'\n\n### Weather counts\n\n'+table(['Category','Train','Test','Shifted'],zip(WEATHER,weather_counts(train.weather),weather_counts(test.weather),weather_counts(shifted.weather)))+'\n\nRetraining rule: Investigate any PSI above 0.2 and monitor features between 0.1 and 0.2, checking input quality and labeled performance before acting. If significant drift persists across consecutive monitoring windows or validated performance falls below release gates, retrain on representative recent labeled data and release only after all gates and fairness checks pass.'
    update(REPORT,'E5-drift',body); update(LOG,'E5-drift',body)
    print('DRIFT CHECKS PASSED. Both comparison tables saved.')

if __name__=='__main__': main()
