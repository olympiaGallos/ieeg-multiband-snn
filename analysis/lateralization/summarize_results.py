from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
parser=argparse.ArgumentParser(description="Summarize lateralization model and robustness outputs.")
parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results'/'models')
B=parser.parse_args().output_dir.resolve()
f=pd.read_csv(B/'primary_models_and_robustness.csv');d=pd.read_csv(B/'per_seizure_differences.csv');d=d[d.analysis=='primary_heatmap_settings']
def holm(v):
 v=np.asarray(v);order=np.argsort(v);out=np.zeros(len(v));prev=0
 for rank,i in enumerate(order):prev=max(prev,min(1.,(len(v)-rank)*v[i]));out[i]=prev
 return out
f['reference_support']=[int(((d[d.patient==r.patient].R_minus_L_DSR>0) if r.reference=='R' else (d[d.patient==r.patient].R_minus_L_DSR<0)).sum()) for r in f.itertuples()]
f['slope_p_holm_7_ge3']=np.nan;valid=f.slope_inference_interpretable;f.loc[valid,'slope_p_holm_7_ge3']=holm(f.loc[valid,'slope_p_raw'])
if not f.slope_accepted.all():f['slope_p_holm_11']=np.nan
f.to_csv(B/'primary_models_and_robustness.csv',index=False)
np.testing.assert_allclose(f.cross_beta,f.mean_seizure_R_minus_L,rtol=1e-8,atol=1e-8)
w=pd.read_csv(B/'window_sweep_fitted_models.csv');assert len(w)==14 and w.accepted.all()
summary=dict(n_patients=len(f),n_seizures=int(f.n_seizures.sum()),patient_reference_agreement=int(f.cross_reference_agreement.sum()),seizure_agreement_with_prediction=int(f.cross_support.sum()),seizure_agreement_with_reference=int(f.reference_support.sum()),cross_holm05=int((f.cross_p_holm_11<.05).sum()),cross_bonf05=int((f.cross_p_bonferroni_11<.05).sum()),accepted_cross=int(f.cross_accepted.sum()),accepted_slope=int(f.slope_accepted.sum()),slope_holm_family='Seven patients with >=3 seizures and accepted fit; p values withheld for two-seizure reporting',slope_holm7_significant=int((f.slope_p_holm_7_ge3<.05).sum()),permutation_holm11_significant=int((f.permutation_p_holm_11<.05).sum()))
(B/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
