import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, statsmodels.api as sm
from daschlab.lightcurves import Lightcurve
from daschlab.photometry import _postproc_phot_table, _tabulate_phot_data
import contextlib, io
lc = _postproc_phot_table(Lightcurve, _tabulate_phot_data(json.load(open(sys.argv[1]))))
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): lc.apply_standard_rejections()
d = lc.drop.rejected(verbose=False); d = d[~d["magcal_magdep"].mask]
yr=(d["time"].jyear-1940)/100; m=np.asarray(d["magcal_magdep"]); ser=np.asarray(d["series"])
keep=[k for k in set(ser) if (ser==k).sum()>=20]; s=np.isin(ser,keep); yr,m,ser=yr[s],m[s],ser[s]
def fit(X,label,y=None):
    y=m if y is None else y
    r=sm.RLM(y,X,M=sm.robust.norms.HuberT()).fit(); print(f"{label:38s} slope {r.params[1]:+.3f} ± {r.bse[1]:.3f} mag/century")
fit(sm.add_constant(yr),"pooled, no series offsets")
D=np.stack([(ser==k).astype(float) for k in keep[1:]],1)
fit(np.column_stack([np.ones_like(yr),yr,D]),f"with {len(keep)} series offsets")
pre=yr<0.13
fit(sm.add_constant(yr[pre]),"pre-1953 only (before Menzel gap)",m[pre])
