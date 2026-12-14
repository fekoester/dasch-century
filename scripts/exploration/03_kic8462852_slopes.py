import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from daschlab.lightcurves import Lightcurve
from daschlab.photometry import _postproc_phot_table, _tabulate_phot_data
lc = _postproc_phot_table(Lightcurve, _tabulate_phot_data(json.load(open(sys.argv[1]))))
print(lc.colnames)
lc.summary()
lc.apply_standard_rejections()
g = lc.drop.rejected(verbose=False)
det = ~g["magcal_magdep"].mask if hasattr(g["magcal_magdep"],"mask") else np.isfinite(g["magcal_magdep"])
d = g[det]
yr = d["time"].jyear; m = np.asarray(d["magcal_magdep"]); e=np.asarray(d["magcal_magdep_rms"].filled(np.nan) if hasattr(d["magcal_magdep_rms"],"filled") else d["magcal_magdep_rms"])
print("detections", len(d), "years", yr.min(), yr.max())
# robust slope (Theil-Sen-ish via Huber IRLS) overall and per series
from scipy.stats import theilslopes
s = theilslopes(m, yr); print(f"Theil-Sen slope all: {100*s[0]:+.3f} mag/century  CI [{100*s[2]:+.3f},{100*s[3]:+.3f}]")
ser = np.asarray(d["series"])
for k in sorted(set(ser), key=lambda k:-(ser==k).sum())[:10]:
    sel = ser==k
    if sel.sum()<40: continue
    ss = theilslopes(m[sel], yr[sel])
    print(f"  series {k:5s} n={sel.sum():4d} yrs {yr[sel].min():.0f}-{yr[sel].max():.0f} median m={np.median(m[sel]):.2f} slope {100*ss[0]:+.2f} [{100*ss[2]:+.2f},{100*ss[3]:+.2f}] mag/cy")
# decade medians & gap
dec = (yr//10)*10
for D in np.unique(dec): 
    s_=dec==D; print(f"  {int(D)}s n={s_.sum():4d} median={np.median(m[s_]):.3f} MAD={1.4826*np.median(abs(m[s_]-np.median(m[s_]))):.3f}")
