import time, json, sys
import numpy as np
from daschlab.apiclient import ApiClient
c = ApiClient()
cat = c.invoke("/dasch/dr7/querycat", {"refcat":"apass","ra_deg":301.5644,"dec_deg":44.45685,"radius_arcsec":20})
hdr = cat[0].split(","); rows=[dict(zip(hdr,l.split(","))) for l in cat[1:]]
rows.sort(key=lambda r: float(r["dra_asec"])**2+float(r["ddec_asec"])**2)
for r in rows[:4]: print({k:r[k] for k in ["ref_number","gsc_bin_index","stdmag","color","num_matches","dra_asec","ddec_asec"]})
r=rows[0]
t=time.time()
lc = c.invoke("/dasch/dr7/lightcurve", {"refcat":"apass","gsc_bin_index":int(r["gsc_bin_index"]),"ref_number":int(r["ref_number"])})
print("lightcurve rows", len(lc), f"{time.time()-t:.1f}s")
json.dump(lc, open("probe/kic8462852_lc.json","w"))
print(lc[0]); print(lc[1]); print(lc[len(lc)//2])
