import time, numpy as np
from daschlab.apiclient import ApiClient
c=ApiClient()
for rad in [900,1800,3600]:
    t=time.time(); cat=c.invoke("/dasch/dr7/querycat",{"refcat":"apass","ra_deg":301.5644,"dec_deg":44.45685,"radius_arcsec":rad})
    if not isinstance(cat,list): print(rad,"ERR",str(cat)[:200]); continue
    h=cat[0].split(","); A=np.array([l.split(",") for l in cat[1:]])
    mag=A[:,h.index("stdmag")].astype(float); nm=np.array([int(x) if x else 0 for x in A[:,h.index("num_matches")]])
    print(f"r={rad/3600:.2f}deg rows={len(A)} {time.time()-t:.1f}s | m<13: {(mag<13).sum()}  m<14: {(mag<14).sum()}  m<14&nm>500: {((mag<14)&(nm>500)).sum()}  nm>1000: {(nm>1000).sum()}")
