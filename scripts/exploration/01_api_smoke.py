import time, json
from daschlab.apiclient import ApiClient
c = ApiClient()
t=time.time()
cat = c.invoke("/dasch/dr7/querycat", {"refcat":"apass","ra_deg":301.5644,"dec_deg":44.45685,"radius_arcsec":20})
print("querycat", type(cat), (cat[:3] if isinstance(cat,list) else cat), f"{time.time()-t:.1f}s")
