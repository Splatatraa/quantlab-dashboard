from datetime import datetime,UTC
from email.utils import parsedate_to_datetime
from http.client import HTTPSConnection
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import json
from pathlib import Path
R=Path(__file__).resolve().parent
def probe(pair):
    h,u=pair
    conn=HTTPSConnection(h,timeout=6)
    d=dict(url='https://'+h+u,ok=False)
    try:
        now=datetime.now(UTC);t=monotonic()
        conn.request('HEAD',u,headers={'User-Agent':'QuantLab-Observation/2.2','Cache-Control':'no-cache'})
        r=conn.getresponse();dt=monotonic()-t
        d.update(utc=now.isoformat(),code=r.status,rtt=round(dt,3),date=r.getheader('Date'),age=r.getheader('Age','0'))
        skew=(parsedate_to_datetime(d['date'])-now).total_seconds()-dt/2
        d.update(skew=round(skew,3),ok=r.status==200 and abs(skew)<=30 and dt<=5 and int(d['age'])==0)
    except Exception as e:d.update(error=type(e).__name__)
    finally:conn.close()
    return d
def measure():
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(probe,[('www.ecb.europa.eu','/stats/eurofxref/eurofxref-daily.xml'),('www.federalreserve.gov','/feeds/press_monetary.xml')])
    return dict(valid=a['ok'] and b['ok'] and abs(a['skew']-b['skew'])<=5,probes=[a,b])
if __name__=='__main__':print(json.dumps(measure()))
