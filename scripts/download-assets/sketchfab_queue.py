# sequential, polite: honours Retry-After
import sys, time, subprocess, os
sys.path.insert(0,'/home/user/HungerStation-Mission-Mars/scripts/download-assets'); sys.argv=['x','none']
import urllib.error, sketchfab as s
W=dict(l.split('=') for l in open('/home/user/HungerStation-Mission-Mars/scripts/download-assets/want.txt').read().split())
from sources import *
for n,u in W.items():
    if os.path.exists(f'{A}/models/sketchfab/{n}.glb'): continue
    for k in range(4):
        try: run([lambda: s.fetch(u,n)]); 
        except Exception as e: print(n,repr(e)[:120],flush=True)
        if os.path.exists(f'{A}/models/sketchfab/{n}.glb'): print('got',n,flush=True); break
        time.sleep(45)
    time.sleep(6)
