"""Hero vehicle with the rider on it: hero_rider_test.py out.jpg p camera [W H spp] | hero_rider_test.py sheet out.jpg [W H spp] (8 transformation stages) | hero_rider_test.py clearance (rider to glass, metres)"""
import sys, os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hero_test import *; from src.characters import rider; from src.vehicles import hero_ship as SH
CAMS.update(close=((1.5, 1.55, 2.0), (0, 1.15, .1), 50), rclose=((-1.5, 1.7, -1.9), (0, 1.1, -.3), 45), cside=((3.0, 1.2, .1), (0, 1.1, -.1), 50))
STAGES = (0., .15, .28, .39, .50, .62, .74, 1.)
def rr(p, t=0., **k): return rider.parts(pose='ride', t=t, **{**h.rider_kw(p), **k})
def go2(out, p, cam, W=432, H=540, spp=12, **k): return go(out, p, cam, W, H, spp, rider=rr(p), **{'throttle': .55 * max(0., (p - .8) / .2), **k})
def sheet(out, W=360, H=450, spp=24):
    ims = [go2(out, p, 'sheet', W, H, spp) for p in STAGES]; post.save(out, np.vstack([np.hstack(ims[:4]), np.hstack(ims[4:])]))
def clearance(p, t=0.):
    """{glass part: smallest distance of any rider vertex to its inner face}, > 0 inside. Analytic surfaces, evaluated in each panel's own moving frame."""
    V = np.concatenate([m.V for m, _ in rr(p, t)]) - [0, h.lift(p), 0]; V = np.c_[V, np.ones(len(V))]; X = h.transforms(p); r = {}; loc = lambda n: (V @ np.linalg.inv(X[n]).T)[:, :3]
    for k in range(SH.NC): q = loc(f'canopy{k}'); d = q - SH.CP; th = np.degrees(np.arctan2(d[:, 1], d[:, 2])); x = np.abs(q[:, 0]); i = (th > SH.TH0 + SH.DT * k) & (th < SH.TH0 + SH.DT * (k + 1)) & (x < SH._xr(th)); r[f'canopy{k}'] = (SH.CR - SH._drop(x) - .0062 * k - .005 - np.hypot(d[:, 1], d[:, 2]))[i]
    for n, a, b in (('paneF', .141, .872), ('paneB', -.545, .129)):
        for s, sd in ((1, 'L'), (-1, 'R')): q = loc(n + sd); z, y = q[:, 2], q[:, 1]; i = (z > a) & (z < b) & (y > SH.SILL(z)) & (y < SH._yr(z)); r[n + sd] = (SH.WX(np.c_[z, y]) - .004 - q[:, 0] * s)[i]
    return {k: float(v.min()) if len(v) else np.inf for k, v in r.items()}
if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'sheet': sheet(a[2], *map(int, a[3:]))
    elif a[1] == 'clearance':
        for p in (.58, .62, .66, .70, .72, .74, .76, .8, .9, 1.): c = clearance(p); print(p, 'min %.3f' % min(c.values()), {k: round(v, 3) for k, v in c.items()}, flush=True)
    else: go2(a[1], float(a[2]), a[3], *map(int, a[4:]))
