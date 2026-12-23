"""Wheels, tyres, brakes, fork, swingarm - procedural, real motorcycle dimensions."""
import numpy as np, functools
from ..core import geo as g
@functools.lru_cache(None)
def tyre(R=.30, w=.12, rim=.216, seed=0, na=520, nw=40):
    """Radial sport tyre, axis X. Dense grid with carved sipes, wear bars, sidewall ribs."""
    a = np.linspace(0, 2 * np.pi, na, endpoint=False); s = np.linspace(-1, 1, nw); hw = w / 2; crown = R - .30 * w * np.abs(s) ** 2.2 * 1.05; x = hw * np.sin(s * np.pi / 2 * .98); r = crown.copy()
    side = np.array([[hw * .99, R - .37 * w], [hw * 1.0, R - .46 * w], [hw * .97, (R + rim) / 2 + .01], [hw * .86, rim + .018], [hw * .74, rim + .006], [hw * .68, rim - .004]]); prof = np.r_[side[::-1] * [-1, 1], np.c_[x, r], side]; prof = g.catmull(prof, 110)
    A, J = np.meshgrid(a, np.arange(len(prof)), indexing='ij'); X = prof[J, 0]; Rr = prof[J, 1]; u = X / hw; n = 26; ph = A * n / (2 * np.pi)
    def groove(off, slope, lo, hi, width): q = (ph + off + slope * np.abs(u) + .5) % 1 - .5; q = q / n * 2 * np.pi * R; d = np.clip(1 - np.abs(q) / width, 0, 1); env = np.clip((np.abs(u) - lo) / .05, 0, 1) * np.clip((hi - np.abs(u)) / .06, 0, 1); return np.clip(d * 2.2, 0, 1) * env
    d = .0058 * np.maximum(np.where(u > 0, groove(0, 1.5, .08, .84, .0056), groove(.5, 1.5, .08, .84, .0056)), np.where(u > 0, groove(.42, -.9, .40, .90, .0044), groove(.92, -.9, .40, .90, .0044)))
    tread = Rr > R - .36 * w; Rr = Rr - d * tread; sw = (~tread) & (Rr > rim + .02); Rr = Rr + sw * .0006 * np.sin(Rr * 1100); q = Rr - rim; b = lambda c, w_: np.clip(1.6 - 1.6 * np.abs(q - c) / w_, 0, 1); tick = (np.cos(A * 56) > .15) * (np.cos(A * 4 + .6) > -.35); X = X + np.sign(X) * sw * (.0011 * b(.024, .0016) + .0011 * b(.052, .0016) + .0016 * b(.038, .0075) * tick)       # moulded rings and a band of raised blocks on the sidewall
    V = np.stack([X, Rr * np.cos(A), Rr * np.sin(A)], -1).reshape(-1, 3); m = g.Mesh(V, g.grid_faces(na, len(prof), True, False)); f = m.V[m.F].mean(1); out = (m.fn() * (f * [0, 1, 1])).sum()
    return (m if out > 0 else g.Mesh(m.V, m.F[:, ::-1])).smooth(50)
@functools.lru_cache(None)
def rim(R=.216, w=.09, spokes=5):
    h = w / 2; p = [(R - .001, -h), (R + .006, -h + .003), (R + .006, -h + .008), (R - .010, -h + .016), (R - .020, -h * .3), (R - .020, h * .3), (R - .010, h - .016), (R + .006, h - .008), (R + .006, h - .003), (R - .001, h), (R - .016, h - .010), (R - .028, h * .4), (R - .030, 0), (R - .028, -h * .4), (R - .016, -h + .010)]
    ring = g.lathe(g.catmull(p, 90, True), 200, 'x', closed=True); hub = g.join([g.cyl(.036, w * .95, .006, 64, 'x', bore=.012), g.cyl(.052, .018, .004, 64, 'x', bore=.012).move(x=w * .22), g.cyl(.052, .018, .004, 64, 'x', bore=.012).move(x=-w * .22)])
    sp = []
    for sg in (-1, 1):
        k = 14; t = np.linspace(0, 1, k); y = .034 + t * (R - .022 - .034); off = sg * (.010 + .034 * t ** 1.3); xs = (1 - t) * .012 * sg * 0; wd = .030 * (1 - .45 * np.sin(np.pi * t * .5)); th = .026 * (1 - .35 * t); q = g.superellipse(1, 1, 3.6, 28); sp.append(g.loft([np.c_[q[:, 1] * th[i] + xs[i], np.full(28, y[i]), q[:, 0] * wd[i] + off[i]] for i in range(k)]))
    return g.join([ring, hub, g.array_ring(g.join(sp), spokes, 'x')]).smooth(38)
@functools.lru_cache(None)
def disc(R=.155, ri=.112, t=.0048):
    n = 300; a = np.linspace(0, 2 * np.pi, n, endpoint=False); wob = R - .0035 * (np.cos(a * 9) > .2) * (np.cos(a * 9) - .2); inn = ri + .003 * np.cos(a * 9); m = g.extrude(np.c_[wob * np.cos(a), wob * np.sin(a)], t, .0006, 1, holes=[np.c_[inn * np.cos(a), inn * np.sin(a)]])
    hs = []
    for i in range(36):
        for j, rr in enumerate((ri + .010, ri + .021, ri + .032)):
            q = 2 * np.pi * (i + j * .33) / 36
            if i % 4 != 3: hs.append(g.cyl(.0034, t * 3, 0, 10, 'z').move(rr * np.cos(q), rr * np.sin(q)))
    m = g.diff(m, g.join(hs)).tf(g.R('y', 90)).smooth(30); car = []
    for i in range(9): car.append(g.box(.0055, ri * .42, .016, .002).move(y=ri * .78).rot('x', 40 * i + 8)); car.append(g.cyl(.0075, .009, .0015, 20, 'x').move(y=ri + .001).rot('x', 40 * i + 8))
    return m, g.join(car + [g.cyl(.066, .007, .002, 72, 'x', bore=.045)]).smooth(35)
@functools.lru_cache(None)
def caliper():
    """Radial monobloc, 4 pistons. Origin at disc radius centre; disc plane x=0."""
    P = np.array([[-.055, -.020], [-.048, .018], [-.020, .030], [.020, .030], [.048, .018], [.055, -.020], [.034, -.026], [-.034, -.026]]); b = g.extrude(P, .062, .005, 4); b = g.diff(b, g.box(.13, .040, .012).move(y=-.012), g.box(.030, .034, .09, .004).move(y=.004)); d = [b]
    for x in (-.031, .031): d += [g.cyl(.0145, .010, .003, 36, 'z').move(x, .002, s * .033) for s in (-1, 1)]
    d += [g.bolt(.006, .006).tf(g.T(x, .022, z) @ g.R('x', 90 * np.sign(z))) for x in (-.040, .040) for z in (-.030, .030)]
    body = g.join(d).tf(g.R('y', 90)).smooth(35); pads = g.join([g.box(.004, .026, .085, .001).move(x=s * .0055, y=-.010) for s in (-1, 1)]).smooth(35); return body, pads
def wheel(R, w, rim_r, discs, disc_r=.155):
    """-> list[(mesh, mat)] centred at the hub, axle along X."""
    o = [(tyre(R, w, rim_r), 'rubber_road'), (rim(rim_r, w * .78), 'satin_black')]; rl = g.join([g.torus(rim_r + .0045, .0012, 160, 8, 'x').move(x=s * w * .385) for s in (-1, 1)]).smooth(60); o.append((rl, 'hero_yellow'))
    for x in discs: d, c = disc(disc_r, disc_r * .72); o += [(d.move(x=x), 'brake_steel'), (c.move(x=x), 'gunmetal')]
    o.append((g.join([g.cyl(.013, w * 1.5, .002, 36, 'x', bore=.008), g.cyl(.019, .012, .002, 6, 'x').move(x=w * .75), g.cyl(.004, .035, .001, 12, 'y').move(y=rim_r - .035, x=.0)]).smooth(35), 'steel')); return o
