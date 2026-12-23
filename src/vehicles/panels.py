"""Body-panel modelling: surfaces drawn as designer outlines over a shared smooth skin, with bull-nose edges.
panel() = height field over a view plane; sheet() = the same on any parametric surface S((n,2)) -> (n,3) (canopy glass, engine cowls, wing patches)."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
import shapely
from ..core import geo as g

def skin(ctrl, smoothing=1e-5):
    c = np.asarray(ctrl, float); f = RBFInterpolator(c[:, :2], c[:, 2], kernel='thin_plate_spline', smoothing=smoothing); return lambda P: f(np.asarray(P, float))
def fillet(P, r):
    p = Polygon(P).buffer(0); return p.buffer(-r, quad_segs=10).buffer(2 * r, quad_segs=10).buffer(-r, quad_segs=10) if r else p
def region(outline, holes=(), r=.012):
    """Filleted outline minus filleted holes -> one oriented shapely polygon."""
    poly = outline if isinstance(outline, Polygon) else fillet(outline, r)
    for q in holes: poly = poly.difference(q if isinstance(q, Polygon) else fillet(q, r * .7))
    if poly.geom_type != 'Polygon': poly = max(poly.geoms, key=lambda q: q.area)
    return orient(poly, 1.)
def _mesh2d(poly, h):
    """-> points (rings first), triangles (CCW), rings [(start, n)]."""
    rings = []
    for ring in [poly.exterior, *poly.interiors]: n = max(12, int(ring.length / h)); rings.append(np.array([ring.interpolate(i / n, True).coords[0] for i in range(n)]))
    lo = np.array(poly.bounds[:2]); hi = np.array(poly.bounds[2:]); ny = int((hi[1] - lo[1]) / (h * .87)) + 2; nx = int((hi[0] - lo[0]) / h) + 2; X, Y = np.meshgrid(np.arange(nx), np.arange(ny)); Q = np.c_[(lo[0] + (X + .5 * (Y % 2)) * h).ravel(), (lo[1] + Y * h * .87).ravel()]
    inn = poly.buffer(-h * .55); Q = Q[shapely.contains_xy(inn, Q[:, 0], Q[:, 1])] if not inn.is_empty else Q[:0]; P = np.r_[np.concatenate(rings), Q]; D = Delaunay(P).simplices; c = P[D].mean(1); D = D[shapely.contains_xy(poly, c[:, 0], c[:, 1])]
    a = P[D]; e1, e2 = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]; ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; k = np.abs(ar) > 1e-10; D, ar = D[k], ar[k]; D[ar < 0] = D[ar < 0][:, ::-1]; o = np.cumsum([0] + [len(q) for q in rings]); return P, D, [(o[i], len(q)) for i, q in enumerate(rings)]
def frame_at(S, P, away=None, e=5e-4):
    """Points and unit normals of a parametric surface. `away`: point the normals must face away from (else dS/da x dS/db)."""
    P = np.asarray(P, float); V = S(P); n = g.norm(np.cross(S(P + [e, 0]) - S(P - [e, 0]), S(P + [0, e]) - S(P - [0, e]))); s = 1.
    if away is not None: s = 1. if ((V - np.asarray(away, float)) * n).sum() > 0 else -1.
    return V, n * s, s
def sheet(outline, S, holes=(), thick=.006, h=.014, r=.012, away=None, seg=5, smooth=40):
    """Solid panel of thickness `thick` (going inwards) on the surface S, rounded edges. outline/holes: [(a,b)] or shapely polygons, a and b roughly in metres."""
    poly = region(outline, holes, r); P, D, rings = _mesh2d(poly, h); V, N, s = frame_at(S, P, away); m = _edge(P, D, rings, V, N, s, thick, seg); b = D + len(P); return g.Mesh(m.V, np.r_[m.F, b[:, ::-1] if s > 0 else b], m.N)
def _edge(P, D, rings, V, N, s, thick, seg):
    """Front faces plus bull-nose border down to the back plane (no back faces). Normals come from the surface itself, not from the triangles: reflections stay fair."""
    Vs = [V, V - N * thick]; Ns = [N, -N]; Fs = [D]; k = len(P); base = 2 * k
    for o, m in rings:
        i = np.arange(o, o + m); t = g.norm(np.roll(V[i], -1, 0) - np.roll(V[i], 1, 0)); w = g.norm(np.cross(t, N[i])) * s; pr = i
        for q in range(1, seg + 1):
            an = np.pi * q / seg
            if q < seg: Vs.append(V[i] + w * (thick / 2 * np.sin(an)) - N[i] * (thick / 2 * (1 - np.cos(an)))); Ns.append(N[i] * np.cos(an) + w * np.sin(an)); cur = np.arange(base, base + m); base += m
            else: cur = i + k
            Fs += [np.stack([pr, cur, np.roll(cur, -1)], 1), np.stack([pr, np.roll(cur, -1), np.roll(pr, -1)], 1)]; pr = cur
    F = np.concatenate(Fs); m = g.Mesh(np.concatenate(Vs), F if s > 0 else F[:, ::-1]); fn = m.fn(); q = np.zeros_like(m.V); [np.add.at(q, m.F[:, i], fn) for i in range(3)]; Ns = np.concatenate(Ns); q = g.norm(q); m.N = np.where((q * Ns).sum(1)[:, None] > .985, Ns, g.norm(q + Ns * 1e-3)); return m
def off(S, d, away):
    """Surface S moved by d along its normals (d < 0: inwards)."""
    return lambda P: (lambda V, N, s: V + N * d)(*frame_at(S, P, away))
def folded(outline, S, mat, holes=(), thick=.005, h=.014, r=.012, away=None, lip=.011, pitch=.085, slope=.35, inner='liner'):
    """Pressed body panel as a real part: painted outer skin, folded lip all round, unpainted inner skin with a rib lattice. -> [(mesh, material)], outer skin first."""
    poly = region(outline, holes, r); P, D, rings = _mesh2d(poly, h); V, N, s = frame_at(S, P, away); fr = _edge(P, D, rings, V, N, s, thick, 4); bk = g.Mesh(V - N * thick, D[:, ::-1] if s > 0 else D, -N); o = [(fr, mat)]
    S1 = off(S, -thick * .9, away); one = lambda q: [x for x in (q.geoms if hasattr(q, 'geoms') else [q]) if x.geom_type == 'Polygon' and x.area > 2e-5]
    if lip: o.append((g.join([sheet(orient(x, 1.), S1, (), lip, .014, 0, away, 2) for x in one(poly.buffer(-.0004).difference(poly.buffer(-.0030)))]), mat))
    o.append((bk, inner)); q = poly.buffer(-.0045)
    if pitch and not q.is_empty:
        a0, b0, a1, b1 = poly.bounds; L = [shapely.LineString([(a, b0 - .1), (a + slope * (b1 - b0 + .2), b1 + .1)]) for a in np.arange(a0 - .4 * (b1 - b0) + pitch * .5, a1 + .4 * (b1 - b0), pitch)] + [shapely.LineString([(a0 - .1, b), (a1 + .1, b)]) for b in np.arange(b0 + pitch * .55, b1, pitch)]
        net = shapely.unary_union([x.buffer(.0017, cap_style='flat') for x in L]).intersection(q); m = [sheet(orient(x, 1.), S1, (), .0075, .016, 0, away, 2) for x in one(net)]; o += [(g.join(m), inner)] if m else []
    return o
def edging(poly, S, away=None, a=.0012, b=.0040):
    """Machined bare edge: a flat strip between a and b metres inside the outer border of a finished plate."""
    p = orient(Polygon(poly.exterior), 1.); q = p.buffer(-a).difference(p.buffer(-b)); q = q if q.geom_type == 'Polygon' else max(q.geoms, key=lambda x: x.area); return sheet(q, off(S, .0004, away), (), .0010, .016, 0, away, 2)
def field(height, plane='zy', sign=1, crease=None, off=0.):
    """Height field -> parametric surface. plane 'zy' side view (offset=+x*sign), 'xz' top view (offset=y), 'xy' front view (offset=z)."""
    H = lambda P: height(P) + (crease(P) if crease else 0) + off
    if plane == 'zy': return lambda P: np.c_[H(P) * sign, P[:, 1], P[:, 0]]
    if plane == 'xz': return lambda P: np.c_[P[:, 0], H(P), P[:, 1]]
    return lambda P: np.c_[P[:, 0], P[:, 1], H(P)]
def _up(plane, sign): return dict(zy=(-1e3 * sign, 0, 0), xz=(0, -1e3, 0), xy=(0, 0, -1e3))[plane]
def panel(outline, height, plane='zy', holes=(), thick=.006, h=.012, r=.012, sign=1, crease=None):
    """outline [(a,b)] in the view plane; height(P)->offset along the view axis."""
    return sheet(outline, field(height, plane, sign, crease), holes, thick, h, r, _up(plane, sign))
def crease_line(p0, p1, depth, width):
    """Character line: smooth ridge with a rolled crest (depth>0 outwards) along p0->p1 in the view plane."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d); d = d / L; n = np.array([-d[1], d[0]])
    def f(P): q = P - p0; s = np.clip((q @ d) / L, 0, 1); u = (q @ n) / width; return depth * np.exp(-(np.sqrt(u * u + .09) - .3) * 1.6) * np.sin(np.pi * np.clip(s, .02, .98)) ** .5
    return f
def fasteners(points, S, r=.006, lift=.001, away=None, kind='bolt'):
    """Hex bolts or flush rivets standing on a parametric surface."""
    V, N, _ = frame_at(S, np.atleast_2d(np.asarray(points, float)), away); b = g.bolt(r, r * .55) if kind == 'bolt' else g.lathe([(0, .0), (r, .0), (r * .92, r * .16), (r * .55, r * .22), (r * .5, r * .10), (0, r * .10)], 14, 'y')
    return g.join([b.tf(g.T(*(v - n * lift)) @ g.frame(n) @ g.R('x', 90)) for v, n in zip(V, N)]).smooth()
def screws(points, height, plane='zy', r=.006, sign=1, lift=.001): return fasteners(points, field(height, plane, sign), r, lift, _up(plane, sign))
def rivets(outline, S, inset=.014, pitch=.045, r=.0028, away=None, holes=(), rad=.012):
    """Row of flush rivets parallel to the panel border."""
    p = region(outline, holes, rad).buffer(-inset); p = p if p.geom_type == 'Polygon' else max(p.geoms, key=lambda q: q.area); L = p.exterior.length; n = max(4, int(L / pitch)); return fasteners([p.exterior.interpolate((i + .5) / n, True).coords[0] for i in range(n)], S, r, .0004, away, 'rivet')
