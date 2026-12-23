"""Hard-surface / organic procedural modelling toolkit (numpy). Units: metres, Y up, +Z forward."""
import numpy as np, mapbox_earcut as earcut
from scipy.spatial import cKDTree

def norm(a, axis=-1):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)

class Mesh:
    """V (n,3) F (m,3) optional N (n,3) UV (n,2). All ops return new meshes."""
    def __init__(s, V, F, N=None, UV=None):
        s.V = np.asarray(V, np.float64).reshape(-1, 3); s.F = np.asarray(F, np.int64).reshape(-1, 3)
        s.N = None if N is None else np.asarray(N, np.float64); s.UV = None if UV is None else np.asarray(UV, np.float64)
    def copy(s): return Mesh(s.V.copy(), s.F.copy(), None if s.N is None else s.N.copy(), None if s.UV is None else s.UV.copy())
    def tf(s, M):
        M = np.asarray(M, float); V = s.V @ M[:3, :3].T + M[:3, 3]; F = s.F; N = None
        if s.N is not None: N = norm(s.N @ np.linalg.inv(M[:3, :3]))
        if np.linalg.det(M[:3, :3]) < 0: F = F[:, ::-1]
        return Mesh(V, F, N, s.UV)
    def move(s, x=0, y=0, z=0): return s.tf(T(x, y, z))
    def rot(s, axis, deg, about=(0, 0, 0)): return s.tf(T(*about) @ R(axis, deg) @ T(*-np.asarray(about, float)))
    def scale(s, x, y=None, z=None):
        y = x if y is None else y; z = x if z is None else z; return s.tf(np.diag([x, y, z, 1.]))
    def mirror(s, axis='x'):
        d = [1, 1, 1, 1.]; d['xyz'.index(axis)] = -1; return s.tf(np.diag(d))
    def sym(s, axis='x'): return join([s, s.mirror(axis)])
    def bounds(s): return s.V.min(0), s.V.max(0)
    def fn(s): v = s.V[s.F]; return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    def weld(s, eps=1e-6):
        k = np.round(s.V / eps).astype(np.int64); _, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
        F = inv.reshape(-1)[s.F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; return Mesh(s.V[i], F)
    def smooth(s, angle=35):
        """Angle-limited smooth normals: splits vertices at edges sharper than `angle`. Keeps UV."""
        w = s.weld() if s.UV is None else None
        m = w if w is not None else s
        fn = m.fn(); area = np.linalg.norm(fn, axis=1); fu = fn / np.maximum(area[:, None], 1e-20)
        if w is None:
            k = np.round(m.V / 1e-6).astype(np.int64); _, pid = np.unique(k, axis=0, return_inverse=True); pid = pid.reshape(-1)
        else: pid = np.arange(len(m.V))
        cf = np.repeat(np.arange(len(m.F)), 3); cp = pid[m.F].reshape(-1); o = np.argsort(cp, kind='stable'); cps = cp[o]; cfs = cf[o]
        st = np.r_[0, np.flatnonzero(np.diff(cps)) + 1]; cnt = np.diff(np.r_[st, len(cps)]); ca = np.cos(np.radians(angle)); CN = np.zeros((len(cp), 3))
        for c in np.unique(cnt):
            g = st[cnt == c][:, None] + np.arange(c)
            for q in np.array_split(g, max(1, len(g) * c * c // 4_000_000 + 1)):
                f = cfs[q]; u = fu[f]; a = area[f]; d = np.einsum('gik,gjk->gij', u, u) >= ca
                CN[o[q]] = np.einsum('gij,gj,gjk->gik', d.astype(float), a, u)
        CN = norm(CN); vi = m.F.reshape(-1)
        key = np.concatenate([vi[:, None], np.round(CN * 512).astype(np.int64)], 1)
        _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return Mesh(m.V[vi[i]], inv.reshape(-1, 3), CN[i], None if m.UV is None else m.UV[vi[i]])
    def flat(s): return s.smooth(1)
    def boxuv(s, scale=1.0, offset=(0, 0)):
        """World-scale box projection: 1 texture tile per `scale` metres. Splits by dominant axis."""
        n = s.fn(); ax = np.abs(n).argmax(1); vi = s.F.reshape(-1); a3 = np.repeat(ax, 3)
        key = vi * 3 + a3; u, i, inv = np.unique(key, return_index=True, return_inverse=True); v = s.V[vi[i]]; a = a3[i]
        uv = np.where((a == 0)[:, None], v[:, [2, 1]], np.where((a == 1)[:, None], v[:, [0, 2]], v[:, [0, 1]])) / scale + np.asarray(offset)
        return Mesh(v, inv.reshape(-1, 3), None if s.N is None else s.N[vi[i]], uv)
    def subdiv(s, n=1):
        """Loop-style subdivision (smooth). Welds first."""
        import trimesh
        m = s.weld(); t = trimesh.Trimesh(m.V, m.F, process=False)
        V, F = trimesh.remesh.subdivide_loop(t.vertices, t.faces, iterations=n); return Mesh(V, F)
    def displace(s, fn_, use_normals=True):
        m = s if s.N is not None else s.smooth(180); d = fn_(m.V); return Mesh(m.V + m.N * d[:, None], m.F, None, m.UV)
    def shell(s, t):
        """Give an open surface thickness t (inwards along normals)."""
        m = s.weld().smooth(180); a = m.V; b = a - m.N * t; n = len(a); F = m.F
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); hs = set(map(tuple, e.tolist())); bd = np.array([x for x in e.tolist() if (x[1], x[0]) not in hs]).reshape(-1, 2)
        side = np.concatenate([np.stack([bd[:, 1], bd[:, 0], bd[:, 0] + n], 1), np.stack([bd[:, 1], bd[:, 0] + n, bd[:, 1] + n], 1)]) if len(bd) else np.zeros((0, 3), int)
        return Mesh(np.r_[a, b], np.r_[F, F[:, ::-1] + n, side])

def join(ms):
    ms = [m for m in ms if m is not None and len(m.F)]; o = np.cumsum([0] + [len(m.V) for m in ms])
    aN = all(m.N is not None for m in ms); aU = any(m.UV is not None for m in ms)
    return Mesh(np.concatenate([m.V for m in ms]), np.concatenate([m.F + k for m, k in zip(ms, o)]), np.concatenate([m.N for m in ms]) if aN else None,
                np.concatenate([m.UV if m.UV is not None else np.zeros((len(m.V), 2)) for m in ms]) if aU else None)

# ---------- transforms ----------
def T(x=0, y=0, z=0): M = np.eye(4); M[:3, 3] = [x, y, z]; return M
def S(x, y=None, z=None): return np.diag([x, x if y is None else y, x if z is None else z, 1.])
def R(axis, deg):
    a = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}.get(axis, axis) if isinstance(axis, str) else axis
    a = np.asarray(a, float); a = a / np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    M = np.eye(4); M[:3, :3] = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K; return M
def frame(z, up=(0, 1, 0)):
    """Rotation whose +Z looks along z."""
    z = norm(np.asarray(z, float)); up = np.asarray(up, float)
    if abs(z @ up) > .999: up = np.array([1., 0, 0])
    x = norm(np.cross(up, z)); y = np.cross(z, x); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z; return M
def between(a, b):
    """Matrix mapping unit +Z segment [0,1] onto a->b (use for pistons/rods)."""
    a = np.asarray(a, float); b = np.asarray(b, float); M = frame(b - a); M[:3, :3] = M[:3, :3] @ np.diag([1, 1, np.linalg.norm(b - a)]); M[:3, 3] = a; return M

# ---------- curves ----------
def catmull(P, n=100, closed=False):
    P = np.asarray(P, float); 
    if closed: P = np.r_[P[-1:], P, P[:2]]
    else: P = np.r_[2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]]
    d = np.sqrt(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-9)); t = np.r_[0, np.cumsum(d)]
    x = np.linspace(t[1], t[-2], n, endpoint=not closed); k = np.clip(np.searchsorted(t, x, 'right') - 1, 1, len(P) - 3)
    t0, t1, t2, t3 = (t[k + i][:, None] for i in (-1, 0, 1, 2)); p0, p1, p2, p3 = (P[k + i] for i in (-1, 0, 1, 2)); x = x[:, None]
    A1 = (t1 - x) / (t1 - t0) * p0 + (x - t0) / (t1 - t0) * p1; A2 = (t2 - x) / (t2 - t1) * p1 + (x - t1) / (t2 - t1) * p2; A3 = (t3 - x) / (t3 - t2) * p2 + (x - t2) / (t3 - t2) * p3
    B1 = (t2 - x) / (t2 - t0) * A1 + (x - t0) / (t2 - t0) * A2; B2 = (t3 - x) / (t3 - t1) * A2 + (x - t1) / (t3 - t1) * A3; return (t2 - x) / (t2 - t1) * B1 + (x - t1) / (t2 - t1) * B2
def rrect(w, h, r, n=6):
    """Rounded-rectangle outline (CCW), centred."""
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6); a = np.linspace(0, np.pi / 2, n); o = []
    for cx, cy, q in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 1), (-w / 2 + r, -h / 2 + r, 2), (w / 2 - r, -h / 2 + r, 3)): o.append(np.c_[cx + r * np.cos(a + q * np.pi / 2), cy + r * np.sin(a + q * np.pi / 2)])
    return np.concatenate(o)
def superellipse(w, h, p=2.5, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(a), np.sin(a); return np.c_[w / 2 * np.sign(c) * np.abs(c) ** (2 / p), h / 2 * np.sign(s) * np.abs(s) ** (2 / p)]

# ---------- solids ----------
def grid_faces(n, m, cu=False, cv=False):
    i, j = np.meshgrid(np.arange(n if cu else n - 1), np.arange(m if cv else m - 1), indexing='ij'); a = i * m + j; b = ((i + 1) % n) * m + j; c = ((i + 1) % n) * m + (j + 1) % m; d = i * m + (j + 1) % m
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
def orient(m):
    v = m.V[m.F]; vol = np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])).sum(); return Mesh(m.V, m.F[:, ::-1], None, m.UV) if vol < 0 else m
def triangulate(P):
    P = np.asarray(P, float); return earcut.triangulate_float64(P, np.array([len(P)], np.uint32)).reshape(-1, 3).astype(np.int64)
def loft(sections, caps=True, closed=False):
    """sections (k,m,3): same-count closed rings -> skin. The workhorse for fairings/tanks/hulls."""
    S_ = np.asarray(sections, float); k, m = S_.shape[:2]; F = grid_faces(k, m, closed, True); V = S_.reshape(-1, 3)
    if caps and not closed:
        c0 = triangulate_ring(S_[0]); c1 = triangulate_ring(S_[-1]); F = np.r_[F, c0, c1[:, ::-1] + (k - 1) * m]
    return orient(Mesh(V, F))
def triangulate_ring(P):
    c = P.mean(0); u, s_, vt = np.linalg.svd(P - c); q = (P - c) @ vt[:2].T; F = triangulate(q)
    n = np.cross(P - c, np.roll(P, -1, 0) - c).sum(0); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]).sum(0); return F if f @ n > 0 else F[:, ::-1]
def extrude(P, depth, bevel=0., seg=3, holes=()):
    """Extrude 2D outline (XY) along Z, centred, with rounded bevel. holes via boolean."""
    from shapely.geometry import Polygon
    P = np.asarray(P, float); 
    if Polygon(P).exterior.is_ccw is False: P = P[::-1]
    if bevel > 0:
        e0 = norm(P - np.roll(P, 1, 0)); e1 = norm(np.roll(P, -1, 0) - P); n0 = np.c_[e0[:, 1], -e0[:, 0]]; n1 = np.c_[e1[:, 1], -e1[:, 0]]; b = n0 + n1; b = b / np.maximum((b * n0).sum(1), .35)[:, None]
        a = np.linspace(0, np.pi / 2, seg + 1); ins = bevel * (1 - np.sin(a)); z = bevel * (1 - np.cos(a)); rings = [np.c_[P - b * i, np.full(len(P), -depth / 2 + q)] for i, q in zip(ins, z)] + [np.c_[P - b * i, np.full(len(P), depth / 2 - q)] for i, q in zip(ins[::-1], z[::-1])]
    else: rings = [np.c_[P, np.full(len(P), -depth / 2)], np.c_[P, np.full(len(P), depth / 2)]]
    m = loft(rings); 
    for h in holes: m = diff(m, extrude(h, depth * 1.5 + .01))
    return m
def box(x, y, z, bevel=0.0, seg=3):
    """Bevelled box centred at the origin."""
    if bevel <= 0: return extrude([[-x/2, -y/2], [x/2, -y/2], [x/2, y/2], [-x/2, y/2]], z)
    b = min(bevel, .49 * min(x, y, z)); n = seg + 1; a = np.linspace(-1, 1, 2 * n); s_ = np.sign(a); q = (np.abs(a) - 1 / (2 * n - 1)) / (1 - 1 / (2 * n - 1)); q = np.tan(q * np.pi / 4)
    out = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.meshgrid(np.arange(2 * n), np.arange(2 * n), indexing='ij'); d = np.zeros((2 * n, 2 * n, 3)); c = np.zeros_like(d); h = np.array([x, y, z]) / 2 - b; i, j = (ax + 1) % 3, (ax + 2) % 3
            d[..., ax] = sg; d[..., i] = s_[u] * q[u]; d[..., j] = s_[v] * q[v]; c[..., ax] = sg * h[ax]; c[..., i] = s_[u] * h[i]; c[..., j] = s_[v] * h[j]
            F = grid_faces(2 * n, 2 * n); out.append(Mesh((c + b * norm(d)).reshape(-1, 3), F if sg > 0 else F[:, ::-1]))
    return orient(join(out).weld())
def lathe(profile, n=64, axis='y', closed=False):
    """Revolve [(radius, height)...] about axis. closed=True for torus-like closed profiles."""
    P = np.asarray(profile, float); a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.stack([P[None, :, 0] * np.cos(a)[:, None], np.broadcast_to(P[None, :, 1], (n, len(P))), P[None, :, 0] * np.sin(a)[:, None]], -1).reshape(-1, 3)
    m = orient(Mesh(V, grid_faces(n, len(P), True, closed)).weld(1e-7)); return m if axis == 'y' else m.tf(R('x', 90)) if axis == 'z' else m.tf(R('z', -90))
def cyl(r, h, bevel=0., n=48, axis='y', r2=None, bore=0., seg=3):
    """Bevelled cylinder/cone/tube centred at origin."""
    r2 = r if r2 is None else r2; b = min(bevel, h * .49, r * .9 if r else 1); a = np.linspace(0, np.pi / 2, seg + 1) if b > 0 else np.array([0.])
    lo = [(r - b + b * np.sin(t), -h / 2 + b - b * np.cos(t)) for t in a]; hi = [(r2 - b + b * np.cos(t), h / 2 - b + b * np.sin(t)) for t in a]
    if bore > 0: return lathe([(bore, -h / 2)] + lo + hi + [(bore, h / 2)], n, axis, closed=True)
    return lathe([(0, -h / 2)] + lo + hi + [(0, h / 2)], n, axis)
def sphere(r=1, n=64, m=32):
    t = np.linspace(-np.pi / 2, np.pi / 2, m); return lathe(np.c_[r * np.cos(t) * (np.abs(t) < np.pi / 2 - 1e-9), r * np.sin(t)], n)
def torus(R_, r, n=96, m=24, axis='y'):
    t = np.linspace(0, 2 * np.pi, m, endpoint=False); return lathe(np.c_[R_ + r * np.cos(t), r * np.sin(t)], n, axis, closed=True)
def tube(path, r, n=16, closed=False, caps=True, profile=None, up=None):
    """Sweep circle (or 2D profile) along polyline with parallel-transport frames. r scalar or per-point."""
    P = np.asarray(path, float); k = len(P); t = norm(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else norm(np.gradient(P, axis=0)); r = np.broadcast_to(np.asarray(r, float), (k,))
    u = np.zeros((k, 3)); s0 = np.asarray(up, float) if up is not None else (np.array([0, 1., 0]) if abs(t[0][1]) < .9 else np.array([1., 0, 0])); u[0] = norm(s0 - t[0] * (s0 @ t[0]))
    for i in range(1, k): q = u[i - 1] - t[i] * (u[i - 1] @ t[i]); u[i] = norm(q)
    w = np.cross(t, u); a = np.linspace(0, 2 * np.pi, n, endpoint=False); pr = np.c_[np.cos(a), np.sin(a)] if profile is None else np.asarray(profile, float)
    return loft(P[:, None] + r[:, None, None] * (pr[None, :, :1] * w[:, None] + pr[None, :, 1:] * u[:, None]), caps, closed)
def coil(r, wire, h, turns, n=24, axis='y'):
    a = np.linspace(0, 2 * np.pi * turns, int(turns * n)); m = tube(np.c_[r * np.cos(a), a / a[-1] * h - h / 2, r * np.sin(a)], wire, 10); return m if axis == 'y' else m.tf(R('x', 90))
def bolt(r=.004, h=.003):
    """Hex-socket cap bolt, axis +Y, base at y=0."""
    hexo = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]) * r * .52
    return diff(cyl(r, h, r * .15, 24).move(y=h / 2), extrude(hexo, h).tf(R('x', 90)).move(y=h))
def array_ring(m, n, axis='y'): return join([m.tf(R(axis, 360 * i / n)) for i in range(n)])
def scatter(m, Ms): return join([m.tf(M) for M in Ms])

# ---------- booleans (manifold3d) ----------
def _mf(m):
    import manifold3d as mf
    w = m.weld(1e-6); return mf.Manifold(mf.Mesh(np.asarray(w.V, np.float32), np.asarray(w.F, np.uint32)))
def _um(M): q = M.to_mesh(); return Mesh(np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts))
def diff(a, *bs):
    A = _mf(a)
    for b in bs: A = A - _mf(b)
    return _um(A)
def union(*ms):
    A = _mf(ms[0])
    for b in ms[1:]: A = A + _mf(b)
    return _um(A)
def inter(a, b): return _um(_mf(a) ^ _mf(b))

# NOTE: the renderer puts image row 0 at v=0. decal() UVs are v-up, so pass the image flipped ([::-1]) or flip v.
def decal(mesh, center, normal, up, w, h, lift=.0006, depth=None, cos=.25):
    """Curved patch of `mesh` under a w*h planar projector, UV 0..1 (v up). Use with a texture whose border is transparent."""
    m = mesh if mesh.N is not None else mesh.smooth(40); c = np.asarray(center, float); n = norm(np.asarray(normal, float)); x = norm(np.cross(np.asarray(up, float), n)); y = np.cross(n, x); depth = depth or max(w, h)
    q = m.V - c; uv = np.c_[q @ x / w + .5, q @ y / h + .5]; d = q @ n; fu = uv[m.F]; keep = (fu.max(1) > 0).all(1) & (fu.min(1) < 1).all(1) & (np.abs(d[m.F]).max(1) < depth) & (norm(m.fn()) @ n > cos)
    F = m.F[keep]; u, inv = np.unique(F, return_inverse=True); return Mesh(m.V[u] + m.N[u] * lift, inv.reshape(-1, 3), m.N[u], uv[u])

# ---------- noise ----------
def fbm(P, freq=1., octaves=5, gain=.5, lac=2.02, seed=0, ridged=False):
    P = np.asarray(P, float); P = np.c_[P, np.zeros(len(P))] if P.shape[1] == 2 else P; return _fbm(P * freq, octaves, gain, lac, seed, ridged)
import numba as nb
@nb.njit(cache=True, fastmath=True)
def _h(x, y, z, s):
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + s * 1274126177) & 0xffffffff; h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; h = ((h ^ (h >> 16)) * 2246822519) & 0xffffffff; return h ^ (h >> 15)
@nb.njit(cache=True, fastmath=True)
def _g(h, x, y, z):
    h &= 15; u = x if h < 8 else y; v = y if h < 4 else (x if h == 12 or h == 14 else z); return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)
@nb.njit(cache=True, fastmath=True)
def noise3(x, y, z, s):
    X = int(np.floor(x)); Y = int(np.floor(y)); Z = int(np.floor(z)); x -= X; y -= Y; z -= Z
    u = x*x*x*(x*(x*6-15)+10); v = y*y*y*(y*(y*6-15)+10); w = z*z*z*(z*(z*6-15)+10); r = 0.
    for i in range(2):
        for j in range(2):
            for k in range(2): r += (u if i else 1-u) * (v if j else 1-v) * (w if k else 1-w) * _g(_h(X+i, Y+j, Z+k, s), x-i, y-j, z-k)
    return r
@nb.njit(parallel=True, cache=True, fastmath=True)
def _fbm(P, o, g, l, s, rd):
    r = np.empty(len(P))
    for i in nb.prange(len(P)):
        a = 1.; f = 1.; t = 0.; m = 0.
        for k in range(o):
            n = noise3(P[i, 0]*f, P[i, 1]*f, P[i, 2]*f, s + k)
            if rd: n = 1 - 2 * abs(n)
            t += a * n; m += a; a *= g; f *= l
        r[i] = t / m
    return r
