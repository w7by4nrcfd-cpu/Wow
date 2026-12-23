"""Rigged people. Bodies: Microsoft Rocketbox avatars (MIT). All avatars share ONE skeleton, so heads, hands and bodies mix freely.

  python -m src.characters.human fetch      # download + convert source avatars into assets/models/rocketbox

Frame: metres, Y up, facing +Z, character's LEFT is +X, origin on the floor between the feet (rest = A-pose, 1.81 m tall).
Skin      subdivided skinned surface (.pose(rig) -> Mesh)          Rig     named bones, FK + two-bone IK + finger wrap + eye/head aim
Atlas     rest-pose position/normal maps in UV space for painting   plate() armour cut out of the body surface (conforms and skins itself)
"""
import os, sys, json, functools, hashlib, numpy as np, scipy.sparse as sp, numba as nb
from ..core import geo as g, gltf
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); RB = f'{ROOT}/assets/models/rocketbox'; CACHE = '/dev/shm/hs_cache'
AVATARS = {'Fire_Male_01': 'Professions', 'Sports_Male_01': 'Professions'}
norm = g.norm

# ------------------------------------------------------------------ assets
def fetch(names=AVATARS):
    """Download FBX + TGA from the official repository, convert to GLB/PNG/JPG and record the licence."""
    import subprocess, re, tempfile; from PIL import Image
    sys.path.insert(0, f'{ROOT}/scripts/download-assets'); from sources import get, run
    conv = os.environ.get('FBX2GLTF', 'FBX2glTF')          # converter binary: path in the environment variable, else looked up on PATH
    def one(n):
        base = f'https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/master/Assets/Avatars/{AVATARS[n]}/{n}'; d = f'{RB}/{n}'; os.makedirs(d, exist_ok=True)
        with tempfile.TemporaryDirectory() as t:
            f = f'{t}/a.fbx'; b = get(f'{base}/Export/{n}_facial.fbx'); open(f, 'wb').write(b); subprocess.run([conv, '-b', '-i', f, '-o', f'{d}/{n}.glb'], check=True, capture_output=True); json.dump(_shape_names(b), open(f'{d}/shapes.json', 'w'))
            for x in sorted(set(re.findall(rb'[A-Za-z0-9]+_(?:body|head|helmet)_(?:color|normal|specular)\.tga', b))):
                x = x.decode(); p = f'{t}/{x}'; open(p, 'wb').write(get(f'{base}/Textures/{x}')); im = Image.open(p).convert('RGB'); y = x.split('_', 1)[1][:-4]; im.save(f'{d}/{y}.png') if 'normal' in y else im.save(f'{d}/{y}.jpg', quality=96)
        return {f'assets/models/rocketbox/{n}': dict(source=f'https://github.com/microsoft/Microsoft-Rocketbox/tree/master/Assets/Avatars/{AVATARS[n]}/{n}', license='MIT', author='Microsoft (Rocketbox avatar library)')}
    run([lambda n=n: one(n) for n in names])
def _shape_names(b):
    """Ordered blend-shape channel names of a binary FBX (the converter drops them)."""
    import struct; big = struct.unpack('<I', b[23:27])[0] >= 7500
    def node(o):
        end, n, pl = struct.unpack('<QQQ' if big else '<III', b[o:o + (24 if big else 12)]); o += 24 if big else 12; ln = b[o]; name = b[o + 1:o + 1 + ln].decode(); o += 1 + ln
        if end == 0: return None, o
        pr = []; q = o; o += pl; ch = []
        for _ in range(n):
            t = chr(b[q]); q += 1
            if t in 'YCIFDL': f = '<' + {'Y': 'h', 'C': 'b', 'I': 'i', 'F': 'f', 'D': 'd', 'L': 'q'}[t]; k = struct.calcsize(f); pr.append(struct.unpack(f, b[q:q + k])[0]); q += k
            elif t in 'SR': k = struct.unpack('<I', b[q:q + 4])[0]; pr.append(b[q + 4:q + 4 + k]); q += 4 + k
            else: a, e, c = struct.unpack('<III', b[q:q + 12]); pr.append(None); q += 12 + (c if e else a * {'f': 4, 'd': 8, 'l': 8, 'i': 4, 'b': 1}[t])
        while o < end:
            c, o = node(o)
            if c is None: break
            ch.append(c)
        return (name, pr, ch), end
    o = 27; r = {}
    while o < len(b) - 200:
        n, o = node(o)
        if n is None: break
        r[n[0]] = n
    D = [n[1] for n in r['Objects'][2] if n[0] == 'Deformer']; root = next(p[0] for p in D if p[2] == b'BlendShape'); ch = {p[0]: p[1].split(b'\0')[0].decode().split('.')[-1] for p in D if p[2] == b'BlendShapeChannel'}
    return [ch[c[1][1]] for c in r['Connections'][2] if c[1][2] == root and c[1][1] in ch]

@functools.lru_cache(None)
def avatar(n):
    p = f'{RB}/{n}/{n}.glb'
    if not os.path.exists(p): raise FileNotFoundError(f'{p}: run  python -m src.characters.human fetch')
    return gltf.load(p)
@functools.lru_cache(2)
def tex(n, k, size=2048):
    """Avatar texture 0-1 float32, already flipped so that row 0 is v=0 (Mitsuba samples row 0 at v=0, our UVs are v-up)."""
    import cv2; f = f'{RB}/{n}/{k}'; f += '.png' if os.path.exists(f + '.png') else '.jpg'; x = cv2.imread(f)[::-1, :, ::-1]
    if x.shape[0] != size: x = cv2.resize(np.ascontiguousarray(x), (size, size), interpolation=cv2.INTER_AREA if x.shape[0] > size else cv2.INTER_CUBIC)
    return np.ascontiguousarray(x, np.float32) / 255
def cached(key, fn):
    """npz cache in shared memory; fn() -> dict of arrays."""
    os.makedirs(CACHE, exist_ok=True); p = f'{CACHE}/{key}.npz'
    if os.path.exists(p):
        try:
            with np.load(p, allow_pickle=False) as z: return {k: z[k] for k in z.files}
        except Exception: pass
    d = {k: np.asarray(v) for k, v in fn().items()}; t = f'{p}.{os.getpid()}.npz'; np.savez(t, **d); os.replace(t, p); return d
def ver(*a): return hashlib.md5(repr(a).encode()).hexdigest()[:10]

# ------------------------------------------------------------------ Loop subdivision with separate UV topology
def _edges(F, n):
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), 1); k = e[:, 0] * n + e[:, 1]; u, i, inv, c = np.unique(k, return_index=True, return_inverse=True, return_counts=True); return e[i], inv.reshape(-1, 3), c
def _split(F, inv, n):
    a, b, c = F.T; ab, bc, ca = (n + inv).T; return np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3)
def loop_matrix(F, n):
    """One Loop step: sparse S (n' x n) and new faces."""
    E, inv, cnt = _edges(F, n); ne = len(E); bd = cnt == 1; ii = np.arange(ne); opp = F[:, [2, 0, 1]].reshape(-1); eo = inv.reshape(-1); m = ~bd[eo]
    r = [ii, ii, eo[m]]; c = [E[:, 0], E[:, 1], opp[m]]; w = [np.where(bd, .5, .375), np.where(bd, .5, .375), np.full(m.sum(), .125) * 2 / np.maximum(cnt[eo[m]], 2)]
    A = sp.csr_matrix((np.ones(ne * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A.data[:] = 1; k = np.maximum(np.asarray(A.sum(1)).ravel(), 1); Eb = E[bd]; isb = np.zeros(n, bool); isb[Eb.ravel()] = True
    be = np.where(k == 3, 3 / 16, 3 / (8 * k)); rows = np.repeat(np.arange(n), np.diff(A.indptr)); mi = ~isb[rows]
    vr = [np.arange(n), rows[mi], Eb[:, 0], Eb[:, 1]]; vc = [np.arange(n), A.indices[mi], Eb[:, 1], Eb[:, 0]]; vw = [np.where(isb, .75, 1 - k * be), be[rows[mi]], np.full(len(Eb), .125), np.full(len(Eb), .125)]
    S = sp.csr_matrix((np.concatenate(vw + w), (np.concatenate(vr + [n + x for x in r]), np.concatenate(vc + c))), (n + ne, n)); s = np.asarray(S.sum(1)).ravel(); return sp.diags(1 / s) @ S, _split(F, inv, n)
def lin_matrix(F, n):
    E, inv, _ = _edges(F, n); ne = len(E); S = sp.vstack([sp.identity(n, format='csr'), sp.csr_matrix((np.full(2 * ne, .5), (np.r_[np.arange(ne), np.arange(ne)], np.r_[E[:, 0], E[:, 1]])), (ne, n))]).tocsr(); return S, _split(F, inv, n)
def vnormals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); f = F.ravel(); return norm(np.stack([np.bincount(f, np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1))

# ------------------------------------------------------------------ skinning
@nb.njit(parallel=True, cache=True, fastmath=True)
def _dqs(V, W, J, Q, D):
    """Dual-quaternion skinning (keeps volume at elbows/knees). W,J (n,k); Q,D (b,4) wxyz real/dual."""
    o = np.empty_like(V)
    for i in nb.prange(len(V)):
        a = np.zeros(4); b = np.zeros(4); q0 = Q[J[i, 0]]
        for k in range(J.shape[1]):
            w = W[i, k]
            if w <= 0: continue
            q = Q[J[i, k]]; d = D[J[i, k]]
            if q[0]*q0[0] + q[1]*q0[1] + q[2]*q0[2] + q[3]*q0[3] < 0: w = -w
            for c in range(4): a[c] += w * q[c]; b[c] += w * d[c]
        l = 1 / np.sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]); a *= l; b *= l
        w, x, y, z = a; p = V[i]; cx = y*p[2] - z*p[1] + w*p[0]; cy = z*p[0] - x*p[2] + w*p[1]; cz = x*p[1] - y*p[0] + w*p[2]
        o[i, 0] = p[0] + 2*(y*cz - z*cy) + 2*(w*b[1] - b[0]*x + y*b[3] - z*b[2]); o[i, 1] = p[1] + 2*(z*cx - x*cz) + 2*(w*b[2] - b[0]*y + z*b[1] - x*b[3]); o[i, 2] = p[2] + 2*(x*cy - y*cx) + 2*(w*b[3] - b[0]*z + x*b[2] - y*b[1])
    return o
def _todq(M):
    from scipy.spatial.transform import Rotation as Ro
    q = Ro.from_matrix(M[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]; t = M[:, :3, 3]; w, x, y, z = q.T; a, b, c = t.T
    return q, .5 * np.stack([-a*x - b*y - c*z, a*w + b*z - c*y, -a*z + b*w + c*x, a*y - b*x + c*w], 1)
def skin_points(V, W, J, X, lbs=0.):
    """X (bones,4,4) rest->posed. lbs blends towards linear skinning."""
    q, d = _todq(X); o = _dqs(np.ascontiguousarray(V, np.float64), np.ascontiguousarray(W, np.float64), np.ascontiguousarray(J, np.int64), q, d)
    if lbs > 0: o = o * (1 - lbs) + np.einsum('nk,nkij,nj->ni', W, X[J][:, :, :3], np.c_[V, np.ones(len(V))]) * lbs
    return o

EXTRA = ('L ForeTwist', 'R ForeTwist', 'L Elbow', 'R Elbow', 'L Knee', 'R Knee', 'L Shoulder', 'R Shoulder')
@functools.lru_cache(None)
def skeleton():
    """names, parents, rest world matrices (shared by every avatar). Extra helper bones are appended."""
    m = avatar('Fire_Male_01'); sk = m.j['skins'][0]; ids = [i for i in sk['joints']]; nm = [m.nodes[i]['name'].replace('Bip01 ', '') for i in ids]; pos = {i: k for k, i in enumerate(ids)}
    R = [m.world(i) for i in ids]; P = [pos.get(m.par.get(i, -1), -1) for i in ids]
    for sd in 'LR': P[nm.index(f'{sd} Clavicle')] = nm.index('Spine2')   # Biped hangs the clavicles on the neck; aiming the head must not drag the arms
    for e in EXTRA: b = {'ForeTwist': 'Forearm', 'Elbow': 'Forearm', 'Knee': 'Calf', 'Shoulder': 'UpperArm'}[e[2:]]; k = nm.index(f'{e[0]} {b}'); nm.append(e); P.append(k); R.append(R[k])
    R = np.stack(R); R[:, :3, :3] = [np.linalg.qr(r)[0] * np.sign(np.diag(np.linalg.qr(r)[1])) for r in R[:, :3, :3]]; return tuple(nm), np.array(P), R
def bone(n): return skeleton()[0].index(n)
def rest(n): return skeleton()[2][bone(n)]
def restp(n): return rest(n)[:3, 3].copy()

class Skin:
    """Skinned surface: V (geometry verts), F (faces on V), W/J top-6 weights, UV + Fu (faces on UV) + gm (uv vert -> geometry vert), shapes."""
    def __init__(s, **k): s.__dict__.update(k)
    N = property(lambda s: vnormals(s.V, s.F))
    def subset(s, keep):
        """Keep faces where keep (bool per face)."""
        F, Fu = s.F[keep], s.Fu[keep]; a, F = np.unique(F, return_inverse=True); b, Fu = np.unique(Fu, return_inverse=True); inv = np.full(len(s.V), -1); inv[a] = np.arange(len(a))
        return Skin(V=s.V[a], F=F.reshape(-1, 3), W=s.W[a], J=s.J[a], UV=s.UV[b], Fu=Fu.reshape(-1, 3), gm=inv[s.gm[b]], sh={k: v[a] for k, v in s.sh.items()})
    def with_(s, **k): d = dict(s.__dict__); d.update(k); return Skin(**d)
    def shaped(s, morph=None):
        V = s.V
        for k, w in (morph or {}).items():
            if w and k in s.sh: V = V + w * s.sh[k]
        return V
    def pose(s, rig=None, morph=None, lbs=0., offset=None):
        V = s.shaped(morph)
        if offset is not None: V = V + vnormals(V, s.F) * offset[:, None]
        if rig is not None: V = skin_points(V, s.W, s.J, rig.X(), lbs)
        return g.Mesh(V[s.gm], s.Fu, vnormals(V, s.F)[s.gm], s.UV)
    def bweight(s, *names):
        """Per-vertex total weight of the named bones."""
        ids = [bone(n) for n in names]; return (s.W * np.isin(s.J, ids)).sum(1)
def _pack(W, k=6):
    J = np.argsort(-W, 1)[:, :k]; w = np.take_along_axis(W, J, 1); return w / np.maximum(w.sum(1, keepdims=True), 1e-9), J
def _segt(P, a, b): d = b - a; return (P - a) @ d / (d @ d)
def _helpers(V, W):
    """Move forearm weight progressively to the twist bone (hand roll spreads along the forearm)."""
    for sd in 'LR':
        f, t = bone(f'{sd} Forearm'), bone(f'{sd} ForeTwist'); x = np.clip((_segt(V, restp(f'{sd} Forearm'), restp(f'{sd} Hand')) - .08) / .86, 0, 1); W[:, t] = W[:, f] * x; W[:, f] *= 1 - x
    return W
def load_skin(av, part, level=2, shapes=(), interp=.85):
    """Rocketbox part ('body'|'head'|'helmet') -> Skin, Loop-subdivided `level` times, blend shapes by name."""
    def make():
        m = avatar(av); nm = skeleton()[0]; names = json.load(open(f'{RB}/{av}/shapes.json')); p = next((i, q) for i, _, mn, q in m.prims() if mn.endswith('_' + part)); i, p = p; at = p['attributes']; A = m.world(i)[:3, :3]; t0 = m.world(i)[:3, 3]
        sk = m.j['skins'][m.nodes[i]['skin']]; jn = [bone(m.nodes[q]['name'].replace('Bip01 ', '')) for q in sk['joints']]; B = np.stack([m.world(q) for q in sk['joints']]) @ m.acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        V = m.acc(at['POSITION']).astype(float); w = m.acc(at['WEIGHTS_0']).astype(float); j = m.acc(at['JOINTS_0']).astype(int); w /= w.sum(1, keepdims=True); X = np.einsum('ni,nijk->njk', w, B[j]); V = np.einsum('nij,nj->ni', X[:, :3, :3], V) + X[:, :3, 3]
        W = np.zeros((len(V), len(nm))); np.add.at(W, (np.arange(len(V))[:, None], np.array(jn)[j]), w); UV = m.acc(at['TEXCOORD_0']).astype(float) * [1, -1] + [0, 1]; F = m.acc(p['indices']).reshape(-1, 3).astype(np.int64)
        D = {k: np.einsum('nij,nj->ni', X[:, :3, :3], m.acc(p['targets'][names.index(k)]['POSITION']).astype(float)) for k in shapes}
        k = np.round(V / 2e-5).astype(np.int64); _, idx, gm = np.unique(k, axis=0, return_index=True, return_inverse=True); gm = gm.reshape(-1); Fg = gm[F]; ok = (Fg[:, 0] != Fg[:, 1]) & (Fg[:, 1] != Fg[:, 2]) & (Fg[:, 0] != Fg[:, 2]); F = F[ok]; Fg = Fg[ok]; V = V[idx]; W = W[idx]; D = {a: b[idx] for a, b in D.items()}
        S = sp.identity(len(V), format='csr'); n0 = len(V)
        for _ in range(level):
            E = _edges(F, len(UV))[0]; L, F2 = lin_matrix(F, len(UV)); gmE = None; UV = L @ UV; e, inv, _ = _edges(Fg, S.shape[0]); s1, Fg2 = loop_matrix(Fg, S.shape[0]); ng = S.shape[0]; key = {}; u2 = np.empty(len(UV), np.int64); u2[F2.ravel()] = Fg2.ravel(); F, Fg, S = F2, Fg2, s1 @ S; gm = u2
        if level:
            P = V.copy()
            for _ in range(3): P = P + interp * .9 * (V - (S @ P)[:n0])
            V = S @ P; W = np.clip(S @ W, 0, None); D = {a: S @ b for a, b in D.items()}
        W = _helpers(V, W); w, j = _pack(W); r = dict(V=V, F=Fg, W=w, J=j, UV=UV, Fu=F, gm=gm); r.update({'sh:' + a: b.astype(np.float32) for a, b in D.items()}); return r
    d = cached(f'skin_{av}_{part}_{ver(level, tuple(shapes), interp, 7)}', make); return Skin(**{k: v for k, v in d.items() if ':' not in k}, sh={k[3:]: v for k, v in d.items() if k.startswith('sh:')})

def refine(sk, n=1):
    """Loop-subdivide a posed-ready Skin (weights and UV follow) -> (Skin, per-level operators) ; ops map coarse vertex data to the fine mesh: x_f = ops @ x."""
    V, F, UV, Fu, O = sk.V, sk.F, sk.UV, sk.Fu, sp.identity(len(sk.V), format='csr'); nb_ = len(skeleton()[0]); W = np.zeros((len(V), nb_)); np.add.at(W, (np.arange(len(V))[:, None], sk.J), sk.W)
    for _ in range(n): L, Fu2 = lin_matrix(Fu, len(UV)); UV = L @ UV; S, F2 = loop_matrix(F, len(V)); O = S @ O; V = S @ V; W = S @ W; F, Fu = F2, Fu2
    gm = np.empty(len(UV), np.int64); gm[Fu.ravel()] = F.ravel(); w, j = _pack(np.clip(W, 0, None)); return Skin(V=V, F=F, W=w, J=j, UV=UV, Fu=Fu, gm=gm, sh={}), O
def cloth_folds(sk, rig, axis, lam, slack=None, warp=1.25, seed=0):
    """Pose-dependent folds of a garment. The skinning strain gives, per triangle, how much and in which direction the fabric is squeezed; a phase field whose gradient follows that direction (least squares on the mesh) turns it into
    coherent wrinkles that run across the squeeze, as real cloth buckles. axis (n,3): rest direction used to orient the field; lam (n,): fold spacing in metres; slack (n,): extra squeeze of loose fabric. -> (height amplitude (n,), phase (n,))"""
    from scipy.sparse.linalg import splu
    V0, F = sk.V, sk.F; n = len(V0); V1 = skin_points(V0, sk.W, sk.J, rig.X()); a, b, c = F.T; u, v = V0[b] - V0[a], V0[c] - V0[a]; N = np.cross(u, v); A2 = np.linalg.norm(N, axis=1); N = N / np.maximum(A2, 1e-12)[:, None]; tx = norm(u); ty = np.cross(N, tx)
    D0 = np.stack([np.stack([(u * tx).sum(1), (v * tx).sum(1)], 1), np.stack([(u * ty).sum(1), (v * ty).sum(1)], 1)], 1); D0i = np.linalg.pinv(D0); E1 = np.stack([V1[b] - V1[a], V1[c] - V1[a]], 2); Fd = E1 @ D0i; w_, e_ = np.linalg.eigh(np.einsum('nij,nik->njk', Fd, Fd)); lmin = np.sqrt(np.clip(w_[:, 0], 1e-4, None)); lmax = np.sqrt(np.clip(w_[:, 1], 1e-4, None)); d2 = e_[:, :, 0]; dr = tx * d2[:, :1] + ty * d2[:, 1:]
    fv = lambda x: (np.bincount(F.ravel(), np.repeat(x * A2, 3), n) / np.maximum(np.bincount(F.ravel(), np.repeat(A2, 3), n), 1e-12)); A = _adj(F, n); s_ = fv(np.clip(1 - lmin, 0, .6) + .35 * np.clip(lmax / np.maximum(lmin, .2) - 1.12, 0, .5))
    ax = norm(axis); T = np.einsum('ni,nj->nij', dr, dr) * np.clip(1 - lmin + .4 * (lmax - 1), .0, 1)[:, None, None] + .035 * np.einsum('ni,nj->nij', norm(ax[F].mean(1)), norm(ax[F].mean(1))); T = np.stack([fv(T[:, i, j]) for i in range(3) for j in range(3)], 1)
    for _ in range(10): T = .4 * T + .6 * (A @ T); s_ = .5 * s_ + .5 * (A @ s_)
    w_, e_ = np.linalg.eigh(T.reshape(-1, 3, 3)); dv = e_[:, :, 2]; dv *= np.sign((dv * ax).sum(1, keepdims=True) + 1e-9); k = 2 * np.pi / np.asarray(lam); q = (dv * k[:, None])[F].mean(1); q -= N * (q * N).sum(1, keepdims=True)
    ge = [np.cross(N, V0[F[:, (i + 2) % 3]] - V0[F[:, (i + 1) % 3]]) / np.maximum(A2, 1e-12)[:, None] for i in range(3)]; rows = np.concatenate([F[:, i] for i in range(3) for j in range(3)]); cols = np.concatenate([F[:, j] for i in range(3) for j in range(3)]); vals = np.concatenate([(ge[i] * ge[j]).sum(1) * A2 / 2 for i in range(3) for j in range(3)])
    L = sp.csc_matrix((vals, (rows, cols)), (n, n)) + sp.identity(n, format='csc') * 1e-7; r = np.bincount(F.T.ravel(), np.concatenate([(ge[i] * q).sum(1) * A2 / 2 for i in range(3)]), n); ph = splu(L).solve(r) + warp * g.fbm(V0, 8.5, 3, seed=31 + seed) * 2
    s_ = np.clip(s_ + (0 if slack is None else slack), 0, .45); amp = np.asarray(lam) * np.sqrt(s_) / np.pi * np.clip(.62 + 1.05 * g.fbm(V0, 7.5, 3, seed=47 + seed), .12, 1.25); return amp, ph
def fold_profile(ph): c = np.abs(np.sin(ph / 2)); return 1.9 * (1 - c ** .85) - .72      # sharp crest, wide valley

def shrinkwrap(sk, target, k, key, passes=40, step=.5):
    """Tailor a garment: pull its surface towards the anatomical `target` skin (same rest pose). k(V) = fraction of the original distance that is kept (1 = untouched). Folds survive."""
    def make():
        from scipy.spatial import cKDTree; i = cKDTree(target.V).query(sk.V)[1]; c = target.V[i]; nn = target.N[i]; q = sk.V - nn * ((sk.V - c) * nn).sum(1, keepdims=True); q = np.where((np.linalg.norm(q - c, axis=1) < .02)[:, None], q, c); D = (q - sk.V) * (1 - np.asarray(k(sk.V)))[:, None]; E = _edges(sk.F, len(sk.V))[0]; n = len(sk.V); A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for _ in range(passes): D = D + step * (A @ D - D)
        return dict(V=sk.V + D)
    return sk.with_(V=cached(f'wrap_{key}', make)['V'])
def merge_skins(ss):
    """Concatenate skins (UV kept, no welding)."""
    o = np.cumsum([0] + [len(s.V) for s in ss]); u = np.cumsum([0] + [len(s.UV) for s in ss]); return Skin(V=np.concatenate([s.V for s in ss]), F=np.concatenate([s.F + a for s, a in zip(ss, o)]), W=np.concatenate([s.W for s in ss]), J=np.concatenate([s.J for s in ss]), UV=np.concatenate([s.UV for s in ss]), Fu=np.concatenate([s.Fu + a for s, a in zip(ss, u)]), gm=np.concatenate([s.gm + a for s, a in zip(ss, o)]), sh={})
def rigid(mesh, *bones, w=None):
    """Hard part in REST-pose coordinates bound rigidly (or by constant mix) to bones -> Skin (keeps its own normals)."""
    n = len(mesh.V); w = np.ones(len(bones)) / len(bones) if w is None else np.asarray(w, float) / np.sum(w); uv = mesh.UV if mesh.UV is not None else None
    return Rigid(mesh if mesh.N is not None else mesh.smooth(35), [bone(b) for b in bones], w)
class Rigid:
    def __init__(s, mesh, J, w): s.mesh, s.J, s.w = mesh, J, w
    def matrix(s, rig):
        X = rig.X()[s.J]
        if len(s.J) == 1: return X[0]
        P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]) + s.mesh.V.mean(0); q = skin_points(P, np.tile(s.w, (3, 1)), np.tile(s.J, (3, 1)), rig.X()); M = np.eye(4); M[:3, 0], M[:3, 1] = q[1] - q[0], q[2] - q[0]; M[:3, 2] = np.cross(M[:3, 0], M[:3, 1]); M[:3, 3] = q[0] - M[:3, :3] @ P[0]; return M
    def pose(s, rig=None, **k): return s.mesh if rig is None else s.mesh.tf(s.matrix(rig))

# ------------------------------------------------------------------ rig
def rot_to(a, b):
    """Shortest rotation taking unit a to unit b (3x3)."""
    a, b = norm(np.asarray(a, float)), norm(np.asarray(b, float)); c = a @ b
    if c < -.99999: x = norm(np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0])); return g.R(x, 180)[:3, :3]
    v = np.cross(a, b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
def basis(x, y):
    """Right-handed frame with X exactly along x and Y as close to y as possible (columns)."""
    x = norm(np.asarray(x, float)); z = norm(np.cross(x, np.asarray(y, float))); return np.stack([x, np.cross(z, x), z], 1)
FINGERS = ('Finger0', 'Finger1', 'Finger2', 'Finger3', 'Finger4')
class Rig:
    """World matrices per bone. Every setter moves the bone's descendants with it. Angles in degrees, positions in metres."""
    def __init__(s, root=None):
        s.names, s.par, s.R = skeleton(); s.L = np.stack([np.linalg.inv(s.R[p]) @ s.R[i] if p >= 0 else s.R[i] for i, p in enumerate(s.par)]); s.W = s.R.copy(); s.idx = {n: i for i, n in enumerate(s.names)}; s.root = np.eye(4) if root is None else np.asarray(root, float); s.ch = {i: [k for k, p in enumerate(s.par) if p == i] for i in range(len(s.par))}; s.eyes = (0., 0.)
    def __getitem__(s, n): return s.W[s.idx[n]]
    def p(s, n): return s.W[s.idx[n]][:3, 3].copy()
    def _fk(s, i):
        for c in s.ch[i]: s.W[c] = s.W[i] @ s.L[c]; s._fk(c)
    def set(s, n, M): i = s.idx[n]; s.W[i] = M; s.L[i] = np.linalg.inv(s.W[s.par[i]]) @ M if s.par[i] >= 0 else M; s._fk(i); return s
    def set_rot(s, n, R3): M = s[n].copy(); M[:3, :3] = R3; return s.set(n, M)
    def turn(s, n, axis, deg):
        """Rotate bone about its own joint by `deg` around a WORLD axis ('x','y','z' or vector)."""
        return s.set_rot(n, g.R(axis, deg)[:3, :3] @ s[n][:3, :3]) if deg else s
    def turn_local(s, n, axis, deg): return s.set_rot(n, s[n][:3, :3] @ g.R(axis, deg)[:3, :3]) if deg else s
    def root_to(s, hip, yaw=0., pitch=0., roll=0.):
        """Place the pelvis: hip = midpoint of the hip joints. pitch>0 leans forward."""
        M = np.eye(4); M[:3, :3] = (g.R('y', yaw) @ g.R('x', pitch) @ g.R('z', roll))[:3, :3] @ s.R[s.idx['Pelvis']][:3, :3]; M[:3, 3] = hip; return s.set('Pelvis', M)
    def fwd(s): return s['Pelvis'][:3, :3] @ s.R[s.idx['Pelvis']][:3, :3].T
    def spine(s, lean=0., side=0., twist=0.):
        """Spread lean (forward), side bend (to the left) and twist (to the left) over the three spine joints."""
        F = s.fwd()
        for n, w in (('Spine', .28), ('Spine1', .36), ('Spine2', .36)): s.turn(n, F[:, 0], lean * w); s.turn(n, F[:, 2], -side * w); s.turn(n, F[:, 1], twist * w)
        return s
    def head(s, yaw=0., pitch=0., roll=0., neck=.45, world=True):
        """Head orientation: world=True -> absolute relative to the pelvis yaw (pitch>0 looks down, yaw>0 to the character's left); neck takes its share."""
        for n, w in (('Neck', neck), ('Head', 1.)):
            R0 = s.R[s.idx[n]][:3, :3]; cur = s[n][:3, :3] @ R0.T
            f = s.fwd()[:, 2]; y0 = np.degrees(np.arctan2(f[0], f[2])); tgt = (g.R('y', y0 + yaw) @ g.R('x', pitch) @ g.R('z', roll))[:3, :3] if world else cur @ (g.R('y', yaw) @ g.R('x', pitch) @ g.R('z', roll))[:3, :3]
            from scipy.spatial.transform import Rotation as Ro; d = Ro.from_matrix(tgt @ cur.T).as_rotvec() * w; s.set_rot(n, Ro.from_rotvec(d).as_matrix() @ s[n][:3, :3])
        return s
    def head_frame(s):
        """4x4 of the head: origin at the Head joint, axes = character axes (x left, y up, z forward)."""
        M = s['Head'] @ np.linalg.inv(s.R[s.idx['Head']]); M = M.copy(); M[:3, 3] = s.p('Head'); return M
    def chest_frame(s): M = (s['Spine2'] @ np.linalg.inv(s.R[s.idx['Spine2']])).copy(); M[:3, 3] = s.p('Spine2'); return M
    def look(s, yaw=0., pitch=0.):
        """Eyeball aim relative to the head."""
        s.eyes = (yaw, pitch); H = s.head_frame()[:3, :3]
        for n in ('LEye', 'REye'): s.turn(n, H[:, 1], yaw); s.turn(n, H[:, 0], pitch)
        return s
    def look_at(s, target):
        H = s.head_frame()[:3, :3]; e = (s.p('LEye') + s.p('REye')) / 2; d = H.T @ norm(np.asarray(target, float) - e); return s.look(np.degrees(np.arctan2(d[0], d[2])), -np.degrees(np.arcsin(d[1])))
    def _ik(s, a, b, c, target, pole, nat):
        """Two-bone IK. nat = rest direction in which the lower bone naturally flexes."""
        A = s.p(a); l1 = np.linalg.norm(s.L[s.idx[b]][:3, 3]); l2 = np.linalg.norm(s.L[s.idx[c]][:3, 3]); T = np.asarray(target, float); d = T - A; D = np.linalg.norm(d); dn = d / max(D, 1e-9); D = np.clip(D, abs(l1 - l2) + 1e-3, l1 + l2 - 2e-4)
        ca = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); po = np.asarray(pole, float) - A; po = norm(po - dn * (po @ dn)); E = A + l1 * (dn * ca + po * np.sqrt(max(0, 1 - ca * ca))); C = A + dn * D
        Ra, Rb = s.R[s.idx[a]], s.R[s.idx[b]]; u0 = norm(Rb[:3, 3] - Ra[:3, 3]); v0 = norm(s.R[s.idx[c]][:3, 3] - Rb[:3, 3]); n0 = np.asarray(nat, float); u, v = norm(E - A), norm(C - E); bend = norm(np.cross(u, v)) if np.linalg.norm(np.cross(u, v)) > 1e-4 else norm(np.cross(u, -po))
        h0a = norm(np.cross(u0, n0)); h0b = norm(np.cross(v0, n0)); s.set_rot(a, basis(u, np.cross(bend, u)) @ basis(u0, np.cross(h0a, u0)).T @ Ra[:3, :3]); s.set_rot(b, basis(v, np.cross(bend, v)) @ basis(v0, np.cross(h0b, v0)).T @ Rb[:3, :3]); return s
    def arm(s, sd, wrist, pole=None, clav=(0., 0.)):
        """IK: wrist joint to `wrist`, elbow towards `pole` (world point). clav=(raise, forward) degrees of the clavicle."""
        F = s.chest_frame()[:3, :3]; q = 1 if sd == 'L' else -1
        if clav[0]: s.turn(f'{sd} Clavicle', F[:, 2], q * clav[0])
        if clav[1]: s.turn(f'{sd} Clavicle', F[:, 1], -q * clav[1])
        if pole is None: pole = s.p(f'{sd} UpperArm') + F @ np.array([q * .35, -.6, -.35])
        r0 = s.R[s.idx[f'{sd} Hand']][:3, :3]; return s._ik(f'{sd} UpperArm', f'{sd} Forearm', f'{sd} Hand', wrist, pole, [0, .25, 1])
    def leg(s, sd, ankle, pole=None):
        F = s.fwd(); q = 1 if sd == 'L' else -1
        if pole is None: pole = s.p(f'{sd} Thigh') + F @ np.array([q * .25, 0, 1.])
        return s._ik(f'{sd} Thigh', f'{sd} Calf', f'{sd} Foot', ankle, pole, [0, 0, -1])
    def foot(s, sd, fwd=(0, 0, 1), up=(0, 1, 0), toe=0.):
        """Orient the foot: fwd = heel->toe direction on the sole plane, up = sole normal. toe>0 bends toes up."""
        R0 = s.R[s.idx[f'{sd} Foot']][:3, :3]; q = 1 if sd == 'L' else -1; f0 = norm(np.array([q * .246, 0, .969])); B0 = basis(f0, [0, 1, 0]); s.set_rot(f'{sd} Foot', basis(fwd - np.asarray(up, float) * (np.asarray(fwd, float) @ np.asarray(up, float)), up) @ B0.T @ R0)
        if toe: s.turn(f'{sd} Toe0', np.cross(up, fwd), -toe)
        return s
    def plant(s, sd, pos, yaw=0., lift=0., pole=None, sole=.0, roll=0.):
        """Foot flat on the ground at pos (point under the ankle, y = ground). lift = heel raise in degrees (toes stay on the ground)."""
        f = g.R('y', yaw)[:3, :3] @ np.array([0, 0, 1.]); pos = np.asarray(pos, float); ank = s.R[s.idx[f'{sd} Foot']][1, 3]; ball = pos + f * .13; Rl = g.R(np.cross([0, 1, 0], f), lift)[:3, :3]; a = ball + Rl @ (np.array([0, ank + sole, 0]) - f * .13); s.leg(sd, a, pole); return s.foot(sd, Rl @ f, Rl @ np.array([0, 1, 0.]), toe=0. if not lift else lift)
    # --- hands
    def hand_frame(s, sd):
        """Rest hand frame columns: d (wrist->middle knuckle), k (towards the thumb/index side), n (out of the BACK of the hand)."""
        q = lambda n: s.R[s.idx[f'{sd} {n}']][:3, 3]; d = norm(q('Finger2') - q('Hand')); k = q('Finger1') - q('Finger4'); k = norm(k - d * (k @ d)); n = np.cross(k, d) if sd == 'L' else np.cross(d, k); return np.stack([d, k, n], 1)
    def hand(s, sd, d, back, roll0=0.):
        """World orientation of the hand: d = wrist->knuckles, back = out of the back of the hand. roll0: the forearm roll is taken within +-180 degrees of it (set it when a pose sits near the wrap, or the sleeve jumps)."""
        d = norm(np.asarray(d, float)); b = np.asarray(back, float); b = norm(b - d * (b @ d)); k = np.cross(d, b) if sd == 'L' else np.cross(b, d); B0 = s.hand_frame(sd); s.set_rot(f'{sd} Hand', np.stack([d, k, b], 1) @ B0.T @ s.R[s.idx[f'{sd} Hand']][:3, :3]); s._twist(sd, roll0); return s
    def _twist(s, sd, roll0=0.):
        """Half-way roll of the forearm helper towards the hand."""
        from scipy.spatial.transform import Rotation as Ro
        f, h = f'{sd} Forearm', f'{sd} Hand'; ax = norm(s.p(h) - s.p(f)); rel = (s[h][:3, :3] @ s.R[s.idx[h]][:3, :3].T) @ (s[f][:3, :3] @ s.R[s.idx[f]][:3, :3].T).T; q = Ro.from_matrix(rel).as_quat(); tw = 2 * np.degrees(np.arctan2(q[:3] @ ax, q[3])); tw = (tw - roll0 + 180) % 360 - 180 + roll0; i = s.idx[f'{sd} ForeTwist']; M = s.W[s.idx[f]].copy(); M[:3, :3] = g.R(ax, tw * .85)[:3, :3] @ M[:3, :3]; s.W[i] = M; s.L[i] = np.linalg.inv(s.W[s.par[i]]) @ M
    def flex_axis(s, sd): H = s[f'{sd} Hand'][:3, :3] @ s.R[s.idx[f'{sd} Hand']][:3, :3].T @ s.hand_frame(sd); return H[:, 1] * (-1 if sd == 'L' else 1)
    def fingers(s, sd, curl=(20, 15, 18, 22, 26), spread=0., thumb=None, adduct=0.):
        """Relaxed/explicit hand. curl = flexion in degrees per finger (thumb, index, middle, ring, pinky), spread over the joints 0.8/1.1/0.7."""
        ax = s.flex_axis(sd); H = s[f'{sd} Hand'][:3, :3] @ s.R[s.idx[f'{sd} Hand']][:3, :3].T @ s.hand_frame(sd); q = 1 if sd == 'L' else -1
        for i in range(1, 5):
            c = curl[i]; c = (c * .8, c * 1.1, c * .7) if np.isscalar(c) else c
            if spread: s.turn(f'{sd} Finger{i}', H[:, 2], q * spread * (2.3 - i))
            for j, a in zip(('', '1', '2'), c): s.turn(f'{sd} Finger{i}{j}', ax, a)
        if adduct: s.turn(f'{sd} Finger0', H[:, 2], q * adduct)   # thumb towards the index finger
        t = curl[0] if thumb is None else thumb; t = (t * .35, t * .7, t * .8) if np.isscalar(t) else t
        for j, a in zip(('', '1', '2'), t): s.turn(f'{sd} Finger0{j}', norm(H[:, 2] * -q * .75 + ax * .65), a)
        return s
    def grip(s, sd, center, axis, r=.017, d=(0, -.35, 1), pad=.0135, palm=.031, along=.083, pole=None, clav=(0, 0), thumb=True, reach=None):
        """Close the hand around a cylinder: `center` on its axis under the middle knuckle, `axis` direction, radius r. d = preferred wrist->knuckle direction.
        The arm is solved so that the palm touches the cylinder and every phalanx is rotated until it touches the surface (pad = half finger thickness)."""
        c = np.asarray(center, float); a = norm(np.asarray(axis, float)); d = np.asarray(d, float); d = norm(d - a * (d @ a)); out = np.array([1., 0, 0]) if sd == 'L' else np.array([-1., 0, 0]); lat = a if a @ out > 0 else -a   # little-finger side points outwards
        k = -lat; back = np.cross(k, d) if sd == 'L' else np.cross(d, k); wr = c + back * (r + palm) - d * along; s.arm(sd, wr, pole, clav); s.hand(sd, d, back); ax = s.flex_axis(sd)
        for i in range(1, 5): s._wrap(sd, i, c, a, r + pad * (1.02 if i < 4 else .9), ax, (88, 105, 75))
        if thumb:
            H = np.stack([d, k, back], 1); q = 1 if sd == 'L' else -1; best = None; base = {n: s[n].copy() for n in (f'{sd} Finger0', f'{sd} Finger01', f'{sd} Finger02')}; L0 = {n: s.L[s.idx[n]].copy() for n in base}
            for ab in range(-10, 60, 7):
                for fl in range(-20, 60, 8):
                    s.L[[s.idx[n] for n in base]] = list(L0.values()); s.set(f'{sd} Finger0', base[f'{sd} Finger0']); s.turn(f'{sd} Finger0', d, -q * ab if sd == 'L' else ab); s.turn(f'{sd} Finger0', ax, fl)
                    p1, p2 = s.p(f'{sd} Finger01'), s.p(f'{sd} Finger02'); tip = p2 + (p2 - p1) * .8; ds = [_axd(p, c, a) - (r + .015) for p in (p1, p2, tip)]; e = abs(ds[0]) * .5 + abs(ds[1]) + abs(ds[2]) + 20 * max(0, -min(ds)) + .1 * abs((tip - c) @ a - k @ a * .045) + .1 * max(0, (tip - c) @ back)
                    if best is None or e < best[0]: best = (e, ab, fl)
            s.L[[s.idx[n] for n in base]] = list(L0.values()); s.set(f'{sd} Finger0', base[f'{sd} Finger0']); s.turn(f'{sd} Finger0', d, -q * best[1] if sd == 'L' else best[1]); s.turn(f'{sd} Finger0', ax, best[2])
            for j in ('1', '2'): s._wrapj(sd, f'Finger0{j}', c, a, r + .0145, norm(np.cross(s.p(f'{sd} Finger02') - s.p(f'{sd} Finger01'), c - s.p(f'{sd} Finger01'))), 60)
        return s
    def clasp(s, sd, sdf, wrist, d, back, pole=None, clav=(0, 0), pad=.0090, thumb=None, mx=(80, 100, 70), start=(0, 0, 0)):
        """Hold any solid given as a signed distance function sdf(P): arm to `wrist`, hand orientation d/back, then every finger joint flexes until its phalanx rests on the surface (pad = half finger thickness).
        thumb = point the thumb tip should press on (it is searched over abduction/roll/flexion and never enters the solid)."""
        s.arm(sd, wrist, pole, clav); s.hand(sd, d, back); ax = s.flex_axis(sd); HF = s[f'{sd} Hand'][:3, :3] @ s.R[s.idx[f'{sd} Hand']][:3, :3].T @ s.hand_frame(sd); u = np.linspace(.15, 1, 6)[:, None]
        for i in range(1, 5):
            pd = pad if i < 4 else pad * .9
            for j, m, a0 in zip(('', '1', '2'), mx, start):
                n = f'{sd} Finger{i}{j}'; p = s.p(n); q = p + (s._tip(n) - p) * u; an = a0
                while an < m and sdf(p + (q - p) @ g.R(ax, an)[:3, :3].T).min() > pd: an += 1.
                s.turn(n, ax, an)
        if thumb is not None:
            import itertools; nm = [f'{sd} Finger0{j}' for j in ('', '1', '2')]; base = [s[n].copy() for n in nm]; o0 = base[0][:3, 3]; offs = [np.linalg.inv(base[i])[:3] @ base[i + 1][:, 3] for i in range(2)]; e2 = base[2][:3, :3].T @ (norm(base[2][:3, 3] - base[1][:3, 3]) * .027); fa0 = norm(-HF[:, 2] * (.75 if sd == 'L' else -.75) + ax * .65); best = (1e9, None); w = np.linspace(0, 1, 6)[1:, None]
            for a in itertools.product(range(-48, 56, 8), range(-60, 68, 8), range(0, 50, 10), range(0, 60, 12)):
                R0 = g.R(HF[:, 0], a[1])[:3, :3] @ g.R(HF[:, 2], a[0])[:3, :3]; p1 = o0 + R0 @ base[0][:3, :3] @ offs[0]; fa = R0 @ fa0; R1 = g.R(fa, a[2])[:3, :3] @ R0; p2 = p1 + R1 @ base[1][:3, :3] @ offs[1]; tp = p2 + g.R(fa, a[2] + a[3])[:3, :3] @ R0 @ base[2][:3, :3] @ e2; dd = sdf(np.r_[o0 + (p1 - o0) * w, p1 + (p2 - p1) * w, p2 + (tp - p2) * w]); pd = np.repeat([.0135, .0110, .0092], 5); e = 80 * np.maximum(0, pd - dd).sum() + 8 * abs(dd[-1] - .0088) + np.linalg.norm(tp - thumb) + .00004 * np.abs(a).sum()
                if e < best[0]: best = (e, a)
            a = best[1]; R0 = g.R(HF[:, 0], a[1])[:3, :3] @ g.R(HF[:, 2], a[0])[:3, :3]; s.set_rot(nm[0], R0 @ base[0][:3, :3]); fa = R0 @ fa0; s.turn(nm[1], fa, a[2]); s.turn(nm[2], fa, a[3])
        return s
    def _tip(s, n):
        """End of the last phalanx (rest length estimated from the previous one)."""
        i = s.idx[n]
        if s.ch[i]: return s.W[s.ch[i][0]][:3, 3]
        return s.W[i][:3, 3] + norm(s.W[i][:3, 0]) * .024
    def _wrapj(s, sd, f, c, a, R, ax, mx):
        n = f'{sd} {f}'; p = s.p(n); t = s._tip(n); u = np.linspace(.35, 1, 5)[:, None]; best = (9, 0)
        for an in np.arange(0, mx + 1, 1.5):
            q = p + (g.R(ax, an)[:3, :3] @ (t - p)) * u; dd = _axd(q, c, a) - R; e = np.abs(dd.min()) + (0 if dd.min() > -.0008 else .002)
            if e < best[0] - 1e-5: best = (e, an)
            if dd.min() < -.001 and an > 6: break
        s.turn(n, ax, best[1])
    def _wrap(s, sd, i, c, a, R, ax, mx):
        for j, m in zip(('', '1', '2'), mx): s._wrapj(sd, f'Finger{i}{j}', c, a, R, ax, m)
    def _aux(s):
        """Helper bones with half rotations (rigid armour over joints)."""
        for sd in 'LR':
            for e, up, lo in (('Elbow', 'UpperArm', 'Forearm'), ('Knee', 'Thigh', 'Calf')):
                from scipy.spatial.transform import Rotation as Ro
                i, u, l = s.idx[f'{sd} {e}'], s.idx[f'{sd} {up}'], s.idx[f'{sd} {lo}']; A = s.W[u][:3, :3] @ s.R[u][:3, :3].T; B = s.W[l][:3, :3] @ s.R[l][:3, :3].T; M = s.W[l].copy(); M[:3, :3] = Ro.from_rotvec(Ro.from_matrix(B @ A.T).as_rotvec() * .5).as_matrix() @ A @ s.R[l][:3, :3]; s.W[i] = M
            i, u, l = s.idx[f'{sd} Shoulder'], s.idx[f'{sd} Clavicle'], s.idx[f'{sd} UpperArm']; A = s.W[u][:3, :3] @ s.R[u][:3, :3].T; B = s.W[l][:3, :3] @ s.R[l][:3, :3].T; M = s.W[l].copy(); M[:3, :3] = Ro.from_rotvec(Ro.from_matrix(B @ A.T).as_rotvec() * .5).as_matrix() @ A @ s.R[l][:3, :3]; s.W[i] = M
    def X(s):
        """(bones,4,4) rest -> posed, including the root transform."""
        s._aux(); return s.root @ s.W @ np.linalg.inv(s.R)
    def bone_tf(s, n): s._aux(); return s.root @ s[n] @ np.linalg.inv(s.R[s.idx[n]])
def _axd(p, c, a): q = np.asarray(p) - c; return np.linalg.norm(q - (q @ a)[..., None] * a, axis=-1)

# ------------------------------------------------------------------ texture painting in rest pose
@nb.njit(cache=True)
def _raster(uv, F, A, n):
    """uv in texels; A (verts,c) attributes -> image (n,n,c) + mask; conservative by half a texel."""
    c = A.shape[1]; o = np.zeros((n, n, c), np.float32); m = np.zeros((n, n), np.uint8)
    for f in range(len(F)):
        i, j, k = F[f]; x0, y0 = uv[i]; x1, y1 = uv[j]; x2, y2 = uv[k]; d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-9: continue
        for y in range(max(0, int(min(y0, y1, y2) - 1)), min(n, int(max(y0, y1, y2) + 2))):
            for x in range(max(0, int(min(x0, x1, x2) - 1)), min(n, int(max(x0, x1, x2) + 2))):
                px, py = x + .5, y + .5; b = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d; q = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d; a = 1 - b - q; mn = min(a, b, q)
                if mn < -.02 and (mn < -.6 or m[y, x]): continue
                for z in range(c): o[y, x, z] = a * A[i, z] + b * A[j, z] + q * A[k, z]
                m[y, x] = 1 if d > 0 else 2
    return o, m
class Atlas:
    """Rest-pose maps of a Skin in UV space, stored for the covered texels only (1-D arrays): P position, N normal, mu metres per texel. Paint with functions of P; img(x) goes back to 2-D."""
    def __init__(s, sk, n=2048):
        import cv2; from scipy.ndimage import distance_transform_edt
        o, m = _raster(sk.UV * n, sk.Fu, np.c_[sk.V, sk.N][sk.gm].astype(np.float64), n); s.n = n; s.sk = sk; ok = m > 0; i = distance_transform_edt(~ok, return_distances=False, return_indices=True).astype(np.int32); s.fill = i[0] * n + i[1]; s.sel = np.flatnonzero(ok.ravel()); s.inv = np.zeros(n * n, np.int32); s.inv[s.sel] = np.arange(len(s.sel)); s.fill = s.inv[s.fill]
        s.P = o[..., :3].reshape(-1, 3)[s.sel].astype(np.float64); s.N = o[..., 3:].reshape(-1, 3)[s.sel]; s.sgn = np.where(m == 2, -1, 1).astype(np.int8).ravel()[s.sel]; Q = s.img(s.P.astype(np.float32)); s.mu = [np.clip(cv2.medianBlur((np.linalg.norm(np.roll(Q, -1, a) - np.roll(Q, 1, a), axis=-1) / 2).astype(np.float32), 5), 2e-4, 4e-3) for a in (1, 0)]
    def img(s, x): return np.asarray(x)[s.fill]                       # texels -> image (nearest-texel padding outside the islands)
    def at(s, im): return im.reshape((-1,) + im.shape[2:])[s.sel]     # image -> texels
    def noise(s, f, o=4, seed=0, ridged=False): return g.fbm(s.P, f, o, seed=seed, ridged=ridged)
    def normal(s, height, base=None, k=1., base_k=1.):
        """Tangent normal map (OpenGL, v-up) from a height field in metres (texels), combined with an existing normal map image."""
        h = s.img(height.astype(np.float32)); gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / s.mu[0]; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 / s.mu[1]; n = np.stack([-gx * k, -gy * k, np.ones_like(gx)], -1); n[..., :2] = np.clip(n[..., :2], -1.6, 1.6)
        if base is not None: b = base * 2 - 1; bz = np.maximum(b[..., 2], .25); n[..., 0] += b[..., 0] / bz * base_k; n[..., 1] += b[..., 1] / bz * base_k
        n[..., 1] *= s.img(s.sgn); n /= np.linalg.norm(n, axis=-1, keepdims=True); return (n * .5 + .5).astype(np.float32)
def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def line(d, w, soft=.0006): """1 inside |d|<w/2, antialiased."""; return 1 - smoothstep(w / 2 - soft, w / 2 + soft, np.abs(d))
@nb.njit(parallel=True, cache=True, fastmath=True)
def _sdp(p, V):
    n = len(V); o = np.empty(len(p))
    for k in nb.prange(len(p)):
        x, y = p[k, 0], p[k, 1]; d = 1e18; ins = False
        for i in range(n):
            ax, ay = V[i, 0], V[i, 1]; j = i + 1 if i + 1 < n else 0; bx, by = V[j, 0], V[j, 1]; ex, ey = bx - ax, by - ay; wx, wy = x - ax, y - ay; l = ex * ex + ey * ey
            t = min(1., max(0., (wx * ex + wy * ey) / l)) if l > 0 else 0.; q = (wx - t * ex) ** 2 + (wy - t * ey) ** 2; d = min(d, q)
            if (ay <= y) != (by <= y) and x < ax + (y - ay) / (by - ay) * ex: ins = not ins
        o[k] = -np.sqrt(d) if ins else np.sqrt(d)
    return o
def sd_poly(p, V, r=0.):
    """Signed distance (negative inside) of 2-D points to polygon V, rounded by r."""
    p = np.asarray(p, float); return _sdp(np.ascontiguousarray(p.reshape(-1, 2)), np.asarray(V, float)).reshape(p.shape[:-1]) - r
def limb_uv(P, a, b, front, r=.05):
    """Cylindrical coordinates about segment a->b: (metres along from a, arc metres from the `front` direction at radius r (positive towards front x axis), radius)."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = norm(b - a); f = np.asarray(front, float); f = norm(f - d * (f @ d)); s_ = np.cross(d, f); q = P - a; u = q @ d; x = q @ f; y = q @ s_; an = np.arctan2(y, x); return u, an * r, np.hypot(x, y)

# ------------------------------------------------------------------ armour plates cut out of the body surface
def _clip(V, F, f, A):
    """Keep f>0; new vertices exactly on f=0. A = attributes to interpolate."""
    s = f[F] > 0; k = s.sum(1); full = F[k == 3]; out = [full]; n = len(V); nv = []; na = []; nf = []; E = {}; T = F[(k == 1) | (k == 2)]; S_ = s[(k == 1) | (k == 2)]
    if len(T) == 0: return V, full, f, A
    lone = np.where(S_.sum(1) == 1, S_.argmax(1), (~S_).argmax(1)); r = np.arange(len(T)); a, b, c = T[r, lone], T[r, (lone + 1) % 3], T[r, (lone + 2) % 3]
    ed = np.concatenate([np.c_[a, b], np.c_[a, c]]); es = np.sort(ed, 1); u, inv = np.unique(es[:, 0] * n + es[:, 1], return_inverse=True); i0, i1 = u // n, u % n; t = (f[i0] / (f[i0] - f[i1]))[:, None]; NV = V[i0] * (1 - t) + V[i1] * t; NA = A[i0] * (1 - t) + A[i1] * t; ab, ac = n + inv[:len(T)], n + inv[len(T):]; one = S_.sum(1) == 1
    out += [np.stack([a, ab, ac], 1)[one], np.stack([ab, b, c], 1)[~one], np.stack([ab, c, ac], 1)[~one]]; return np.r_[V, NV], np.concatenate(out), np.r_[f, np.zeros(len(NV))], np.r_[A, NA]
def _adj(F, n): E = _edges(F, n)[0]; A = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def plate(sk, field, h=.004, bevel=.003, lift=.001, sub=2, bones=None, relief=None, smooth=8, attr=None, mask=None, inset=.004, key=None):
    """Solid armour plate = region of the skin surface where field(P, N, A) > 0 (metres inside the edge), raised by h with a rounded bevel.
    A = per-vertex attributes `attr` (n,k) carried through subdivision; mask (n,) restricts the region. relief(P, f, A) -> extra height (grooves, ribs).
    bones: bind rigidly (constant mix) to these bones, else the plate follows the skin weights. smooth: Laplacian passes on the coarse base (irons out folds)."""
    def make():
        n0 = len(sk.V); at = np.zeros((n0, 1)) if attr is None else np.asarray(attr, float).reshape(n0, -1); mk = np.ones(n0) if mask is None else np.asarray(mask, float); q = sk.with_(V=sk.V); f0 = np.where(mk > .5, field(sk.V, sk.N, at), -1.); keep = (f0[sk.F] > -.045).any(1); ui = np.unique(sk.F[keep]); q = sk.subset(keep); V, F, at, mk = q.V, q.F, at[ui], mk[ui]; nb_ = len(skeleton()[0]); Wd = np.zeros((len(V), nb_)); np.add.at(Wd, (np.arange(len(V))[:, None], q.J), q.W); C = np.c_[Wd, at, mk, V]; B0 = V.copy(); N0 = q.N
        if smooth:
            A = _adj(F, len(V)); E, _, cn = _edges(F, len(V)); fr = np.ones(len(V)); fr[np.unique(E[cn == 1])] = 0
            for _ in range(smooth): V = V + (.65 * fr)[:, None] * (A @ V - V)
        for _ in range(sub): S_, F = loop_matrix(F, len(V)); V = S_ @ V; C = S_ @ C
        N = vnormals(V, F); k = at.shape[1]; ga = lambda C: (C[:, nb_:nb_ + k], C[:, nb_ + k], C[:, nb_ + k + 1:nb_ + k + 4]); a_, m_, B1 = ga(C); f = np.where(m_ > .5, field(B1, N, a_), -1.); out = np.maximum(0, np.percentile(((B1 - V) * N).sum(1)[f > 0], 85)) if smooth and (f > 0).any() else 0.
        V, F, f, C = _clip(V, F, f, np.c_[C, N]); u, inv = np.unique(F, return_inverse=True); V, f, C, F = V[u], f[u], C[u], inv.reshape(-1, 3); a_, m_, B1 = ga(C); N = norm(C[:, -3:]); Wd = C[:, :nb_]
        t = np.clip(f / bevel, 0, 1); hh = lift + out + (h - bevel) + bevel * np.sqrt(1 - (1 - t) ** 2) + (relief(B1, f, a_) if relief else 0); top = V + N * hh[:, None]; e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); n = len(top); kf = e[:, 0] * n + e[:, 1]; bd = e[~np.isin(kf, e[:, 1] * n + e[:, 0])]
        bi, binv = np.unique(bd, return_inverse=True); bd = binv.reshape(-1, 2); lo = V[bi] - N[bi] * inset; F2 = np.concatenate([np.stack([bi[bd[:, 1]], bi[bd[:, 0]], n + bd[:, 0]], 1), np.stack([bi[bd[:, 1]], n + bd[:, 0], n + bd[:, 1]], 1)]); w, j = _pack(np.clip(np.r_[Wd, Wd[bi]], 0, None)); return dict(V=np.r_[top, lo], F=np.r_[F, F2], W=w, J=j, A=np.r_[a_, a_[bi]])
    d = cached(f'plate_{key}', make) if key else make(); n = len(d['V'])
    if bones: b = [bones] if isinstance(bones, str) else list(bones); d['W'] = np.full((n, len(b)), 1 / len(b)); d['J'] = np.tile([bone(x) for x in b], (n, 1))
    return Skin(V=d['V'], F=d['F'], W=d['W'], J=d['J'], UV=None, Fu=d['F'], gm=np.arange(n), sh={}, at=d['A'])
def pose_plate(p, rig=None, uv=.2, angle=38, offset=None, M4=None):
    """Posed plate: creases split at `angle`, box UVs frozen in rest space so textures stick. M4: explicit rigid 4x4 instead of the rig. offset (n,): move along normals (growth)."""
    if not hasattr(p, '_s'):
        from scipy.spatial import cKDTree
        s = g.Mesh(p.V, p.F, None, np.zeros((len(p.V), 2))).smooth(angle); idx = cKDTree(p.V).query(s.V)[1]; ax = np.abs(s.fn()).argmax(1); vi = s.F.reshape(-1); a3 = np.repeat(ax, 3); _, i, inv = np.unique(vi * 3 + a3, return_index=True, return_inverse=True); v = s.V[vi[i]]; a = a3[i]
        p._s = idx[vi[i]], inv.reshape(-1, 3), np.where((a == 0)[:, None], v[:, [2, 1]], np.where((a == 1)[:, None], v[:, [0, 2]], v[:, [0, 1]])) / uv, vi[i], s.F, s.N[vi[i]]
    idx, F, UV, grp, sF, sN = p._s; V = p.V if offset is None else p.V + vnormals(p.V, p.F) * offset[:, None]
    if M4 is not None: return g.Mesh(V[idx], F, sN, UV).tf(M4)
    if rig is None: return g.Mesh(V[idx], F, sN, UV)
    if p.J.shape[1] == 1: return g.Mesh(V[idx], F, sN, UV).tf(rig.X()[p.J[0, 0]])
    X = skin_points(V, p.W, p.J, rig.X())[idx]; fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); f = grp[F].ravel(); k = grp.max() + 1; N = norm(np.stack([np.bincount(f, np.repeat(fn[:, c], 3), k) for c in range(3)], 1)); return g.Mesh(X, F, N[grp], UV)

# ------------------------------------------------------------------ materials with compact (fp16) textures
import mitsuba as mi; from ..rendering import materials as MT
def u8(x, seed=0): x = np.asarray(x, np.float32); return np.clip(x * 255 + np.random.default_rng(seed).random(x.shape, np.float32), 0, 255).astype(np.uint8)   # dithered
def senc(c): c = np.maximum(c, 0); return np.clip(np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055), 0, 1)
def _bt(x, raw):
    """uint8/float image (v-up) or scalar/rgb -> Mitsuba texture dict stored as half floats."""
    if isinstance(x, dict): return x
    if np.ndim(x) == 0: return float(x)
    if np.ndim(x) == 1: return {'type': 'rgb', 'value': [float(v) for v in x]}
    x = np.asarray(x); x = x[..., None] if x.ndim == 2 else x; f = x.astype(np.float32) / 255 if x.dtype == np.uint8 else x.astype(np.float32); f = f if raw else MT.srgb(f).astype(np.float32); return {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(f)).convert(component_format=mi.Struct.Type.Float16), 'raw': True, 'format': 'fp16'}
def tmat(color, rough=.5, metal=0., normal=None, spec=.5, sheen=0., coat=0., coat_gloss=.95, flat=0., alpha=None, twosided=True):
    """Principled Mat from uint8 sRGB colour / linear data maps with a small memory footprint."""
    b = {'type': 'principled', 'base_color': _bt(color, False), 'roughness': _bt(rough, True), 'metallic': _bt(metal, True), 'specular': spec if np.ndim(spec) == 0 else _bt(spec, True)}
    for k, v in (('sheen', sheen), ('clearcoat', coat), ('flatness', flat)):
        if np.ndim(v) or v: b[k] = _bt(v, True)
    if np.ndim(coat) or coat: b['clearcoat_gloss'] = coat_gloss
    if normal is not None: b = {'type': 'normalmap', 'normalmap': _bt(normal, True), 'bsdf': b}
    if twosided: b = {'type': 'twosided', 'bsdf': b}
    if alpha is not None: b = {'type': 'mask', 'opacity': _bt(alpha, True), 'nested': b}
    return MT.Mat(raw=b)
def flesh_mat(col, nrm, rough, spec=.42, nrm_soft=None, bleed=(1.22, .98, .86), coat=0.):
    """Layered skin: half the diffuse is a red-shifted lobe on smoothed normals (light that travelled under the surface), the other half plus all specular uses the sharp pore normals.
    col uint8 sRGB image, nrm uint8 GL normal image, rough uint8 image (all v-up). Combine with sss() after rendering for the full subsurface look."""
    import cv2; c = MT.srgb(col.astype(np.float32) / 255).astype(np.float32); bl = np.asarray(bleed, np.float32); soft = cv2.GaussianBlur(nrm if nrm_soft is None else nrm_soft, (0, 0), 9)[::4, ::4]
    a = {'type': 'normalmap', 'normalmap': _bt(nrm, True), 'bsdf': {'type': 'principled', 'base_color': _bt(np.clip(c * (2 - bl), 0, .98), True), 'roughness': _bt(rough, True), 'specular': min(1., spec * 2), **({'clearcoat': coat, 'clearcoat_gloss': .8} if coat else {})}}
    b = {'type': 'normalmap', 'normalmap': _bt(soft, True), 'bsdf': {'type': 'principled', 'base_color': _bt(np.clip(c * bl, 0, .98), True), 'roughness': .7, 'specular': 0., 'flatness': .55}}; return MT.Mat(raw={'type': 'twosided', 'bsdf': {'type': 'blendbsdf', 'weight': .5, 'a': a, 'b': b}})
@functools.lru_cache(None)
def skin_maps(av='Sports_Male_01', part='head', dark=1., tired=1., tone=(1., 1., 1.), n=2048):
    """Processed skin textures (uint8, v-up): colour (darker hair, tired eyes), pore normals, roughness with oily T-zone; plus the hair mask."""
    def make():
        import cv2; c = MT.srgb(tex(av, f'{part}_color')).astype(np.float32); v, u = np.mgrid[:n, :n].astype(np.float32) / n; lum = cv2.GaussianBlur(c.mean(-1), (0, 0), 1.2); o = lambda x, y, a, b: np.exp(-(((u - x / 2048) * 2048 / a) ** 2 + ((v - 1 + y / 2048) * 2048 / b) ** 2))
        c *= np.asarray(tone, np.float32); gy_ = c.mean(-1, keepdims=True); c = gy_ + (c - gy_) * (.77 if av == 'Sports_Male_01' else .93); r = np.full((n, n), .50, np.float32); hair = np.zeros((n, n), np.float32)
        if part == 'head' and av == 'Sports_Male_01':
            loc = cv2.GaussianBlur(c.mean(-1), (0, 0), 7); yy = 1 - v; pf = np.stack([u, yy], -1); k_ = 1 / 655.; fpoly = [(252, 140), (285, 104), (328, 92), (372, 104), (408, 140), (424, 180), (428, 215), (470, 215), (520, 200), (520, 285), (400, 340), (255, 340), (135, 285), (135, 200), (185, 215), (228, 215), (232, 180)]; inner = sd_poly(pf, np.array(fpoly) * k_, 0.); grain_ = g.fbm(np.c_[u.ravel() * 90, v.ravel() * 90, 0 * u.ravel()], 1., 3, seed=4).reshape(n, n)
            lips = o(1022, 838, 118, 40); scalp = smoothstep(.36, .20, loc) * smoothstep(-.004, .020, inner - .004 * np.exp(-((np.abs(u - .5) - .10) / .03) ** 2) * (v > .75) + .016 * grain_) * smoothstep(.545, .60, v + .02 * grain_); fine = smoothstep(.035, .10, cv2.GaussianBlur(lum, (0, 0), 7) - lum); beard = np.maximum(smoothstep(.0, .5, fine), .8 * smoothstep(.30, .17, loc) * o(1022, 905, 60, 40)) * (v > .50) * (v < .645) * (np.abs(u - .5) < .19) * smoothstep(.55, .25, lips); brow = smoothstep(.02, .10, cv2.GaussianBlur(lum, (0, 0), 12) - lum) * (v > .728) * (v < .775) * (np.abs(np.abs(u - .5) - .075) < .06)
            reg = lambda a, b, sg: cv2.GaussianBlur(np.clip(a, 0, 1).astype(np.float32), (0, 0), sg); vb = smoothstep(.642, .626, v + .55 * np.clip(np.abs(u - .5) - .06, 0, .06) + .004 * grain_) * smoothstep(.44, .52, v) * smoothstep(.215, .17, np.abs(u - .5)) * (1 - smoothstep(.25, .6, o(1026, 828, 122, 46))); rb = reg((np.abs(np.abs(u - .5) - .075) < .064) * (v > .722) * (v < .776), 0, 9) * (1 - smoothstep(.3, .7, o(882, 652, 78, 44) + o(1174, 652, 78, 44)))          # soft regions: beard, brows
            cl = cv2.GaussianBlur(cv2.morphologyEx(c, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))), (0, 0), 9); dk = np.clip(1 - cv2.GaussianBlur(c.mean(-1), (0, 0), 7) / np.maximum(cl.mean(-1), .02), 0, 1); tuft = np.clip(.62 + 1.3 * grain_, .08, 1.); beard, brow = smoothstep(.12, .58, dk) * vb * tuft, smoothstep(.12, .52, dk) * rb * tuft          # hair density = how much darker than the bare skin around it
            k_ = (.72 * vb + .80 * rb)[..., None]; c = c * (1 - k_) + cl * (1 - .10 * (beard + brow)[..., None]) * k_          # most of the photographed (painted) hair goes: real strands replace it, a soft shadow stays
            bare = (1 - np.clip(scalp * 1.5, 0, 1)) * (1 - np.clip(vb + rb, 0, 1)) * (1 - np.clip(o(1026, 828, 150, 70) + o(882, 652, 110, 70) + o(1174, 652, 110, 70) + o(1028, 745, 70, 30), 0, 1)); bl_ = lambda sg: np.stack([cv2.GaussianBlur(c[..., i] * bare, (0, 0), sg) for i in range(3)], -1) / np.maximum(cv2.GaussianBlur(bare.astype(np.float32), (0, 0), sg), .02)[..., None]; c = c * (1 + (np.clip(bl_(110) / np.maximum(bl_(16), .02), .7, 1.4) - 1) * (.70 * bare)[..., None])          # levels the blotches between 3 and 20 mm, keeps the large zones
            hair = np.maximum(scalp, np.maximum(beard, brow)); w = np.clip(scalp + .20 * beard + .12 * brow, 0, 1)[..., None]; lo = cv2.GaussianBlur(np.where(scalp > .3, .36, c.mean(-1)), (0, 0), 46); c *= (np.clip(.335 / np.maximum(lo, .1), .5, 1.6) ** .72)[..., None]          # takes the photographed light out of the scan (hot forehead, dark neck)
            c = c * (1 - w) + w * (c * np.array([.66, .58, .52], np.float32) * dark); sc_ = (smoothstep(.30, .95, reg(scalp, 0, 7)) * smoothstep(.02, .5, scalp + .25 * grain_))[..., None]; c = c * (1 - sc_) + sc_ * (np.array([.030, .021, .016], np.float32) * (.6 + 1.4 * np.clip(c.mean(-1, keepdims=True) / .12, 0, 1)))          # one hair colour: the scalp under the strands is as dark as they are
            for x in (882, 1174): e = o(x, 652, 66, 26) * .8 + .6 * o(x + (34 if x < 1024 else -34), 612, 26, 30) + .35 * o(x, 548, 70, 22); c *= 1 - tired * e[..., None] * np.array([.12, .16, .11], np.float32)
            c *= 1 + (o(1028, 690, 60, 50) + .8 * o(880, 760, 90, 60) + .8 * o(1176, 760, 90, 60))[..., None] * np.array([.02, -.035, -.03], np.float32)      # blood under nose and cheeks
            tz = o(1028, 460, 230, 95) + o(1028, 640, 45, 130) + .8 * o(1028, 1010, 70, 40); r -= .085 * np.clip(tz, 0, 1); r += .05 * (o(860, 780, 110, 90) + o(1196, 780, 110, 90)); lips = smoothstep(.22, .75, o(1026, 828, 122, 46)); lg = np.random.default_rng(5); ln_ = cv2.GaussianBlur(lg.normal(size=(n, n)).astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=16); ln_ /= ln_.std(); g_ = c.mean(-1, keepdims=True); c = c * (1 - .45 * lips[..., None]) + g_ * np.array([1.58, .90, .72], np.float32) * (.45 * lips)[..., None]; c *= (1 - lips * (.10 + .045 * ln_))[..., None]; r -= lips * (.05 + .05 * ln_); r = r * (1 - scalp) + (.92 if av == 'Sports_Male_01' else .5) * scalp; r += .10 * beard; lipc = lips * ln_          # dry lips: less pink, fine vertical creases
        if av == 'Fire_Male_01' and part == 'head':                      # wash off the soot: level the low frequencies to a clean skin tone
            lo = cv2.GaussianBlur(c, (0, 0), 22); tgt = np.array([.52, .31, .215], np.float32); sk_ = smoothstep(.10, .22, lo[..., 0]) * (v > .35); k_ = np.clip(tgt / np.maximum(lo, .03), .6, 2.6); c = c * (1 + (k_ - 1) * (.85 * sk_)[..., None])
        rg = np.random.default_rng(7); nz = lambda s_: (lambda a: (a - a.mean()) / a.std())(cv2.GaussianBlur(rg.normal(size=(n, n)).astype(np.float32), (0, 0), s_)); pore = -np.clip(nz(1.3) - .9, 0, 2.5) * .55 + .30 * nz(.8) + .30 * nz(2.6); own = part == 'head' and av == 'Sports_Male_01'; pore = pore + .85 * (nz(4.5) * .55 + nz(9.) * .45) + .9 * lipc if own else pore; pore *= (1 - .8 * np.clip(hair, 0, 1)); amt = .075 if part == 'head' else .10; gx = cv2.Sobel(pore, -1, 1, 0, scale=.125) * amt * 3; gy = cv2.Sobel(pore, -1, 0, 1, scale=.125) * amt * 3; b = tex(av, f'{part}_normal') * 2 - 1; b[..., 0] = b[..., 0] / np.maximum(b[..., 2], .2) * 1.05 - gx; b[..., 1] = b[..., 1] / np.maximum(b[..., 2], .2) * 1.05 - gy; b[..., 2] = 1; b /= np.linalg.norm(b, axis=-1, keepdims=True); a_ = (.055, .045, 6., .02, 16., .030, 2.2, .022, 5., .018, 7.) if own else (.08, .06, 18, .035, 60, .035, 3., .03, 28, .02, 40); r += a_[0] * pore + a_[1] * nz(a_[2]) + a_[3] * nz(a_[4]); c *= (1 + a_[5] * nz(a_[6]) + a_[7] * nz(a_[8]))[..., None] * (1 - (a_[9] * nz(a_[10]))[..., None] * np.array([-.5, 1., 1.], np.float32))          # break-up at 0.4-2.5 mm (pores, grain, small vessels), nothing in the centimetre range: that reads as blotches
        return dict(c=u8(senc(c)), n=u8(b * .5 + .5), r=u8(np.clip(r, .18, .9)), hair=u8(np.clip(hair, 0, 1)))
    return cached(f'skinmaps_{av}_{part}_{ver(dark, tired, tone, n, 35 if av == 'Sports_Male_01' else 17)}', make)
@functools.lru_cache(None)
def skin_mat(av='Sports_Male_01', part='head', dark=1., tired=1., tone=(1., 1., 1.), spec=.34, crease=0.):
    d = skin_maps(av, part, dark, tired, tone)
    if crease > 0 and part == 'head': e = crease_maps(av); k = np.float32(crease); q = d['n'].astype(np.float32) / 127.5 - 1; q[..., :2] = q[..., :2] / np.maximum(q[..., 2:], .2) + e['g'].astype(np.float32) * k; q[..., 2] = 1; q /= np.linalg.norm(q, axis=-1, keepdims=True); c = d['c'].astype(np.float32) * (1 - k * e['a'].astype(np.float32)[..., None] * np.array([.05, .07, .07], np.float32)); return flesh_mat(u8(c / 255), u8(q * .5 + .5), d['r'], spec)
    return flesh_mat(d['c'], d['n'], d['r'], spec)
@functools.lru_cache(None)
def crease_maps(av='Sports_Male_01'):
    """Expression wrinkles of a sad, raised-brow face drawn in rest-pose metres: forehead lines arched over the inner brows, frown lines, tear troughs, nasolabial and marionette folds. g = tangent-space slope, a = valley mask."""
    def make():
        sk = load_skin(av, 'head', 2, FACE_SHAPES); A = Atlas(sk); x, y, z = A.P.T; ax = np.abs(x); fr = smoothstep(.045, .075, z); wob = .0007 * A.noise(90, 3, 41); h = np.zeros(len(x)); val = np.zeros(len(x))
        def seg(P, d_, w, a0=1., a1=1.):
            """Valley along polyline P (x>=0 side mirrored): depth d_, half width w, strength fades to 0 at both ends."""
            P = np.asarray(P, float); P = g.catmull(np.c_[P, 0 * P[:, :1]], 60)[:, :2]; from scipy.spatial import cKDTree; dd, i = cKDTree(P).query(np.c_[ax, y + wob]); u = i / 59.; e = smoothstep(0, .22, u) * smoothstep(1, .72, u) * (a0 + (a1 - a0) * u); v = np.exp(-(dd / w) ** 2) * e * fr; return d_ * v - .45 * d_ * np.exp(-(dd / (2.6 * w)) ** 2) * e * fr, v
        for k, (y0, dp, wd) in enumerate(((1.7265, .00042, .031), (1.7340, .00062, .036), (1.7425, .00058, .038), (1.7508, .00036, .033))):
            yc = y0 + .0052 * np.exp(-(x / .017) ** 2) - .0016 * np.exp(-((ax - .030) / .010) ** 2) + wob * 1.4 + .0009 * np.sin(x * 130 + k * 2); e = smoothstep(wd, wd * .55, ax + .004 * A.noise(60, 2, 42 + k)) * (.75 + .5 * A.noise(45, 2, 50 + k)) * fr; v = np.exp(-((y - yc) / .00105) ** 2) * e; h -= dp * v - .5 * dp * np.exp(-((y - yc) / .0032) ** 2) * e; val += v * dp / .0006
        for P, d_, w in (([(.0062, 1.7005), (.0078, 1.7070), (.0108, 1.7135), (.0125, 1.7180)], .00040, .0011), ([(.0170, 1.6825), (.0215, 1.6748), (.0290, 1.6705), (.0385, 1.6712)], .00042, .0013), ([(.0200, 1.6765), (.0275, 1.6660), (.0370, 1.6620)], .00030, .0016), ([(.0190, 1.6500), (.0245, 1.6400), (.0295, 1.6270), (.0318, 1.6130)], .00085, .0017), ([(.0262, 1.6085), (.0285, 1.6010), (.0282, 1.5930)], .00055, .0013), ([(.0, 1.5985), (.0070, 1.5990), (.0135, 1.5965)], .00035, .0013)): a, v = seg(P, d_, w); h -= a; val += v * d_ / .0006
        b = A.normal(h, None, 1.) * 2 - 1; return dict(g=(b[..., :2] / np.maximum(b[..., 2:], .2)).astype(np.float16), a=np.clip(A.img(val.astype(np.float32)), 0, 1).astype(np.float16))
    return cached(f'crease_{av}_3', make)

# ------------------------------------------------------------------ eyes, hair, lashes
EYE_R = .0180; EYES = {'L': np.array([.0320, 1.6861, .0941]), 'R': np.array([-.0320, 1.6861, .0941])}
@functools.lru_cache(None)
def eye_mesh():
    """Eyeball with a corneal bulge, centred at the origin looking along +Z, UV = planar front projection."""
    th = np.r_[np.linspace(0, .62, 44), np.linspace(.64, 2.2, 36)[1:]]; ph = np.linspace(0, 2 * np.pi, 72, endpoint=False); cz = EYE_R * np.cos(.36) - np.sqrt(.0104 ** 2 - (EYE_R * np.sin(.36)) ** 2); cap = cz * np.cos(th) + np.sqrt(np.maximum(.0104 ** 2 - (cz * np.sin(th)) ** 2, 0)); w_ = smoothstep(.40, .33, th); rr = EYE_R * (1 - w_) + cap * w_; V = np.stack([(rr * np.sin(th))[None] * np.cos(ph)[:, None], (rr * np.sin(th))[None] * np.sin(ph)[:, None], np.broadcast_to((rr * np.cos(th))[None], (72, len(th)))], -1).reshape(-1, 3); m = g.Mesh(V, g.grid_faces(72, len(th), True)); m = m if (m.fn() * V[m.F].mean(1)).sum() > 0 else g.Mesh(V, m.F[:, ::-1]); m.UV = V[:, :2] / (2 * EYE_R * 1.02) + .5; m.N = vnormals(V, m.F); return m
@functools.lru_cache(None)
def eye_mat(iris=(.105, .050, .022), red=.6, pupil=.33):
    def make():
        import cv2; n = 1024; y, x = (np.mgrid[:n, :n] + .5) / n * 2 - 1; R = np.hypot(x, y) * 1.02; a = np.arctan2(y, x); rg = np.random.default_rng(3); nz = lambda q, f, o=4, s=0: g.fbm(np.c_[q.reshape(-1, 2), np.zeros(q.size // 2)], f, o, seed=s).reshape(n, n); ri = .335; t = R / ri; pol = np.stack([np.cos(a) * 3.2, np.sin(a) * 3.2], -1)
        fib = nz(pol + .15 * t[..., None], 7., 4, 1) * .6 + nz(pol * 2.7, 9., 3, 2) * .5; ic = np.asarray(iris)[None, None] * (1 + 1.5 * fib)[..., None]; col = smoothstep(.62, .40, t) * smoothstep(.30, .42, t); ic = ic * (1 + .9 * col[..., None] * np.array([1.3, .9, .5])); ic *= (1 - .85 * smoothstep(.78, 1.0, t))[..., None]; ic = np.maximum(ic, .002); ic *= smoothstep(pupil - .03, pupil + .035, t)[..., None]
        sc = np.array([.34, .295, .27])[None, None] * (1 - .25 * smoothstep(.5, .95, R))[..., None]; v = np.abs(nz(np.stack([x + .25 * nz(np.stack([x, y], -1), 3, 3, 5), y * 1.6], -1), 5., 4, 8)); vein = smoothstep(.030, .004, v) * smoothstep(.42, .85, np.abs(x)) * red; sc = sc * (1 - vein[..., None] * np.array([.15, .60, .60])); sc = sc * (1 - red * smoothstep(.55, .95, R)[..., None] * np.array([.05, .26, .28])); w = smoothstep(.955, 1.06, t)[..., None]; c = ic * (1 - w) + sc * w; c *= (1 - .45 * np.exp(-((t - 1.02) / .09) ** 2))[..., None]
        c *= (1 - .62 * smoothstep(.02, .40, y) - .25 * smoothstep(-.10, -.42, y))[..., None]; return dict(c=u8(senc(c)))
    return tmat(cached(f'eye_{ver(iris, red, pupil, 7)}', make)['c'], .045, spec=.30)
def _uv_locate(sk, uv):
    """(face, barycentric) of UV points on a Skin (atlas lookup)."""
    from scipy.spatial import cKDTree; T_ = sk.UV[sk.Fu]; c = T_.mean(1); k = cKDTree(c).query(uv, k=24)[1]; A, B, C = T_[k, 0], T_[k, 1], T_[k, 2]; e0, e1, q = B - A, C - A, uv[:, None] - A; d = e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0]; d = np.where(np.abs(d) < 1e-14, 1e-14, d); u = (q[..., 0] * e1[..., 1] - q[..., 1] * e1[..., 0]) / d; v = (e0[..., 0] * q[..., 1] - e0[..., 1] * q[..., 0]) / d; b = np.stack([1 - u - v, u, v], -1); j = b.min(-1).argmax(1); r = np.arange(len(uv)); bb = np.clip(b[r, j], 0, 1); return k[r, j], bb / bb.sum(1, keepdims=True)
class Strands:
    """Hair cards: tapered flat fibres rooted on a Skin, following every deformation. pts (n,k,3) offsets in the local root frame (tangent, bitangent, normal)."""
    def __init__(s, sk, face, bary, dirs, length, width, curl=.0, lift=(.6, .15), k=4, seed=0):
        rg = np.random.default_rng(seed); s.sk, s.f, s.b, s.k = sk, face, bary, k; n = len(face); T_, B_, N_, P = s._frames(sk.V); d = dirs - N_ * (dirs * N_).sum(1, keepdims=True); d = norm(d); t = np.linspace(0, 1, k)[None, :, None]; L = np.broadcast_to(length, (n,))[:, None, None]; a0, a1 = lift; a0 = np.broadcast_to(a0, (n,))[:, None, None]; a1 = np.broadcast_to(a1, (n,))[:, None, None]; dl = L / (k - 1); an = a0 + (a1 - a0) * t[:, :-1]; seg = dl * (np.cos(an) * d[:, None] + np.sin(an) * N_[:, None] + curl * rg.normal(size=(n, 1, 3)) * t[:, :-1]); p = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(seg, 1)], 1); s.loc = np.stack([(p * x[:, None]).sum(-1) for x in (T_, B_, N_)], -1); s.w = np.broadcast_to(width, (n,)).copy(); s.tilt = rg.uniform(-.9, .9, n); s.tp = np.clip(1.15 - np.linspace(0, 1, k) ** 2, .12, 1)
        q = np.arange(n)[:, None, None] * (2 * k); i = np.arange(k - 1)[None, :, None] * 2; s.F = (q + i + np.array([[0, 1, 3, 0, 3, 2]])[None]).reshape(-1, 3)
    def _frames(s, V):
        F = s.sk.F[s.f]; A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; N = norm(np.cross(B - A, C - A)); T_ = norm(B - A); return T_, np.cross(N, T_), N, A * s.b[:, :1] + B * s.b[:, 1:2] + C * s.b[:, 2:]
    def pose(s, V):
        """V = posed geometry vertices of the parent skin."""
        T_, B_, N_, P = s._frames(V); p = P[:, None] + s.loc[..., :1] * T_[:, None] + s.loc[..., 1:2] * B_[:, None] + s.loc[..., 2:] * N_[:, None]; tg = norm(np.gradient(p, axis=1)); sd = norm(np.cross(tg, N_[:, None] + 1e-4)); nn = np.cross(sd, tg); nn = np.where((nn * N_[:, None]).sum(-1, keepdims=True) < 0, -nn, nn); nn = norm(nn + sd * s.tilt[:, None, None]); w = (s.w[:, None] * s.tp[None])[..., None] / 2; V2 = np.stack([p - sd * w, p + sd * w], 2).reshape(-1, 3); return g.Mesh(V2, s.F, np.repeat(nn[:, :, None], 2, 2).reshape(-1, 3))
@functools.lru_cache(None)
def hair_mat(c=(.040, .025, .016)): return MT.Mat(raw={'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': {'type': 'rgb', 'value': list(c)}, 'roughness': .40, 'specular': .22}})
HAIRC = ((.030, .0245, .0205), (.038, .031, .026), (.050, .041, .034))          # one near-black brown; the spread is only what single hairs show
@functools.lru_cache(None)
def wet_mat(): return MT.Mat(raw={'type': 'twosided', 'bsdf': {'type': 'principled', 'base_color': {'type': 'rgb', 'value': [.45, .17, .13]}, 'roughness': .10, 'specular': .6, 'clearcoat': 1., 'clearcoat_gloss': 1.}})
LID_UP = np.array([(272, 209), (284, 193), (304, 182), (325, 178), (345, 181), (362, 191), (374, 206)]) + [560, 380.]; LID_LO = np.array([(274, 211), (290, 220), (310, 225), (330, 226), (350, 222), (366, 214), (374, 207)]) + [560, 380.]
FACE_SHAPES = tuple(f'AK_{x}' for x in ('01_BrowDownLeft', '02_BrowDownRight', '03_BrowInnerUp', '04_BrowOuterUpLeft', '05_BrowOuterUpRight', '07_CheekSquintLeft', '08_CheekSquintRight', '09_EyeBlinkLeft', '10_EyeBlinkRight', '11_EyeLookDownLeft', '12_EyeLookDownRight', '17_EyeLookUpLeft', '18_EyeLookUpRight', '19_EyeSquintLeft', '20_EyeSquintRight', '21_EyeWideLeft', '22_EyeWideRight', '25_JawOpen', '27_MouthClose', '30_MouthFrownLeft', '31_MouthFrownRight', '36_MouthPressLeft', '37_MouthPressRight', '40_MouthRollLower', '41_MouthRollUpper', '42_MouthShrugLower', '43_MouthShrugUpper', '44_MouthSmileLeft', '45_MouthSmileRight', '46_MouthStretchLeft', '47_MouthStretchRight', '50_NoseSneerLeft', '51_NoseSneerRight', '24_JawLeft', '33_MouthLeft', '06_CheekPuff'))
SH = {k.split('_', 2)[2]: k for k in FACE_SHAPES}
class Face:
    """Complete head: subdivided skin, procedural eyes, wet lid line, lashes, brows, stubble and scalp hair. parts(rig, expr={'BrowInnerUp': .3,...})"""
    def __init__(s, av='Sports_Male_01', hair=1., level=3, dark=1., tired=1., tone=(1., 1., 1.), length=1., cut=1.462, style='crop'):
        sk = load_skin(av, 'head', level, FACE_SHAPES); u = sk.UV[sk.Fu].mean(1); eye = (u[:, 1] < .13) & (u[:, 0] > .2) & (u[:, 0] < .33); s.sk = sk = sk.subset(~eye & (sk.V[sk.F][..., 1].max(1) > cut)); s.av = av; s.mat = skin_mat(av, 'head', dark, tired, tone); s.look = (av, 'head', dark, tired, tone); d = skin_maps(av, 'head', dark, tired, tone); rg = np.random.default_rng(11); P = sk.V; F = sk.F; ar = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1); hm = d['hair'].astype(np.float32) / 255; n = hm.shape[0]; import cv2; hs = hm * np.where(np.mgrid[:n, :n][0] > .775 * n, np.clip(cv2.GaussianBlur(hm, (0, 0), 14) * 1.05, 0, 1) ** 1.3, 1.); s.st = []
        def pick(cnt, sel, seed, over=3, gain=1.):
            r = np.random.default_rng(seed); c = P[F].mean(1); w = ar * sel(c); f = r.choice(len(F), int(cnt * over), p=w / w.sum()); b = r.dirichlet((1, 1, 1), len(f)); uv = (sk.UV[sk.Fu[f]] * b[..., None]).sum(1); m = hs[np.clip((uv[:, 1] * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)]; k = np.flatnonzero(r.random(len(f)) < m * gain)[:cnt]; return f[k], b[k], (P[F[f[k]]] * b[k][..., None]).sum(1)
        if hair > 0 and style == 'tousled': s._tousled(pick, sk, hair, length)
        elif hair > 0:
            f, b, p = pick(int(46000 * hair), lambda c: (c[:, 1] > 1.655) & ((c[:, 2] < .070) | (c[:, 1] > 1.755)), 1); top = smoothstep(1.735, 1.785, p[:, 1]); fr = smoothstep(.045, .085, p[:, 2]) * top; cl = np.stack([g.fbm(p, 70., 3, seed=20 + q) for q in range(3)], 1); D = np.stack([np.sign(p[:, 0]) * .25 * top * (1 - fr) + .75 * fr, -1.1 * (1 - top) - .1 + .55 * fr, .95 * top * (1 - .55 * fr) + (.35 - 1.0 * (p[:, 2] < .0)) * (1 - top)], 1) + (.35 + .75 * top)[:, None] * cl * 1.6 + .16 * rg.normal(size=p.shape); L = (.0045 + .0135 * top) * (1 + .9 * cl[:, 0]) * rg.uniform(.55, 1.3, len(p)) * length; L *= .55 + .45 * smoothstep(.0, .012, 1.80 - 0 * top - p[:, 1] + .02 * top); s.st.append((Strands(sk, f, b, D, L, .00017, .16, (.50 + .35 * top + .3 * np.clip(cl[:, 1], -.5, .8) * top, .10 + .25 * top), 5, 2), 'hair'))
            f, b, p = pick(int(7000 * hair), lambda c: (c[:, 1] < 1.642) & (c[:, 1] > 1.53) & (c[:, 2] > .0), 2); D = np.stack([p[:, 0] * 6 + .25 * rg.normal(size=len(p)), -1 + 0 * p[:, 0], .2 + 0 * p[:, 0]], 1); s.st.append((Strands(sk, f, b, D, rg.uniform(.0018, .0040, len(p)), .00010, .15, (.75, .35), 3, 3), 'hair'))
        f, b, p = pick(1050, lambda c: (c[:, 1] > 1.695) & (c[:, 1] < 1.728) & (np.abs(c[:, 0]) > .010) & (np.abs(c[:, 0]) < .062) & (c[:, 2] > .06), 4, 16 if style == 'tousled' else 3, .8); D = np.stack([np.sign(p[:, 0]) * (.9 + 0 * p[:, 0]), .80 * smoothstep(.040, .014, np.abs(p[:, 0])) - .42 * smoothstep(.030, .055, np.abs(p[:, 0])) + .14 * rg.normal(size=len(p)), -.1 + 0 * p[:, 0]], 1); s.st.append((Strands(sk, f, b, D, rg.uniform(.0030, .0100, len(p)) * (1 - .45 * smoothstep(.040, .056, np.abs(p[:, 0]))), rg.uniform(.000045, .000085, len(p)), .10, (.30, -.02), 5, 5), 'hair'))
        s.lid = {}
        for q in 'LR':
            mx = (lambda a: a) if q == 'R' else (lambda a: np.c_[2057 - a[:, 0], a[:, 1]])
            for nm, L_, cnt, le, lift in (('up', LID_UP, 150, .0088, (.10, 1.05)), ('lo', LID_LO, 70, .0045, (.10, .55))):
                c = g.catmull(mx(L_), cnt); uv = np.c_[c[:, 0] / 2048, 1 - c[:, 1] / 2048]; f, b = _uv_locate(sk, uv); s.lid[q + nm] = (f, b); pr = (P[F[f]] * b[..., None]).sum(1); x = (pr[:, 0] - EYES[q][0]) / .016; k = rg.permutation(cnt)[:cnt]; D = np.c_[x * .75 + .10 * rg.normal(size=cnt), np.full(cnt, .10 if nm == 'up' else -.45) + .05 * rg.normal(size=cnt), np.full(cnt, 1.)]; o = Strands.__new__(Strands); o.sk, o.f, o.b, o.k = sk, f, b, 6; T_, B_, N_, _ = o._frames(sk.V); D = norm(D); t = np.linspace(0, 1, 6)[None, :, None]; up = np.array([0, 1., 0]) * (1 if nm == 'up' else -1); Ln = (le * rg.uniform(.65, 1.1, cnt) * (1 - .45 * np.abs(x) ** 2 * .8))[:, None, None]; pt = Ln * (t * D[:, None] * .85 + (t ** 2) * up * (.62 if nm == 'up' else .25)) + 0; o.loc = np.stack([(pt * a[:, None]).sum(-1) for a in (T_, B_, N_)], -1); o.w = np.full(cnt, .00016 if nm == 'up' else .00011); o.tilt = rg.uniform(-.5, .5, cnt); o.tp = np.clip(1.1 - np.linspace(0, 1, 6) ** 1.5, .1, 1); a = np.arange(cnt)[:, None, None] * 12; i = np.arange(5)[None, :, None] * 2; o.F = (a + i + np.array([[0, 1, 3, 0, 3, 2]])[None]).reshape(-1, 3); s.st.append((o, 'lash'))
    def _tousled(s, pick, sk, hair, length):
        """Grown-out, slept-on hair: guide locks on the crown (3-5 cm) with strands converging on them, a loose forelock, faded sides, fine beard."""
        from scipy.spatial import cKDTree
        def add(f, b, path, width, seed):
            n, k = path.shape[:2]; o = Strands.__new__(Strands); o.sk, o.f, o.b, o.k = sk, f, b, k; T_, B_, N_, P = o._frames(sk.V); q = path - path[:, :1]; o.loc = np.stack([(q * a[:, None]).sum(-1) for a in (T_, B_, N_)], -1); o.w = np.broadcast_to(width, (n,)).copy(); o.tilt = np.random.default_rng(seed).uniform(-.9, .9, n); o.tp = np.clip(1.12 - np.linspace(0, 1, k) ** 2.5, .15, 1); a = np.arange(n)[:, None, None] * (2 * k); i = np.arange(k - 1)[None, :, None] * 2; o.F = (a + i + np.array([[0, 1, 3, 0, 3, 2]])[None]).reshape(-1, 3); s.st.append((o, 'hair'))
        rg = np.random.default_rng(21); K = 7; f, b, p = pick(int(60000 * hair), lambda c: (c[:, 1] > 1.655) & ((c[:, 2] < .070) | (c[:, 1] > 1.752)), 1, 3, 1.5); FN = norm(np.cross(sk.V[sk.F[f, 1]] - sk.V[sk.F[f, 0]], sk.V[sk.F[f, 2]] - sk.V[sk.F[f, 0]])); top = smoothstep(1.742, 1.778, p[:, 1]); front = smoothstep(.060, .098, p[:, 2]) * top; nz = lambda q, fr, sd: np.stack([g.fbm(q, fr, 3, seed=sd + j) for j in range(3)], 1)
        G = rg.choice(np.flatnonzero(top > .25), 620, replace=False); near, gi = cKDTree(p[G]).query(p); gp, gn = p[G], FN[G]; rad = gp - np.array([.012, 0, -.012]); rad[:, 1] = 0; rad = norm(rad); cw = nz(gp, 42., 60); gf = front[G][:, None]
        D = .50 * rad + np.array([.50, .0, .40]) * (1 - .55 * gf) + np.array([.55, .45, -.05]) * gf + 1.45 * cw + .38 * rg.normal(size=gp.shape); D = norm(D - gn * (D * gn).sum(1, keepdims=True)); L = .032 * length * (.72 + .45 * gf[:, 0] - .25 * smoothstep(.0, -.05, gp[:, 2])) * rg.uniform(.72, 1.18, len(gp)); a0 = np.radians(rg.uniform(34, 58, len(gp)) + 10 * gf[:, 0]); a1 = np.radians(rg.uniform(-30, 8, len(gp)))
        lock = (gp[:, 2] > .088) & (gp[:, 1] < 1.783) & (gp[:, 0] > -.034) & (gp[:, 0] < .018) & (rg.random(len(gp)) < .42); D[lock] = norm(np.array([-.42, -.55, .55]) + .20 * rg.normal(size=(lock.sum(), 3))); L[lock] = .032 * rg.uniform(.8, 1.15, lock.sum()); a0[lock] = np.radians(48); a1[lock] = np.radians(-46)
        t = np.linspace(0, 1, K); an = a0[:, None] + (a1 - a0)[:, None] * t[:-1] ** .75; sg = (L / (K - 1))[:, None, None] * (np.cos(an)[..., None] * D[:, None] + np.sin(an)[..., None] * gn[:, None]); gq = np.concatenate([np.zeros((len(gp), 1, 3)), np.cumsum(sg, 1)], 1)
        i = np.flatnonzero((top > .12) & (near < .016)); j = gi[i]; ln = rg.uniform(.60, 1.08, len(i)) * smoothstep(.02, .55, top[i]) ** .7; con = (.52 + .42 * rg.random(len(i)))[:, None, None] * (t ** .95)[None, :, None]; fz = nz(p[i] * 1., 240., 80)[:, None] * (t ** 1.2)[None, :, None] * .0042 + rg.normal(size=(len(i), 1, 3)) * (t ** 1.5)[None, :, None] * .0009; path = p[i][:, None] + gq[j] * ln[:, None, None] + (gp[j] - p[i])[:, None] * con + fz; stray = rg.random(len(i)) < .010; path[stray] += (FN[i][stray][:, None] * .0025 + rg.normal(size=(stray.sum(), 1, 3)) * .0035) * (t ** 1.3)[None, :, None]; add(f[i], b[i], path, .000135, 3)
        e = np.flatnonzero(top < .62); P_ = p[e]; back = smoothstep(.02, -.03, P_[:, 2])[:, None]; D = norm(np.array([0, -1., -.42]) * (1 - .3 * back) + .5 * nz(P_, 60., 90) + .16 * rg.normal(size=P_.shape)); D = norm(D - FN[e] * (D * FN[e]).sum(1, keepdims=True)); L = (.0042 + .0105 * smoothstep(1.690, 1.760, P_[:, 1])) * rg.uniform(.55, 1.25, len(e)); an = np.radians(34 - 22 * t[:-1])[None, :, None]; sg = (L / (K - 1))[:, None, None] * (np.cos(an) * D[:, None] + np.sin(an) * FN[e][:, None]); add(f[e], b[e], P_[:, None] + np.concatenate([np.zeros((len(e), 1, 3)), np.cumsum(sg, 1)], 1), .00019, 4)
        for cnt, sel, ln, lift, sd in ((1500, lambda c: (c[:, 1] < 1.645) & (c[:, 1] > 1.612) & (c[:, 2] > .085), (.0014, .0052), (34, 8), 2), (7500, lambda c: (c[:, 1] < 1.625) & (c[:, 1] > 1.530) & (c[:, 2] > .02), (.0010, .0032), (40, 18), 6)):   # moustache, beard
            f, b, p = pick(cnt, sel, sd, 30, .55); FN = norm(np.cross(sk.V[sk.F[f, 1]] - sk.V[sk.F[f, 0]], sk.V[sk.F[f, 2]] - sk.V[sk.F[f, 0]])); D = np.stack([p[:, 0] * (24 if sd == 2 else 7), np.full(len(p), -1.), np.full(len(p), .15)], 1) + .22 * rg.normal(size=p.shape); D = norm(D - FN * (D * FN).sum(1, keepdims=True)); u = np.linspace(0, 1, 5); an = np.radians(lift[0] + (lift[1] - lift[0]) * u[:-1])[None, :, None]; L = rg.uniform(*ln, len(p)); sg = (L / 4)[:, None, None] * (np.cos(an) * D[:, None] + np.sin(an) * FN[:, None]); add(f, b, p[:, None] + np.concatenate([np.zeros((len(p), 1, 3)), np.cumsum(sg, 1)], 1), rg.uniform(.000036, .000072, len(p)), sd)
    def parts(s, rig, expr=None, iris=(.105, .050, .022), red=.6, hair=True, cut=None, crease=0., glint=None):
        """expr: blend shapes by short name; lids automatically follow the gaze. cut=(y): drop skin faces below that rest height. crease 0..1: expression wrinkles (steps of .25)."""
        e = dict(expr or {}); p = rig.eyes[1]
        for a in ('Left', 'Right'): k = 'EyeLookDown' if p > 0 else 'EyeLookUp'; e[k + a] = e.get(k + a, 0) + min(1, abs(p) / 32)
        V = skin_points(s.sk.shaped({SH[k]: v for k, v in e.items()}), s.sk.W, s.sk.J, rig.X()); N = vnormals(V, s.sk.F); o = [(g.Mesh(V[s.sk.gm], s.sk.Fu, N[s.sk.gm], s.sk.UV), skin_mat(*s.look, crease=round(crease * 4) / 4) if crease > .12 else s.mat)]
        for q in 'LR': o.append((eye_mesh().tf(rig.bone_tf(f'{q}Eye') @ g.T(*EYES[q])), eye_mat(iris, red)))
        if glint is not None:                                       # mirror image of a small lamp on the cornea (a real one that size is lost between the samples)
            d_ = [];
            for q in 'LR': E_ = rig.bone_tf(f'{q}Eye') @ g.T(*EYES[q]); c = E_[:3, 3]; h = norm(norm(np.asarray(glint[0], float) - c) + norm(np.asarray(glint[1], float) - c)); cz = EYE_R * np.cos(.36) - np.sqrt(.0104 ** 2 - (EYE_R * np.sin(.36)) ** 2); d_.append(g.extrude(g.rrect(.0017, .0011, .0004, 4), .0001).tf(g.T(*(c + norm(E_[:3, 2]) * cz + h * .01052)) @ g.frame(h, (0, 1, 0))))
            o.append((g.join(d_), MT.Mat(color=(.02, .02, .02), emit=tuple(np.array([2.6, 2.9, 3.1]) * (glint[2] if len(glint) > 2 else 1.)))))
        for st, k in s.st:
            if k == 'lash': o.append((st.pose(V), hair_mat((.012, .009, .008))))
            elif hair:
                m = st.pose(V); q3 = st.F.shape[0] // len(st.f); gp = (np.arange(len(st.f)) * 7919 % 10)
                for i_, sel in enumerate((gp < 6, (gp >= 6) & (gp < 9), gp >= 9) if s.st.index((st, k)) else (gp < 4, (gp >= 4) & (gp < 8), gp >= 8)): F_ = m.F.reshape(len(st.f), q3, 3)[sel].reshape(-1, 3); u_, inv = np.unique(F_, return_inverse=True); o.append((g.Mesh(m.V[u_], inv.reshape(-1, 3), m.N[u_]), hair_mat(HAIRC[i_])))
        for q in 'LR': f, b = s.lid[q + 'lo']; c = (V[s.sk.F[f]] * b[..., None]).sum(1); H_ = rig.head_frame()[:3, :3]; ec = (rig.bone_tf(f'{q}Eye') @ np.r_[EYES[q], 1])[:3]; d = norm(c - ec); c = ec + d * (EYE_R + .00035); o.append((g.tube(c[2:-2], .00055 * np.sin(np.linspace(.25, np.pi - .25, len(c) - 4)) ** .5, 10).smooth(80), wet_mat()))
        return o
def sss(out, parts_, cam, scale=1., mm=(2.5, .95, .45), mats=None):
    """Screen-space subsurface diffusion of a render() result (in place on out['rgb']). parts_: the [(Mesh, Mat)] list that was rendered; skin is found by its material (flesh_mat). Deterministic, ~0.3 s."""
    import cv2; sk = [m for m, t in parts_ if isinstance(t.raw, dict) and t.raw.get('bsdf', {}).get('type') == 'blendbsdf']
    if not sk: return out
    m = g.join(sk); ms = mi.Mesh('s', len(m.V), len(m.F)); q = mi.traverse(ms); q['vertex_positions'] = mi.Float(m.V.astype(np.float32).ravel()); q['faces'] = mi.UInt32(m.F.astype(np.uint32).ravel()); q.update(); sc = mi.load_dict({'type': 'scene', 's': ms}); rgb = np.asarray(out['rgb'], np.float32); h, w = rgb.shape[:2]; D = cam.rays(w, h).reshape(-1, 3).astype(np.float32); si = sc.ray_intersect_preliminary(mi.Ray3f(mi.Point3f(*[float(v) for v in cam.pos]), mi.Vector3f(D[:, 0], D[:, 1], D[:, 2]))); t = np.array(si.t).reshape(h, w); hit = np.isfinite(t) & (np.abs(t - out['depth']) < .012 + .01 * t); k = cv2.erode(hit.astype(np.float32), np.ones((2, 2))).astype(np.float32)
    if k.sum() < 50: return out
    pxm = max(h, w) / 2 / (18. / cam.focal) / float(np.median(t[hit])); E = rgb / (np.maximum(out['alb'], 0) + .03); hi = cv2.GaussianBlur(E * k[..., None], (0, 0), max(.8, .006 * pxm)) / np.maximum(cv2.GaussianBlur(k, (0, 0), max(.8, .006 * pxm)), 1e-3)[..., None]; S_ = np.maximum(E - 1.7 * hi, 0); B = E - S_; o = np.empty_like(B)
    for c in range(3):
        a = 0; wt = 0
        for s_, w_ in ((.35, .45), (1., .35), (2.2, .20)): sg = max(.25, mm[c] * 1e-3 * s_ * scale * pxm); a = a + w_ * cv2.GaussianBlur(B[..., c] * k, (0, 0), sg) / np.maximum(cv2.GaussianBlur(k, (0, 0), sg), 1e-3)
        o[..., c] = a
    r = (o + S_) * (np.maximum(out['alb'], 0) + .03); kk = cv2.GaussianBlur(k, (0, 0), .7)[..., None] * (k[..., None] > 0); out['rgb'] = rgb * (1 - kk) + r * kk; return out

if __name__ == '__main__':
    if sys.argv[1:2] == ['fetch']: fetch(sys.argv[2:] or AVATARS)
