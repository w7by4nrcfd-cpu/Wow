"""Volumetric FX composited in true 3D with the render depth buffer (numba CPU ray marchers, no GPU).

Every public effect is  fx(out, cam, ..., t=seconds) -> new scene-linear rgb (H,W,3); `out` is the dict returned by
rendering.render.render() (uses rgb, depth, and for relight() alb/nrm). To chain effects:  out = put(out, plume(out, cam, ...)).
Deterministic: the only inputs are t and fixed seeds, any frame can be computed standalone.

How it works
* rays are marched at half resolution with TWO snapshots (nearest and farthest surface of the 2x2 block); the upsample picks the
  matching snapshot per pixel and re-marches at full resolution where nothing matches, so silhouettes stay clean. Averaged
  anti-aliased depth on silhouettes is split back into (near, far, coverage).
* puff engine (dust, clouds, smoke): density = thousands of pyroclastic puffs with their OWN rotating noise space (detail travels
  with the material, never swims), listed in a uniform grid; sun / sky optical depth come from a swept light volume, plus
  local cavity shading, 4 orders of approximate multiple scattering and dual-lobe forward scattering.
* gas engine (plume, entry plasma): emission/absorption fields evaluated analytically around their axis.
"""
import os, functools, numpy as np, numba as nb, cv2
from numba import njit, prange
from concurrent.futures import ThreadPoolExecutor
from ..core import geo as g
from ..core.timeline import rng, smooth
INF = 1e8; CACHE = '/dev/shm/hs_cache'; TN = 128
FM = dict(cache=True, fastmath=True)

# ============================================================ noise volume (tileable, baked once per machine)
@njit(**FM)
def _hh(x, y, z, s):
    h = (x * 374761393 + y * 668265263 + z * 1440662683 + s * 1274126177) & 0xffffffff; h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; h = ((h ^ (h >> 16)) * 2246822519) & 0xffffffff; return h ^ (h >> 15)
@njit(**FM)
def _pg(h, x, y, z):
    h &= 15; u = x if h < 8 else y; v = y if h < 4 else (x if h == 12 or h == 14 else z); return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)
@njit(**FM)
def _perlin(x, y, z, p, s):
    X = int(np.floor(x)); Y = int(np.floor(y)); Z = int(np.floor(z)); x -= X; y -= Y; z -= Z; u = x*x*x*(x*(x*6-15)+10); v = y*y*y*(y*(y*6-15)+10); w = z*z*z*(z*(z*6-15)+10); r = 0.
    for i in range(2):
        for j in range(2):
            for k in range(2): r += (u if i else 1-u) * (v if j else 1-v) * (w if k else 1-w) * _pg(_hh((X+i) % p, (Y+j) % p, (Z+k) % p, s), x-i, y-j, z-k)
    return r
@njit(**FM)
def _worley(x, y, z, p, s):
    X = int(np.floor(x)); Y = int(np.floor(y)); Z = int(np.floor(z)); b = 9.
    for i in range(X-1, X+2):
        for j in range(Y-1, Y+2):
            for k in range(Z-1, Z+2):
                h = _hh(i % p, j % p, k % p, s); a = i + (h & 1023) / 1023. - x; c = j + ((h >> 10) & 1023) / 1023. - y; e = k + ((h >> 20) & 1023) / 1023. - z; d = a*a + c*c + e*e
                if d < b: b = d
    return np.sqrt(b)
@njit(parallel=True, **FM)
def _bake(n):
    o = np.empty((n, n, n, 4), np.float32)
    for i in prange(n):
        for j in range(n):
            for k in range(n):
                x, y, z = i / n, j / n, k / n
                o[i, j, k, 0] = _perlin(x*4, y*4, z*4, 4, 1) + .5 * _perlin(x*8, y*8, z*8, 8, 2) + .25 * _perlin(x*16, y*16, z*16, 16, 3) + .13 * _perlin(x*32, y*32, z*32, 32, 4)
                o[i, j, k, 1] = -(_worley(x*4, y*4, z*4, 4, 5) + .5 * _worley(x*9, y*9, z*9, 9, 6) + .26 * _worley(x*19, y*19, z*19, 19, 7))
                o[i, j, k, 2] = -(_worley(x*8, y*8, z*8, 8, 8) + .5 * _worley(x*17, y*17, z*17, 17, 9) + .25 * _worley(x*34, y*34, z*34, 34, 10))
                o[i, j, k, 3] = _perlin(x*10, y*10, z*10, 10, 11) + .5 * _perlin(x*21, y*21, z*21, 21, 12) + .25 * _perlin(x*42, y*42, z*42, 42, 13)
    return o
@functools.lru_cache(None)
def _tex():
    """(4,128,128,128) float32 in 0..1: perlin fbm | billow (1-worley) coarse | billow fine | perlin fine."""
    p = f'{CACHE}/vol_noise_v3.npy'
    if os.path.exists(p):
        try: return np.ascontiguousarray(np.load(p))
        except Exception: pass
    a = _bake(TN)
    for c in range(4): lo, hi = np.percentile(a[..., c], (.7, 99.3)); a[..., c] = np.clip((a[..., c] - lo) / (hi - lo), 0, 1)
    a = np.ascontiguousarray(a.transpose(3, 0, 1, 2)); os.makedirs(CACHE, exist_ok=True); q = f'{p}.{os.getpid()}.npy'; np.save(q, a); os.replace(q, p); return a
@njit(inline='always', **FM)
def _tri(T, x, y, z, c):
    """Trilinear lookup, coordinates in tiles (wraps)."""
    x *= 128.; y *= 128.; z *= 128.; fx = np.floor(x); fy = np.floor(y); fz = np.floor(z); i = int(fx) & 127; j = int(fy) & 127; k = int(fz) & 127; x -= fx; y -= fy; z -= fz; i1 = (i + 1) & 127; j1 = (j + 1) & 127; k1 = (k + 1) & 127; w = 1 - z
    return ((T[c, i, j, k] * w + T[c, i, j, k1] * z) * (1 - y) + (T[c, i, j1, k] * w + T[c, i, j1, k1] * z) * y) * (1 - x) + ((T[c, i1, j, k] * w + T[c, i1, j, k1] * z) * (1 - y) + (T[c, i1, j1, k] * w + T[c, i1, j1, k1] * z) * y) * x
@njit(inline='always', **FM)
def _ss(a, b, x):
    x = (x - a) / (b - a); x = 0. if x < 0 else (1. if x > 1 else x); return x * x * (3 - 2 * x)

# ============================================================ depth handling / half-res driver
@njit(parallel=True, **FM)
def _prep(d):
    """Averaged depth -> (near, far, coverage of near). Sky (0) -> INF."""
    H, W = d.shape; o = np.empty((H, W, 3), np.float32); dy = (0, 1, 1, 1); dx = (1, 0, 1, -1)
    for y in prange(H):
        for x in range(W):
            v = d[y, x]; best = 0.; lo = hi = v; coh = False; mxn = 0.
            for q in range(4):
                a0 = 1e9; a1 = 0.; b0 = 1e9; b1 = 0.
                for s in (1, 2):
                    yy = min(max(y - s * dy[q], 0), H - 1); xx = min(max(x - s * dx[q], 0), W - 1); u = d[yy, xx]; a0 = min(a0, u); a1 = max(a1, u)
                    yy = min(max(y + s * dy[q], 0), H - 1); xx = min(max(x + s * dx[q], 0), W - 1); u = d[yy, xx]; b0 = min(b0, u); b1 = max(b1, u)
                l = min(a0, b0); h = max(a1, b1); m1 = min(d[min(max(y - dy[q], 0), H - 1), min(max(x - dx[q], 0), W - 1)], d[min(max(y + dy[q], 0), H - 1), min(max(x + dx[q], 0), W - 1)]); m2 = max(d[min(max(y - dy[q], 0), H - 1), min(max(x - dx[q], 0), W - 1)], d[min(max(y + dy[q], 0), H - 1), min(max(x + dx[q], 0), W - 1)])
                mxn = max(mxn, m2); coh |= abs(m1 - v) < .04 * v and abs(m2 - v) < .04 * v
                if m1 < v * .985 and m2 > v * 1.015 and h - l > .12 * h and h - l > best: best = h - l; lo = l; hi = h
            if best == 0 and not coh and v > 0:                       # solid pixel on the rim of a surface: three neighbours share its depth, no gap there
                n8 = 0
                for j in range(-1, 2):
                    for i in range(-1, 2): n8 += abs(d[min(max(y + j, 0), H - 1), min(max(x + i, 0), W - 1)] - v) < .04 * v
                coh = n8 >= 4
            if v <= 0: o[y, x, 0] = INF; o[y, x, 1] = INF; o[y, x, 2] = 1
            elif best == 0 and not coh and v < .95 * mxn: o[y, x, 0] = mxn; o[y, x, 1] = INF; o[y, x, 2] = v / mxn   # sub-pixel gap / wire averaged with sky
            elif best == 0: o[y, x, 0] = v; o[y, x, 1] = v; o[y, x, 2] = 1
            elif lo <= 0: o[y, x, 0] = hi; o[y, x, 1] = INF; o[y, x, 2] = v / hi
            else: o[y, x, 0] = lo; o[y, x, 1] = hi; o[y, x, 2] = min(max((hi - v) / (hi - lo), 0.), 1.)
    return o
@njit(parallel=True, **FM)
def _halfz(p):
    H, W = p.shape[0] // 2, p.shape[1] // 2; o = np.empty((H, W, 2), np.float32)
    for y in prange(H):
        for x in range(W): o[y, x, 0] = min(p[2*y, 2*x, 0], p[2*y+1, 2*x, 0], p[2*y, 2*x+1, 0], p[2*y+1, 2*x+1, 0]); o[y, x, 1] = max(p[2*y, 2*x, 1], p[2*y+1, 2*x, 1], p[2*y, 2*x+1, 1], p[2*y+1, 2*x+1, 1])
    return o
@njit(parallel=True, **FM)
def _up(V, Z, P):
    """V (h,w,2,4) half-res snapshots -> (H,W,4) + mask of pixels that need their own march."""
    H, W = P.shape[:2]; h, w = Z.shape[:2]; o = np.zeros((H, W, 4), np.float32); bad = np.zeros((H, W), np.uint8)
    for y in prange(H):
        fy = (y + .5) / 2 - .5; y0 = int(np.floor(fy)); fy -= y0
        for x in range(W):
            fx = (x + .5) / 2 - .5; x0 = int(np.floor(fx)); gx = fx - x0
            for L in range(2):
                cov = P[y, x, 2] if L == 0 else 1 - P[y, x, 2]
                if cov <= 1e-4: continue
                z = P[y, x, L]; ws = 0.; r0 = r1 = r2 = r3 = 0.
                for a in range(2):
                    for b in range(2):
                        wt = (fy if a else 1 - fy) * (gx if b else 1 - gx)
                        if wt < 1e-3: continue
                        i = min(max(y0 + a, 0), h - 1); j = min(max(x0 + b, 0), w - 1); zn = Z[i, j, 0]; zf = Z[i, j, 1]; f = -1.
                        if abs(z - zn) <= .05 * zn: f = 0.
                        elif abs(z - zf) <= .05 * zf: f = 1.
                        elif zn < z < zf and zf < 1.35 * zn: f = (z - zn) / (zf - zn)
                        elif z < zn:
                            if V[i, j, 0, 3] > .997 and V[i, j, 0, 0] < 2e-3: f = 0.
                        elif z > zf: f = 1. if zf >= .5 * INF else -1.
                        else:
                            if abs(V[i, j, 0, 3] - V[i, j, 1, 3]) + abs(V[i, j, 0, 0] - V[i, j, 1, 0]) < 4e-3: f = 1.
                        if f >= 0:
                            ws += wt; r0 += wt * (V[i, j, 0, 0] * (1 - f) + V[i, j, 1, 0] * f); r1 += wt * (V[i, j, 0, 1] * (1 - f) + V[i, j, 1, 1] * f); r2 += wt * (V[i, j, 0, 2] * (1 - f) + V[i, j, 1, 2] * f); r3 += wt * (V[i, j, 0, 3] * (1 - f) + V[i, j, 1, 3] * f)
                if ws < .45: bad[y, x] = 1
                else: q = cov / ws; o[y, x, 0] += q * r0; o[y, x, 1] += q * r1; o[y, x, 2] += q * r2; o[y, x, 3] += q * r3
    return o, bad
@njit(parallel=True, **FM)
def _despeck(o, d, P):
    """Pixels whose averaged depth fits no neighbour (sub-pixel gaps, wires against the sky) take the median volume of their neighbourhood."""
    H, W = d.shape; src = o.copy()
    for y in prange(1, H - 1):
        b = np.empty(9, np.float32)
        for x in range(1, W - 1):
            v = d[y, x]; k = 0
            if v <= 0: continue
            for j in range(-1, 2):
                for i in range(-1, 2):
                    if abs(d[y + j, x + i] - v) <= .04 * v: k += 1
            if k < 4:
                n0 = n1 = 0; al = P[y, x, 2]                        # both layers of an antialiased edge are present around it: its coverage is right, keep it
                if .02 < al < .98:
                    for j in range(-1, 2):
                        for i in range(-1, 2): q = d[y + j, x + i]; n0 += q > 0 and abs(q - P[y, x, 0]) <= .04 * P[y, x, 0]; n1 += (q <= 0 and P[y, x, 1] >= .5 * INF) or (q > 0 and abs(q - P[y, x, 1]) <= .04 * P[y, x, 1])
                if n0 >= 2 and n1 >= 2: continue
                for c in range(4):
                    m = 0
                    for j in range(-1, 2):
                        for i in range(-1, 2): b[m] = src[y + j, x + i, c]; m += 1
                    o[y, x, c] = np.sort(b)[4]
@functools.lru_cache(None)
def _blue(n=128):
    """Tileable blue-noise mask, uniform 0..1 (iterated high-pass + rank equalisation)."""
    a = np.random.default_rng(7).random((n, n)); f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]); hp = 1 - np.exp(-(f / .23) ** 2 * 1.4)
    for _ in range(40): a = np.real(np.fft.ifft2(np.fft.fft2(a - a.mean()) * hp)); a = (np.argsort(np.argsort(a.ravel())).reshape(n, n) + .5) / (n * n)
    return a.astype(np.float32)
def _ign(xy, t):
    """Per-pixel march offset: blue noise, re-shifted every 60 fps frame."""
    k = int(round(t * 60)); xy = np.asarray(xy).astype(np.int64); return _blue()[(xy[..., 1] + k * 47) % 128, (xy[..., 0] + k * 29) % 128]
def solve(out, cam, layer, t=0., half=None):
    """layer(D (n,3), Z (n,2) near/far limits, J (n,) jitter) -> (n,2,4) scatter rgb + transmittance. Returns (S (H,W,3), T (H,W,1))."""
    d = np.nan_to_num(np.asarray(out['depth'], np.float32)); H, W = d.shape; half = (W * H > 700_000) if half is None else half; P = _prep(d); f32 = lambda a: np.ascontiguousarray(a, np.float32)
    if half and H % 2 == 0 and W % 2 == 0:
        h, w = H // 2, W // 2; Z = _halfz(P); D = f32(cam.rays(w, h)).reshape(-1, 3); yx = np.mgrid[:h, :w]; J = _ign(np.stack([yx[1], yx[0]], -1).reshape(-1, 2), t); V = layer(D, Z.reshape(-1, 2), J).reshape(h, w, 2, 4); o, bad = _up(V, Z, P); iy, ix = np.nonzero(bad)
        if len(iy):
            D = f32(cam.rays(W, H)[iy, ix]); V = layer(D, f32(P[iy, ix, :2]), _ign(np.stack([ix, iy], -1), t)); a = P[iy, ix, 2][:, None]; o[iy, ix] = V[:, 0] * a + V[:, 1] * (1 - a)
        solve.bad = len(iy) / (H * W)
    else:
        yx = np.mgrid[:H, :W]; V = layer(f32(cam.rays(W, H)).reshape(-1, 3), f32(P[..., :2]).reshape(-1, 2), _ign(np.stack([yx[1], yx[0]], -1).reshape(-1, 2), t)); a = P[..., 2].reshape(-1, 1); o = (V[:, 0] * a + V[:, 1] * (1 - a)).reshape(H, W, 4)
    _despeck(o, d, P); return o[..., :3], o[..., 3:]
def put(out, rgb):
    """Same render dict with a new rgb (chain effects)."""
    return dict(out, rgb=rgb)
def _pix(out, cam): return 36. / cam.focal / max(out['depth'].shape)

# ============================================================ puff engine
# puff row: 0-2 centre | 3-11 world->unit-sphere 3x3 | 12 sigma (1/m) | 13 displacement amp | 14 edge | 15-17 noise offset | 18 smallest semi-axis (m) | 19 noise freq | 20 heat | 21 bounding radius | 22 march step (m)
NP = 23
@njit(**FM)
def _bin(P, lo, cell, dim):
    """CSR list of puffs per grid cell (sphere/box overlap)."""
    n = dim[0] * dim[1] * dim[2]; cnt = np.zeros(n + 1, np.int64); mn = np.full(n, 1e9, np.float32)
    for ps in range(2):
        if ps == 1:
            acc = 0
            for i in range(n): c = cnt[i]; cnt[i] = acc; acc += c
            cnt[n] = acc; idx = np.empty(max(acc, 1), np.int32); cur = cnt.copy()
        for q in range(len(P)):
            r = P[q, 21]; a = [0, 0, 0]; b = [0, 0, 0]
            for k in range(3): a[k] = max(int((P[q, k] - r - lo[k]) / cell), 0); b[k] = min(int((P[q, k] + r - lo[k]) / cell), dim[k] - 1)
            for i in range(a[0], b[0] + 1):
                for j in range(a[1], b[1] + 1):
                    for l in range(a[2], b[2] + 1):
                        s = 0.; X = lo[0] + (i + .5) * cell - P[q, 0]; Y = lo[1] + (j + .5) * cell - P[q, 1]; Z = lo[2] + (l + .5) * cell - P[q, 2]
                        for k in (3, 6, 9): e = max(abs(P[q, k] * X + P[q, k+1] * Y + P[q, k+2] * Z) - .5 * cell * (abs(P[q, k]) + abs(P[q, k+1]) + abs(P[q, k+2])), 0.); s += e * e
                        if s < 1:
                            m = (i * dim[1] + j) * dim[2] + l
                            if ps == 0: cnt[m] += 1; mn[m] = min(mn[m], P[q, 22])
                            else: idx[cur[m]] = q; cur[m] += 1
    return cnt, idx, mn
@njit(inline='always', **FM)
def _rho(x, y, z, fp, P, a, b, idx, T, det, sat):
    """Density at a point from puffs idx[a:b]. fp = footprint (m) that limits octaves. -> rho, distance to nearest puff, cavity 0..1, heat"""
    rho = 0.; dist = 1e9; cav = 0.; heat = 0.
    for m in range(a, b):
        q = idx[m]; X = x - P[q, 0]; Y = y - P[q, 1]; Z = z - P[q, 2]; u = P[q, 3] * X + P[q, 4] * Y + P[q, 5] * Z; v = P[q, 6] * X + P[q, 7] * Y + P[q, 8] * Z; w = P[q, 9] * X + P[q, 10] * Y + P[q, 11] * Z; r2 = u*u + v*v + w*w
        if r2 >= 1:
            e = (np.sqrt(r2) - 1) * P[q, 18]
            if e < dist: dist = e
            continue
        base = 1 - np.sqrt(r2); amp = P[q, 13]; R = P[q, 18]; ed = max(P[q, 14], 2.2 * fp / R); f = P[q, 19]; cv = 1.
        u = u * f + P[q, 15]; v = v * f + P[q, 16]; w = w * f + P[q, 17]; n = _tri(T, u, v, w, 1); d = base - amp * (1 - n); cv = n
        if d > -.35 * amp:
            lod = R / (f * fp) * det   # tile size in footprints; octave fades in between 2 and 4 footprints per cell
            w2 = min(lod / 50. - 1., 1.); w3 = min(lod / 180. - 1., 1.)
            if w2 > 0 and d < ed * 2.5:
                n2 = _tri(T, u * 3.1 + .37, v * 3.1 + .11, w * 3.1 + .71, 2); d -= w2 * amp * .28 * (1 - n2); cv += w2 * .4 * (n2 - cv)
                if w3 > 0 and d > -.12 * amp:
                    n3 = _tri(T, u * 11.3 + .17, v * 11.3 + .61, w * 11.3 + .29, 2); d -= w3 * amp * .09 * (1 - n3); cv += w3 * .25 * (n3 - cv)
        if d > 0:
            s = d / ed; s = 1. if s > 1 else s * s * (3 - 2 * s); s *= P[q, 12] * (.35 + .65 * n); rho += s; cav += s * cv; heat += s * P[q, 20]
            if rho > sat: break   # opaque within this step
        else: dist = min(dist, -d * R * .45)
    if rho > 1e-9: cav /= rho; heat /= rho
    return rho, dist, cav, heat
@njit(parallel=True, **FM)
def _voxel(P, lo, cell, dim, cs, idx, T, vlo, vs, vd):
    o = np.zeros((vd[0], vd[1], vd[2]), np.float32)
    for i in prange(vd[0]):
        x = vlo[0] + (i + .5) * vs; ci = int((x - lo[0]) / cell)
        if ci < 0 or ci >= dim[0]: continue
        for j in range(vd[1]):
            y = vlo[1] + (j + .5) * vs; cj = int((y - lo[1]) / cell)
            if cj < 0 or cj >= dim[1]: continue
            for k in range(vd[2]):
                z = vlo[2] + (k + .5) * vs; ck = int((z - lo[2]) / cell)
                if ck < 0 or ck >= dim[2]: continue
                m = (ci * dim[1] + cj) * dim[2] + ck
                if cs[m] < cs[m + 1]: o[i, j, k] = _rho(x, y, z, vs, P, cs[m], cs[m + 1], idx, T, 1., 1e9)[0]
    return o
@njit(nogil=True, **FM)
def _sweepk(r, s1, s2, L):
    """Optical depth accumulated along axis 0 (index 0 = side the light comes from); s1,s2 = lateral drift in voxels per slab. Single thread: directions run concurrently."""
    n, a, b = r.shape; o = np.zeros((n, a, b), np.float32); k0 = int(np.floor(-s2)); fz = np.float32(-s2 - k0); gz = np.float32(1 - fz); hL = np.float32(.5 * L); ka = max(0, -k0); kb = min(b, b - 1 - k0); j0 = int(np.floor(-s1)); fy = np.float32(-s1 - j0)
    for i in range(1, n):
        for j in range(a):
            R = o[i, j]
            for q in range(2):
                jj = j + j0 + q
                if 0 <= jj < a:
                    w = fy if q else 1 - fy; A = o[i - 1, jj]; B = r[i - 1, jj]
                    for k in range(ka, kb): R[k] += w * (gz * (A[k + k0] + hL * B[k + k0]) + fz * (A[k + k0 + 1] + hL * B[k + k0 + 1]))
            C = r[i, j]
            for k in range(b): R[k] += hL * C[k]
    return o
def _sweep(rho, to, vs):
    """Optical depth from every voxel towards direction `to`."""
    to = np.asarray(to, float); a = int(np.abs(to).argmax()); o = [a] + [k for k in range(3) if k != a]; r = rho.transpose(o); r = r[::-1] if to[a] > 0 else r; k = abs(to[a]); od = _sweepk(np.ascontiguousarray(r), -to[o[1]] / k, -to[o[2]] / k, vs / k); od = od[::-1] if to[a] > 0 else od; return od.transpose(np.argsort(o))
@njit(inline='always', **FM)
def _hg(c, k): q = 1 + k*k - 2*k*c; return .0795775 * (1 - k*k) / (q * np.sqrt(q))
@njit(inline='always', **FM)
def _smp(G, x, y, z, c):
    """Clamped trilinear on (nx,ny,nz,2) light volume, voxel units (centre = .5)."""
    a, b, d = G.shape[:3]; x = min(max(x - .5, 0.), a - 1.001); y = min(max(y - .5, 0.), b - 1.001); z = min(max(z - .5, 0.), d - 1.001); i = int(x); j = int(y); k = int(z); x -= i; y -= j; z -= k; w = 1 - z
    return ((G[i, j, k, c] * w + G[i, j, k+1, c] * z) * (1 - y) + (G[i, j+1, k, c] * w + G[i, j+1, k+1, c] * z) * y) * (1 - x) + ((G[i+1, j, k, c] * w + G[i+1, j, k+1, c] * z) * (1 - y) + (G[i+1, j+1, k, c] * w + G[i+1, j+1, k+1, c] * z) * y) * x
@njit(parallel=True, **FM)
def _march(O, D, Z, J, P, lo, cell, dim, cs, idx, mn, T, G, vlo, vs, sun, E, sky, gnd, alb, LT, K):
    """K: 0 pixel angle | 1 g forward | 2 g back | 3 lobe mix | 4 ms attenuation | 5 cavity strength | 6 step (fraction of puff radius) | 7 min step | 8 density gain | 9 haze density | 10-12 haze rgb | 13 light extinction | 14 ground y | 15 ambient ground height | 16 detail octave gain | 17 T cut | 18 weight ratio of successive scattering orders
    Z (n,3) sorted-independent limits -> V (n,3,4)."""
    n = len(D); V = np.empty((n, 3, 4), np.float32); nl = len(LT)
    for r in prange(n):
        dx = D[r, 0]; dy = D[r, 1]; dz = D[r, 2]; t0 = 0.; t1 = max(Z[r, 0], Z[r, 1])
        for k in range(3):
            q = D[r, k]; q = q if abs(q) > 1e-9 else 1e-9; a = (lo[k] - O[k]) / q; b = (lo[k] + dim[k] * cell - O[k]) / q
            if a > b: a, b = b, a
            t0 = max(t0, a); t1 = min(t1, b)
        S0 = S1 = S2 = 0.; Tr = 1.; c = dx * sun[0] + dy * sun[1] + dz * sun[2]; ph0 = K[3] * _hg(c, K[1]) + (1 - K[3]) * _hg(c, K[2]); ph1 = K[3] * _hg(c, K[1] * .6) + (1 - K[3]) * _hg(c, K[2] * .6); ph2 = K[3] * _hg(c, K[1] * .3) + (1 - K[3]) * _hg(c, K[2] * .3); ph3 = .0795775; done0 = done1 = done2 = False; t = t0; ms = K[18]; msn = 4.2 / (1 + ms + ms * ms + ms * ms * ms)
        first = True; ramp = .4
        while t < t1 and Tr > K[17]:
            x = O[0] + dx * t; y = O[1] + dy * t; z = O[2] + dz * t; ci = int((x - lo[0]) / cell); cj = int((y - lo[1]) / cell); ck = int((z - lo[2]) / cell); ci = min(max(ci, 0), dim[0]-1); cj = min(max(cj, 0), dim[1]-1); ck = min(max(ck, 0), dim[2]-1); m = (ci * dim[1] + cj) * dim[2] + ck
            if cs[m] == cs[m + 1]:   # empty cell: jump to its exit
                ex = 1e9
                for k, cc, p, q in ((0, ci, x, dx), (1, cj, y, dy), (2, ck, z, dz)):
                    if abs(q) > 1e-9: e = (lo[k] + (cc + (1 if q > 0 else 0)) * cell - p) / q; ex = min(ex, e)
                ds = max(ex, 0.) + 1e-3 * cell; first = True
            else:
                ds = max(mn[m] * K[6], K[7], t * K[0] * 1.6) * (2. - 1.2 * Tr) * ramp   # short steps when entering density, longer once it is opaque
                if first: ds *= .15 + .85 * J[r]; first = False
            for k in range(3):
                if t < Z[r, k] < t + ds: ds = Z[r, k] - t + 1e-5
            if cs[m] < cs[m + 1]:
                h = t + .5 * ds; x = O[0] + dx * h; y = O[1] + dy * h; z = O[2] + dz * h; rho, dist, cav, heat = _rho(x, y, z, h * K[0], P, cs[m], cs[m + 1], idx, T, K[16] if Tr > .4 else K[16] * .3, 4. / (ds * K[8]))
                if rho <= 0:
                    if dist < 1e8: ds = max(ds, min(dist * .9, cell))
                    ramp = .4
                    for k in range(3):
                        if t < Z[r, k] < t + ds: ds = Z[r, k] - t + 1e-5
                else:
                    ramp = min(ramp * 1.45, 1.); rho *= K[8]; vx = (x - vlo[0]) / vs; vy = (y - vlo[1]) / vs; vz = (z - vlo[2]) / vs; od = _smp(G, vx, vy, vz, 0) * K[8]; sv = _smp(G, vx, vy, vz, 1); cv = 1 - K[5] * (1 - cav); od += K[5] * 2.2 * (1 - cav) ** 2
                    e0 = np.exp(-od); a = K[4]; e1 = np.exp(-a * od); e2 = np.exp(-a * a * od); e3 = np.exp(-a * a * a * od); hz = 1. / (1. + max(y - K[14], 0.) / K[15]); att = np.exp(-rho * ds); w = Tr * (1 - att); A = np.exp(-K[9] * h); sv2 = sv * cv * (.55 + .6 * cv); l0 = l1 = l2 = 0.;
                    for q in range(nl):
                        X = LT[q, 0] - x; Y = LT[q, 1] - y; W = LT[q, 2] - z; d2 = X*X + Y*Y + W*W; u = np.exp(-K[13] * np.sqrt(d2)) * (.4 + .6 * cv) / (d2 + LT[q, 3] ** 2); l0 += u * LT[q, 4]; l1 += u * LT[q, 5]; l2 += u * LT[q, 6]
                    for k in range(3):
                        al = alb[k]; al2 = al * al; L = E[k] * (al * ph0 * e0 + al2 * ms * ph1 * e1 + al2 * al * ms * ms * ph2 * e2 + al2 * al2 * ms * ms * ms * ph3 * e3) * msn + al * (sky[k] * sv2 + gnd[k] * hz * cv)
                        L += al * (l0 if k == 0 else (l1 if k == 1 else l2)); L = L * A + K[10 + k] * (1 - A)
                        if k == 0: S0 += w * L
                        elif k == 1: S1 += w * L
                        else: S2 += w * L
                    Tr *= att
            t += ds
            if not done0 and t >= Z[r, 0]: V[r, 0, 0] = S0; V[r, 0, 1] = S1; V[r, 0, 2] = S2; V[r, 0, 3] = Tr; done0 = True
            if not done1 and t >= Z[r, 1]: V[r, 1, 0] = S0; V[r, 1, 1] = S1; V[r, 1, 2] = S2; V[r, 1, 3] = Tr; done1 = True
            if not done2 and t >= Z[r, 2]: V[r, 2, 0] = S0; V[r, 2, 1] = S1; V[r, 2, 2] = S2; V[r, 2, 3] = Tr; done2 = True
        # limits in front of the volume see nothing, limits behind see everything
        for k, dn in ((0, done0), (1, done1), (2, done2)):
            if not dn:
                if Z[r, k] <= t0: V[r, k, 0] = V[r, k, 1] = V[r, k, 2] = 0.; V[r, k, 3] = 1.
                else: V[r, k, 0] = S0; V[r, k, 1] = S1; V[r, k, 2] = S2; V[r, k, 3] = Tr
    return V
class Puffs:
    """Lit volume made of puffs. P (n,NP). Holds the light grid; .layer is a march closure for solve(); .shadow() darkens the plate."""
    def __init__(s, P, sun_dir, sun_rgb, sky_rgb, albedo, ground_rgb=(0, 0, 0), cell=None, vox=320, lights=(), occluders=(), g1=.72, g2=-.25, mix=.72, ms=.55, cavity=.8, step=.17, minstep=.012, gain=1., haze=0., haze_rgb=(0, 0, 0), light_k=.35, ground_y=-1e6, ground_h=2., detail=1., cut=.012, msw=.55, sky_dirs=5):
        s.P = P = np.ascontiguousarray(P, np.float32); s.n = len(P); s.sun = g.norm(np.asarray(sun_dir, float)); s.E = np.asarray(sun_rgb, float); s.sky = np.asarray(sky_rgb, float); f = lambda a: np.ascontiguousarray(a, np.float32)
        if not s.n: s.K = [0.] * 19; return   # nothing in the air: layer() still renders the `inside` gas
        r = P[:, 21:22]; lo = (P[:, :3] - r).min(0); hi = (P[:, :3] + r).max(0); ext = hi - lo; cell = cell or float(np.clip(np.median(r) * .55, ext.max() / 110, ext.max() / 8)); s.lo = f(lo - 1e-3); s.cell = float(cell); s.dim = np.maximum(np.ceil((ext + 2e-3) / cell), 1).astype(np.int64); s.T = _tex(); s.cs, s.idx, s.mn = _bin(P, s.lo, s.cell, s.dim)
        s.vs = float(max(ext.max() / vox, (np.prod(ext) / 5e6) ** (1 / 3))); s.vlo = f(lo - s.vs); vd = np.ceil(ext / s.vs).astype(np.int64) + 2; rho = _voxel(P, s.lo, s.cell, s.dim, s.cs, s.idx, s.T, s.vlo, s.vs, vd); blk = rho
        if len(occluders):   # capsules (a, b, radius) that throw shadow into the volume
            C = [np.arange(n) * s.vs + s.vs / 2 + o for n, o in zip(vd, s.vlo)]; Q = np.stack(np.meshgrid(*C, indexing='ij'), -1); blk = rho.copy()
            for a, b, rad in occluders: a = np.asarray(a, float); b = np.asarray(b, float); h = np.clip(((Q - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)[..., None]; blk[((Q - a - h * (b - a)) ** 2).sum(-1) < rad * rad] += 40 / rad
        dirs = [(0, 1, 0)] + [(np.cos(a) * .77, .64, np.sin(a) * .77) for a in (.6, 2.17, 3.74, 5.31)][:sky_dirs - 1]
        with ThreadPoolExecutor(4) as ex: od, *vis = ex.map(lambda q: _sweep(q[0], q[1], s.vs), [(blk, s.sun)] + [(rho, d) for d in dirs])
        vis = sum(np.exp(-.38 * v) for v in vis) / len(dirs)
        s.G = np.ascontiguousarray(np.stack([od, vis], -1), np.float32); s.alb = f(albedo); s.gnd = f(ground_rgb); s.LT = f(np.asarray(lights, float).reshape(-1, 7)); s.K = [0, g1, g2, mix, ms, cavity, step, minstep, gain, haze, *haze_rgb, light_k, ground_y, ground_h, detail, cut, msw]
    def layer(s, out, cam, inside=()):
        """March closure; `inside` = gas layers (plume_fx, plasma_fx) that sit inside this volume and are merged at their emission depth."""
        K = np.array([_pix(out, cam)] + s.K[1:], np.float32); O = np.asarray(cam.pos, np.float32); f = np.float32
        def run(D, Z, J):
            gas = [q(D, Z, J) for q in inside]; zp = np.full(len(D), INF, f); Sg = np.zeros((len(D), 2, 3), f); Tg = np.ones((len(D), 2, 1), f)
            if gas: w = [v[:, 1, :3].sum(1) + 1e-9 for v, _ in gas]; zp = (sum(a * z for a, (_, z) in zip(w, gas)) / sum(w)).astype(f); Sg = sum(v[..., :3] for v, _ in gas); Tg = np.prod([v[..., 3:] for v, _ in gas], 0)
            if not s.n: return np.concatenate([Sg, Tg], -1).astype(f)
            V = _march(O, D, np.c_[Z, zp].astype(f), J, s.P, s.lo, s.cell, s.dim, s.cs, s.idx, s.mn, s.T, s.G, s.vlo, s.vs, s.sun.astype(f), s.E.astype(f), s.sky.astype(f), s.gnd, s.alb, s.LT, K); r = V[:, :2].copy(); r[..., :3] += np.where(zp[:, None] < Z, V[:, 2:3, 3], V[:, :2, 3])[..., None] * Sg; r[..., 3:] *= Tg; return r
        return run
    def shadow(s, out, cam, strength=1., sky=None, rgb=None):
        """Darken lit surfaces of the plate by this volume's sun shadow + sky occlusion (contact shadow of the dust)."""
        rgb = np.asarray(out['rgb'] if rgb is None else rgb, np.float32)
        if not s.n: return rgb
        d = np.asarray(out['depth'], np.float32); H, W = d.shape; Pw = np.asarray(cam.pos) + cam.rays(W, H) * d[..., None]; a, b = _shade(s.G, s.vlo, s.vs, np.ascontiguousarray(Pw, np.float32), d, s.sun.astype(np.float32)); n = np.asarray(out['nrm'], np.float32); nl = np.clip(n @ s.sun, 0, 1); Es = s.E * nl[..., None]; Ek = np.asarray(s.sky if sky is None else sky) * np.pi * .8 + 1e-6; f = (Es * a[..., None] + Ek * b[..., None]) / (Es + Ek); return rgb * (1 - strength * (1 - f)).astype(np.float32)
@njit(parallel=True, **FM)
def _shade(G, vlo, vs, P, d, sun):
    H, W = d.shape; a = np.ones((H, W), np.float32); b = np.ones((H, W), np.float32); n0, n1, n2 = G.shape[:3]; hx = vlo[0] + n0 * vs; hy = vlo[1] + n1 * vs; hz = vlo[2] + n2 * vs
    for y in prange(H):
        for x in range(W):
            if d[y, x] <= 0: continue
            px = P[y, x, 0]; py = P[y, x, 1]; pz = P[y, x, 2]; tn = 0.; tf = 1e9; ins = True
            for p, q, l, h in ((px, sun[0], vlo[0], hx), (py, sun[1], vlo[1], hy), (pz, sun[2], vlo[2], hz)):
                q = q if abs(q) > 1e-9 else 1e-9; u = (l - p) / q; v = (h - p) / q
                if u > v: u, v = v, u
                tn = max(tn, u); tf = min(tf, v); ins &= l <= p <= h
            if tn < tf: a[y, x] = np.exp(-_smp(G, (px + sun[0] * tn - vlo[0]) / vs, (py + sun[1] * tn - vlo[1]) / vs, (pz + sun[2] * tn - vlo[2]) / vs, 0))
            if ins: b[y, x] = _smp(G, (px - vlo[0]) / vs, (py - vlo[1]) / vs, (pz - vlo[2]) / vs, 1)
    return a, b
def make_puffs(C, R, sigma, seed3, amp=.55, edge=.18, rot=None, freq=.62, heat=0.):
    """Vectorised puff rows. C (n,3); R (n,) or (n,3) semi-axes in the local frame `rot` (n,3,3 rows = local axes)."""
    n = len(C); R = np.asarray(R, float); R = np.repeat(R[:, None], 3, 1) if R.ndim == 1 else R; rot = np.broadcast_to(np.eye(3), (n, 3, 3)) if rot is None else rot; P = np.zeros((n, NP), np.float32); P[:, :3] = C; P[:, 3:12] = (rot / R[:, :, None]).reshape(n, 9); P[:, 12] = sigma; P[:, 13] = amp; P[:, 14] = edge; P[:, 15:18] = seed3; P[:, 18] = R.min(1); P[:, 19] = freq; P[:, 20] = heat; P[:, 21] = R.max(1); P[:, 22] = R.min(1) * np.clip(np.asarray(edge) / .15, 1, 2.2); return P
def _axrot(ax, a):
    """(n,3) unit axes, (n,) angles -> (n,3,3)."""
    c = np.cos(a)[:, None, None]; s_ = np.sin(a)[:, None, None]; K = np.zeros((len(ax), 3, 3)); K[:, 0, 1] = -ax[:, 2]; K[:, 0, 2] = ax[:, 1]; K[:, 1, 0] = ax[:, 2]; K[:, 1, 2] = -ax[:, 0]; K[:, 2, 0] = -ax[:, 1]; K[:, 2, 1] = ax[:, 0]; return np.eye(3) + s_ * K + (1 - c) * (K @ K)
@functools.lru_cache(None)
def _table(tag, n=8192, m=16): return rng('vol_' + tag).random((n, m)).astype(np.float32)
def comp(out, S, T, rgb=None): return (np.asarray(out['rgb'] if rgb is None else rgb, np.float32) * T + S).astype(np.float32)

# ============================================================ landing / lift-off dust
def impinge(e, ground_y, t):
    """Emitter -> (impingement point, tilt vector, distance, strength 0..1, radius)."""
    if not isinstance(e, dict): e = dict(zip(('pos', 'dir', 'radius', 'throttle', 'vel'), e))
    c = lambda k, d: (e[k](t) if callable(e.get(k)) else e.get(k, d)); p = np.asarray(c('pos', None), float); v = np.asarray(c('vel', (0, 0, 0)), float)
    if not callable(e['pos']): p = p + v * (t - e.get('tref', t))
    d = g.norm(np.asarray(c('dir', (0, -1, 0)), float)); th = float(c('throttle', 1.)); r = float(c('radius', .15)); h = (p[1] - ground_y) / max(-d[1], .05); on = d[1] < -.1 and e.get('t0', -1e9) <= t <= e.get('t1', 1e9)
    return p + d * h, d * [1, 0, 1], h, (th if on else 0.) / (1 + (h / (e.get('reach', 38.) * r + 1e-6)) ** 2), r
def dust_puffs(emitters, ground_y, t, rate=560, life=6., speed=15., reach=2.8, size=.85, sigma=7., height=1.4, wind=(0., 0., 0.), burst=70, seed=0):
    """Puffs born on a fixed schedule at the moving impingement points and carried by the radial wall jet (closed form in age)."""
    E = [e if isinstance(e, dict) else dict(zip(('pos', 'dir', 'radius', 'throttle', 'vel'), e), tref=t) for e in emitters]; E = [dict(e, tref=e.get('tref', t)) for e in E]; ne = max(len(E), 1); W = np.asarray(wind, float); k = np.arange(int(np.ceil((t - life) * rate)), int(np.floor(t * rate)) + 1)
    if not len(E): return np.zeros((0, NP), np.float32)
    tau = k / rate + 1e-9; U = _table(f'dust{seed}')[k % 8192]; which = (U[:, 0] * ne).astype(int).clip(0, ne - 1)
    for i, e in enumerate(E):   # ignition front: a dense ring of small puffs
        if t - life < e.get('t0', -1e9) <= t: Ub = _table(f'burst{seed}{i}')[:int(burst)]; tau = np.r_[tau, e['t0'] + .16 * Ub[:, 0]]; U = np.r_[U, Ub]; which = np.r_[which, np.full(len(Ub), i)]; k = np.r_[k, np.arange(len(Ub))]
    dt = .05; knots = dt * np.arange(int(np.floor((t - life) / dt)), int(np.ceil(t / dt)) + 2); tab = np.zeros((len(knots), ne, 8))   # fixed global grid: puff origins never change between frames
    for i, q in enumerate(knots):
        for j, e in enumerate(E): p, d, h, s_, r = impinge(e, ground_y, q); tab[i, j] = [*p, *d, s_, r]
    f = np.clip((tau - knots[0]) / dt, 0, len(knots) - 1.001); i0 = f.astype(int); f = (f - i0)[:, None, None]; X = tab[i0] * (1 - f) + tab[i0 + 1] * f; sel = X[np.arange(len(k)), which]; C0 = sel[:, :3]; tilt = sel[:, 3:6]; st = sel[:, 6]; rad = sel[:, 7]; w = X[..., 6:7] + 1e-6; cen = (X[..., :3] * w).sum(1) / w.sum(1)
    ton = np.array([e.get('t0', -1e9) for e in E])[which]; toff = np.array([e.get('t1', 1e9) for e in E])[which]; ok = (tau >= ton) & (tau <= toff) & (st > .02); a = t - tau; lf = life * (.16 + .84 * U[:, 15] ** 1.5); ok &= (a > 0) & (a < lf); U = U[ok]; C0, tilt, st, rad, cen, a, k, lf = (x[ok] for x in (C0, tilt, st, rad, cen, a, k, lf))
    if not len(a): return np.zeros((0, NP), np.float32)
    ph = 2 * np.pi * U[:, 1]; own = np.c_[np.cos(ph), 0 * ph, np.sin(ph)]; q = C0 + own * rad[:, None] * 4 - cen; q[:, 1] = 0; dr = g.norm(own * .55 + g.norm(q) * .6 * np.clip(np.linalg.norm(q, axis=1, keepdims=True), 0, 1) + tilt * 1.6); spread = np.linalg.norm(cen - C0, axis=1); s = np.sqrt(st); vr = speed * s * (.30 + .85 * U[:, 2]); Lr = reach * (.7 + .6 * U[:, 3]) * (.6 + .4 * s)
    r = rad * 3 + Lr * np.log1p(vr * a / Lr); fr = r / (Lr * 2.5); T_ = np.c_[-dr[:, 2], 0 * a, dr[:, 0]]
    sheet = U[:, 4] < .45; veil = U[:, 4] > .93   # fast ground-hugging streaks | billowing roll-up | thin haze that ties them together
    R = size * (.16 + .078 * r + .23 * np.sqrt(a)) * (.42 + 1.05 * U[:, 5] ** 1.7); front = smooth(vr / speed, .3, 1.) ; up = height * U[:, 6] ** 2.4 * (1 - np.exp(-a / 1.6)) * (.25 + .75 * np.minimum(fr, 1)) * s
    Cc = C0 + dr * r[:, None] + W * (a - .8 * (1 - np.exp(-a / .8)))[:, None] * np.clip(.4 + up / height, 0, 1)[:, None]; Cc[:, 1] = ground_y + R * (.12 + .5 * U[:, 7] + .25 * front) + up
    wob = np.stack([np.sin(a * (1.1 + U[:, 8 + j]) + 6.28 * U[:, 9 + j]) for j in range(3)], 1) * R[:, None] * .22; Cc += wob * [1, .35, 1]
    fade = smooth(a, 0, .07) * (1 - smooth(a / lf, .5, 1.)); sg = sigma * s * fade * np.maximum(R / (.3 * size), .6) ** -.62
    Rx = np.stack([R * 1.25, R * .92, R], 1); amp = np.full(len(a), .66); edge = .10 + .10 * np.minimum(a / life, 1); sh = sheet; freq = .46 + .22 * U[:, 14]
    Rx[sh] = np.c_[R[sh] * 2.6 + .25 * size, R[sh] * .34, R[sh] * .7]; Cc[sh, 1] = ground_y + Rx[sh, 1] * (.2 + 1.2 * U[sh, 6]); sg = np.where(sh, sg * .5 * (1 - smooth(a / life, .12, .5)), sg); amp = np.where(sh, .85, amp); edge = np.where(sh, .5, edge)
    old = smooth(a / life, .28, .95); Rx *= (1 + .7 * old)[:, None]; sg = sg * (1 - .86 * old); edge = edge + .6 * old; amp = amp - .14 * old   # ageing puffs spread, thin out and lose their cauliflower edge
    Rx[veil] *= [1.9, 1.1, 1.9]; sg = np.where(veil, sg * .07, sg); edge = np.where(veil, .8, edge); amp = np.where(veil, .5, amp)
    up_ = np.array([0, 1., 0]); F = np.stack([dr, np.broadcast_to(up_, dr.shape), T_], 1)   # rows: radial, up, tangent
    ang = -np.where(sh | veil, 0, 1.) * (.5 * (r - rad * 3) / np.maximum(R, .2) * .55 + 1.2 * (U[:, 10] - .5)); rot = np.einsum('nij,njk->nik', _axrot(np.broadcast_to([0, 0, 1.], (len(a), 3)), ang), F)
    P = make_puffs(Cc, Rx, sg, U[:, 11:14] * 1. + [[0, 0, 0]], amp, edge, rot, freq); keep = sg > .02; return P[keep]
def dust(out, cam, emitters, ground_y=0., sun_dir=(.5, .5, .5), sun_rgb=(10, 9, 7), sky_rgb=(.4, .4, .5), t=0., albedo=(.78, .60, .44), ground_rgb=None, lights=(), occluders=(), inside=(), shadow=.85, half=None, puffs=None, engine=None, **kw):
    """Radial landing / lift-off dust. emitters: [(pos, dir, radius, throttle[, vel])] or dicts with pos/dir/throttle as values or callables of
    time + t0/t1 ignition/cut-off + vel (the puff history follows the moving impingement point). sun_rgb = irradiance, sky_rgb = mean sky radiance.
    lights: [(x,y,z,soft_radius,r,g,b)] engine glow (see plume_lights); occluders: capsules [(a,b,r)] of the ship casting shadow into the dust; inside: [plume_fx(...)]."""
    ek = {k: kw.pop(k) for k in list(kw) if k in ('g1', 'g2', 'mix', 'ms', 'msw', 'cavity', 'step', 'minstep', 'gain', 'haze', 'haze_rgb', 'light_k', 'detail', 'vox', 'cell', 'ground_h', 'cut')}
    P = dust_puffs(emitters, ground_y, t, **kw) if puffs is None else puffs; alb = np.asarray(albedo, float); sun_dir = g.norm(np.asarray(sun_dir, float)); gr = alb * (np.asarray(sun_rgb) * max(sun_dir[1], 0) / np.pi + np.asarray(sky_rgb)) * .30 if ground_rgb is None else ground_rgb
    v = engine or Puffs(P, sun_dir, sun_rgb, sky_rgb, albedo, gr, lights=lights, occluders=occluders, ground_y=ground_y, **ek); rgb = v.shadow(out, cam, shadow) if shadow else np.asarray(out['rgb']); S, T = solve(out, cam, v.layer(out, cam, inside), t, half); return comp(out, S, T, rgb)

@functools.lru_cache(8)
def _hdri_light(path, scale, yaw):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32); im = cv2.resize(im, (1024, 512), interpolation=cv2.INTER_AREA) * scale; H, W = im.shape[:2]; u = (np.arange(W) + .5) / W; v = (np.arange(H) + .5) / H; ph, th = np.meshgrid(u * 2 * np.pi, v * np.pi); d = np.stack([np.sin(ph) * np.sin(th), np.cos(th), -np.cos(ph) * np.sin(th)], -1); dw = np.sin(th) * (np.pi / H) * (2 * np.pi / W); l = im.mean(-1); k = np.unravel_index((cv2.GaussianBlur(l, (0, 0), 3) * (d[..., 1] > -.05)).argmax(), l.shape); c = d @ d[k]; m = c > np.cos(np.radians(6)); ring = (c > np.cos(np.radians(14))) & ~m; bg = im[ring].mean(0); E = ((im[m] - bg).clip(0) * dw[m][:, None]).sum(0); s = g.norm((d[m] * (l[m] * dw[m])[:, None]).sum(0)); up = (d[..., 1] > 0) & ~m; sky = (im[up] * dw[up][:, None]).sum(0) / dw[up].sum(); return g.R('y', yaw)[:3, :3] @ s, E, sky
def hdri_light(path, scale=1., yaw=0.):
    """(to_sun, sun irradiance rgb, mean sky radiance rgb) measured from an equirect HDRI, same yaw/scale as Scene.hdri."""
    return tuple(np.array(a) for a in _hdri_light(path, scale, yaw))

# ============================================================ cumulus layer
def cloud_puffs(cam, base=-160., thick=260., cell=430., size=230., coverage=.72, travel=(0, 0, 0), t=0., dist=3200., sigma=.075, wisps=1., seed=0, pix_aspect=.5625, clear=26.):
    """World-locked cumulus field in cloud space (= world + travel). Every lattice cell owns one hashed cloud made of ~70 puffs; plus small scud/wisps near the camera."""
    tr = np.asarray(travel, float); o = np.asarray(cam.pos, float) + tr; F = g.norm(cam.f); half = np.radians(cam.fov() / 2) * 1.05; th = np.tan(half); m = int(np.ceil(dist / cell)) + 1; ij = np.stack(np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing='ij'), -1).reshape(-1, 2) + np.floor(o[[0, 2]] / cell).astype(int); U = _table(f'cloud{seed}'); row = lambda q, k: U[(q[:, 0] * 7349 + q[:, 1] * 9151 + k) % 8192]
    def vis(C, R, dmax): q = C - np.asarray(cam.pos); z = q @ F; x = np.abs(q @ cam.r); y = np.abs(q @ cam.u); return (z > -R) & (np.linalg.norm(q, axis=1) - R < dmax) & (x < np.maximum(z, 0) * th * pix_aspect * 1.05 + R * 1.6) & (y < np.maximum(z, 0) * th + R * 1.6)
    h = row(ij, 0); ij = ij[h[:, 0] < coverage]; h = row(ij, 0); c = (ij + .5 + (h[:, 1:3] - .5) * .9) * cell; S = size * (.45 + 1.0 * h[:, 3] ** 1.3); Hh = thick * (.35 + .75 * h[:, 4]) * (S / size) ** .7; rows = []
    n = 90; j = np.arange(n); ci = np.repeat(np.arange(len(ij)), n); u = U[(np.repeat(ij[:, 0] * 7349 + ij[:, 1] * 9151, n) + 13 + np.tile(j, len(ij)) * 5) % 8192]; big = np.tile(j < 16, len(ij)); s_ = S[ci]; H_ = Hh[ci]
    a = 2 * np.pi * u[:, 0]; lob = 1 + .28 * np.sin(a * 2 + 6.28 * h[ci, 5]) + .18 * np.sin(a * 3 + 6.28 * h[ci, 6]); rr = np.sqrt(u[:, 1]) * np.where(big, .55, .95); cap = np.maximum(1 - rr ** 2, 0) ** .8; ey = np.where(big, .35 * u[:, 2], u[:, 2] ** .65) * cap; R = s_ * np.where(big, .30 + .14 * u[:, 3], .09 + .17 * u[:, 3] ** 1.5) * (1 - .25 * ey); C = np.c_[c[ci, 0] + np.cos(a) * rr * s_ * lob, base + R * .62 + ey * H_, c[ci, 1] + np.sin(a) * rr * s_ * lob] - tr
    k = vis(C, R, dist); far = np.clip(1.15 - np.linalg.norm(C - np.asarray(cam.pos), axis=1) / dist, 0, .3) / .3; rows.append(make_puffs(C[k], np.c_[R, R * .82, R][k], sigma * far[k], u[k, 4:7] + t * .0015, np.where(big, .62, .50)[k], .12, None, .52 + .2 * u[k, 7]))
    if wisps:
        w = 34.; m = 7; q = np.stack(np.meshgrid(*[np.arange(-m, m + 1)] * 3, indexing='ij'), -1).reshape(-1, 3) + np.floor(o / w).astype(int); u = U[(q[:, 0] * 7349 + q[:, 1] * 3571 + q[:, 2] * 9151 + 77) % 8192]; C = (q + .5 + (u[:, 1:4] - .5)) * w - tr; R = 3.5 + 13 * u[:, 4] ** 2; d = np.linalg.norm(C - np.asarray(cam.pos) - F * 0, axis=1); k = (u[:, 0] < .10 * wisps) & vis(C, R, w * m) & (d > clear * .4 + R * 1.5); rot = _axrot(np.broadcast_to([0, 1., 0], (len(q), 3)), u[:, 6] * 6.28); rows.append(make_puffs(C[k], (np.c_[R * 2.4, R * .55, R])[k], .085 * (.3 + u[k, 5]), u[k, 8:11], .72, .6, rot[k], .55)); rows[-1][:, 22] *= .6
    return np.concatenate(rows)
def clouds(out, cam, sun_dir=(.5, .4, .7), sun_rgb=(12, 9.5, 7), sky_rgb=(.35, .42, .6), t=0., ground_rgb=(.16, .15, .16), haze=.00022, haze_rgb=(.72, .68, .68), lights=(), inside=(), half=None, puffs=None, albedo=(.985, .985, .99), **kw):
    """Cumulus layer the ship flies through. Heights are world metres; travel = distance flown (world vector added to cloud space, e.g. velocity*t)
    so the ship may stay near the origin. haze/haze_rgb = aerial perspective towards the horizon colour of the plate."""
    ek = {k: kw.pop(k) for k in list(kw) if k in ('g1', 'g2', 'mix', 'ms', 'msw', 'cavity', 'step', 'minstep', 'gain', 'light_k', 'detail', 'vox', 'cell_', 'ground_h', 'cut')}; ek = {**dict(g1=.80, g2=-.15, mix=.62, ms=.52, msw=.62, cavity=.62, ground_h=400., light_k=.06, step=.15), **ek}; H, W = out['depth'].shape
    P = cloud_puffs(cam, t=t, pix_aspect=W / max(H, W), **kw) if puffs is None else puffs; v = Puffs(P, sun_dir, sun_rgb, sky_rgb, albedo, ground_rgb, lights=lights, haze=haze, haze_rgb=haze_rgb, ground_y=float(kw.get('base', -160.)), **ek); S, T = solve(out, cam, v.layer(out, cam, inside), t, half); return comp(out, S, T)

# ============================================================ gas engine: rocket exhaust
PALETTES = dict(   # core | shear layer | cool edge/tail, linear rgb
    gold=((1., .87, .60), (1., .52, .13), (1., .23, .028)),
    amber=((1., .80, .48), (1., .42, .08), (1., .17, .018)),
    blue=((.82, .90, 1.), (.30, .50, 1.), (.16, .22, .95)),
    vacuum=((1., .93, .84), (.36, .52, 1.), (.20, .26, .85)),
    vacuum_gold=((1., .80, .46), (1., .50, .17), (.10, .16, .62)))
@njit(parallel=True, **FM)
def _plume(O, D, Z, J, Q, T, t, C, vac, pix):
    """Q rows: 0-2 pos | 3-5 axis | 6-8 u | 9-11 v | 12 R | 13 throttle | 14 seed | 15 length (R) | 16 outer radius at the end (R) | 17 core length (R) | 18 brightness | 19 shock strength | 20 turbulence -> V (n,2,4), emission depth (n,)"""
    n = len(D); V = np.zeros((n, 2, 4), np.float32); zm = np.full(n, INF, np.float32)
    for r in prange(n):
        V[r, 0, 3] = 1.; V[r, 1, 3] = 1.; ez = 0.; ew = 0.
        for q in range(len(Q)):
            R = Q[q, 12]; h = Q[q, 13]
            if h <= .003: continue
            ox = (O[0] - Q[q, 0]) / R; oy = (O[1] - Q[q, 1]) / R; oz = (O[2] - Q[q, 2]) / R; a0 = ox * Q[q, 3] + oy * Q[q, 4] + oz * Q[q, 5]; b0 = ox * Q[q, 6] + oy * Q[q, 7] + oz * Q[q, 8]; c0 = ox * Q[q, 9] + oy * Q[q, 10] + oz * Q[q, 11]
            a1 = D[r, 0] * Q[q, 3] + D[r, 1] * Q[q, 4] + D[r, 2] * Q[q, 5]; b1 = D[r, 0] * Q[q, 6] + D[r, 1] * Q[q, 7] + D[r, 2] * Q[q, 8]; c1 = D[r, 0] * Q[q, 9] + D[r, 1] * Q[q, 10] + D[r, 2] * Q[q, 11]   # everything below in nozzle radii, distance along the ray too
            L = Q[q, 15]; Rb = Q[q, 16]; A = b1*b1 + c1*c1 + 1e-9; B = b0*b1 + c0*c1; disc = B*B - A * (b0*b0 + c0*c0 - Rb*Rb)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = max((-B - disc) / A, 0.); s1 = (-B + disc) / A; aa = a1 if abs(a1) > 1e-7 else 1e-7; e0 = (-.35 - a0) / aa; e1 = (L - a0) / aa
            if e0 > e1: e0, e1 = e1, e0
            s0 = max(s0, e0); s1 = min(s1, e1); zn = Z[r, 0] / R; zf = Z[r, 1] / R; s1 = min(s1, zf)
            if s0 >= s1: continue
            s = s0; S0 = S1 = S2 = 0.; Tr = 1.; N0 = N1 = N2 = 0.; NT = 1.; snap = False; Lc = Q[q, 17]; sh = Q[q, 19]; tb = Q[q, 20]; sd = Q[q, 14]; first = True; flick = Q[q, 18]
            grow = (Rb - 1) / L if vac else (Rb - 1.6) / L
            while s < s1:
                x = a0 + a1 * s; y = b0 + b1 * s; z = c0 + c1 * s; rho = np.sqrt(y*y + z*z); xp = max(x, 0.); ro = 1.02 + grow * xp if vac else 1.02 + .55 * (1 - np.exp(-xp / 1.6)) + grow * xp
                ds = .035 + .055 * ro if not vac else .10 * (1 + .12 * xp + .2 * rho)
                ds = max(ds, pix * s * 1.2)
                if rho > ro * 1.02: ds = max(ds, (rho - ro) * .75)
                if first: ds *= .1 + .9 * J[r]; first = False
                if s < zn < s + ds: ds = zn - s + 1e-5
                if s + ds > s1: ds = s1 - s + 1e-6
                m = s + .5 * ds; x = a0 + a1 * m; y = b0 + b1 * m; z = c0 + c1 * m; rho = np.sqrt(y*y + z*z); xp = max(x, 0.); ro = 1.02 + grow * xp if vac else 1.02 + .55 * (1 - np.exp(-xp / 1.6)) + grow * xp; e = 0.; k0 = k1 = k2 = 0.; ab = 0.
                if rho < ro and x > -.35:
                    if not vac:   # sonic jet expanding into thin air: smooth hot core with shock cells, streaky shear layer, ragged burning tail. Noise is stretched along the flow, as a real shutter sees it
                        w = min(xp / (.32 * L), 1.) * tb; sc = 1 / ro ** .7; tl = min(xp / L, 1.); U = x * (.018 + .016 * tl) - t * 3.1 + sd; bend = .16 * w * ro; y += bend * np.sin(xp * .21 - t * 61. + sd * 40.); z += bend * np.sin(xp * .17 - t * 53. + sd * 71.); rho = np.sqrt(y*y + z*z); vy = y * .20 * sc + sd * 3.1; vz = z * .20 * sc + sd * 1.7; n0 = _tri(T, U, vy, vz, 0) - .5; n1 = _tri(T, U * 2.3, vy * 2.6, vz * 2.6, 3) - .5; n2 = 1 - abs(2 * _tri(T, U * 2.2 + .3, vy * 3.1, vz * 3.1, 0) - 1); n2 *= n2 * (1 - .6 * tl)
                        rn = rho * (1 - w * (1.05 * n0 + .55 * n1)); g_ = rn / ro; fx = xp / Lc; lim = (1 - _ss(.74 - .34 * tl, 1., rho / ro)) * (1 - _ss(.42, .98, tl * (1 - 1.1 * n0 - .5 * n1) + .10 * g_))
                        ph = xp / 2.5 * (1 + .010 * xp); f = ph - np.floor(ph); amp = sh * np.exp(-ph * .26); f2 = f if f > .5 else f + 1.; qd = abs(f2 - 1.) * 2; dia = max(0., 1 - qd * 1.15 - rn * 1.35); dia = amp * dia ** 1.4; lin = .5 * amp * np.exp(-((rn - .80 * qd) / (.10 + .02 * ph)) ** 2) * (1 - _ss(.7, 1.1, rn))
                        rc = max(1.05 - .50 * fx, .28) * (1 + .16 * amp * np.cos(6.2832 * f)); core = np.exp(-1.9 * (rn / rc) ** 2) * np.exp(-(fx * 1.1) ** 1.5); shear = np.exp(-((g_ - .60) / .27) ** 2) * np.exp(-xp / (.42 * L)) * (.22 + 1.5 * n2); body = np.exp(-(g_ / .56) ** 2) * _ss(0., .22, xp / L) * np.exp(-(xp / (.60 * L)) ** 2.) * max(0., .36 + 2.3 * n0 + 1.2 * n1 + .20 * n2); cool = _ss(.12, .85, xp / L * .8 + g_ * .55 - .10); blue = np.exp(-((g_ - .80) / .26) ** 2) * np.exp(-xp / 5.5)
                        e = lim * (core * (1.9 + 1.7 * np.exp(-xp / 4.)) + 8.5 * dia * np.exp(-fx) + 1.1 * lin * core ** .5); m1 = lim * (.75 * core + .34 * shear); m_ = lim * (.62 * body + .16 * shear); b_ = .55 * lim * blue
                        k0 = e * C[0, 0] + m1 * C[1, 0] + m_ * (C[1, 0] * (1 - cool) + C[2, 0] * cool) + b_ * C[3, 0]; k1 = e * C[0, 1] + m1 * C[1, 1] + m_ * (C[1, 1] * (1 - cool) + C[2, 1] * cool) + b_ * C[3, 1]; k2 = e * C[0, 2] + m1 * C[1, 2] + m_ * (C[1, 2] * (1 - cool) + C[2, 2] * cool) + b_ * C[3, 2]; ab = .10 * body + .16 * core
                    else:
                        X = x + 1.15; rr2 = X*X + rho*rho; rr = np.sqrt(rr2); ct = X / rr; th = np.arctan2(rho, X); lim = .93; cp = max(np.cos(min(th / lim, 1.) * 1.5708), 0.); iv = 1 / rr
                        n0 = _tri(T, y * iv * .55 + sd, z * iv * .55 + sd * 1.3, rr * .012 - t * .7, 0) - .5; n1 = _tri(T, y * iv * 1.7 + sd, z * iv * 1.7, rr * .03 - t * 1.6, 3) - .5; st = max(0., 1 + tb * (1.1 * n0 + .8 * n1)); d = cp ** 1.7 / rr2 * 1.5
                        rb = 1 + 2.7 * (1 - np.exp(-xp / 5.5)); bs = np.exp(-((rho - rb) / (.07 + .10 * rb)) ** 2) * np.exp(-xp / 6.5) * sh; core = np.exp(-(rho / (.60 + .17 * xp)) ** 2 * 1.5) / (1 + .42 * xp) ** 2.2 * np.exp(-xp / 7.) ; ph = xp / 6.2; f = abs(ph - 1.); md = sh * np.exp(-(f * 5.) ** 2 - (rho / .9) ** 2)
                        e = core * 4.2 + md * .20; m_ = (d * 1.5 * st + bs * .20 * st); cool = min(rr / 14., 1.)
                        k0 = e * C[0, 0] + m_ * (C[1, 0] * (1 - cool) + C[2, 0] * cool); k1 = e * C[0, 1] + m_ * (C[1, 1] * (1 - cool) + C[2, 1] * cool); k2 = e * C[0, 2] + m_ * (C[1, 2] * (1 - cool) + C[2, 2] * cool)
                    fin = (1 - _ss(.72, 1., xp / L)) * flick * _ss(-.35, 0., x) * ds * Tr; k0 *= fin; k1 *= fin; k2 *= fin; S0 += k0; S1 += k1; S2 += k2; l = k0 + k1 + k2; ez += l * m * R; ew += l; Tr *= np.exp(-ab * ds)
                s += ds
                if not snap and s >= zn: N0 = S0; N1 = S1; N2 = S2; NT = Tr; snap = True
            if not snap and zn > s0: N0 = S0; N1 = S1; N2 = S2; NT = Tr
            V[r, 0, 0] += N0; V[r, 0, 1] += N1; V[r, 0, 2] += N2; V[r, 0, 3] *= NT; V[r, 1, 0] += S0; V[r, 1, 1] += S1; V[r, 1, 2] += S2; V[r, 1, 3] *= Tr
        if ew > 0: zm[r] = ez / ew
    return V, zm
@njit(parallel=True, **FM)
def _splash(O, D, Z, J, Q, T, t, C):
    """Radial wall jet of glowing gas where a plume meets the ground. Q rows: impact xyz | R | strength | seed | tilt x,z."""
    n = len(D); V = np.zeros((n, 2, 4), np.float32); zm = np.full(n, INF, np.float32)
    for r in prange(n):
        V[r, 0, 3] = 1.; V[r, 1, 3] = 1.; ew = 0.; ez = 0.
        for q in range(len(Q)):
            R = Q[q, 3]; h = Q[q, 4]; ox = (O[0] - Q[q, 0]) / R; oy = (O[1] - Q[q, 1]) / R; oz = (O[2] - Q[q, 2]) / R; dx = D[r, 0]; dy = D[r, 1]; dz = D[r, 2]; dy_ = dy if abs(dy) > 1e-6 else 1e-6; s0 = (3.2 - oy) / dy_; s1 = (-.6 - oy) / dy_
            if s0 > s1: s0, s1 = s1, s0
            A = dx*dx + dz*dz + 1e-9; B = ox*dx + oz*dz; disc = B*B - A * (ox*ox + oz*oz - 196.)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = max(max(s0, 0.), (-B - disc) / A); s1 = min(min(s1, (-B + disc) / A), Z[r, 1] / R); zn = Z[r, 0] / R
            if s0 >= s1: continue
            k = max(4, min(48, int((s1 - s0) / .22) + 1)); ds = (s1 - s0) / k; S0 = S1 = S2 = 0.; N0 = N1 = N2 = 0.
            for i in range(k):
                s = s0 + (i + .2 + .6 * J[r]) * ds; x = ox + dx * s; y = max(oy + dy * s, 0.); z = oz + dz * s; rg = np.sqrt(x*x + z*z) + 1e-6; cx = x / rg; cz = z / rg; n0 = _tri(T, cx * .55 + Q[q, 5], cz * .55 + y * .03, rg * .035 - t * 2.3, 0) - .5; n1 = _tri(T, cx * 1.9 + Q[q, 5], cz * 1.9 + y * .12, rg * .10 - t * 4.1, 1) - .5; hg = .30 + .11 * rg; bias = max(1 + .6 * (cx * Q[q, 6] + cz * Q[q, 7]), .2)
                f = np.exp(-(y / hg) ** 1.4) * np.exp(-rg / (2.5 * bias)) * h * max(0., .45 + 1.9 * n0 + 1.5 * n1); hot = np.exp(-(rg * rg) * .35 - y * 1.3) * h; top = 1 - _ss(1.6, 3.1, y); f *= top; hot *= top; c = min(rg / 7., 1.); w = ds * (1. if s < zn else 0.)
                k0 = hot * C[0, 0] * 1.2 + 1.05 * f * (C[1, 0] * (1 - c) + C[2, 0] * c); k1 = hot * C[0, 1] * 1.2 + 1.05 * f * (C[1, 1] * (1 - c) + C[2, 1] * c); k2 = hot * C[0, 2] * 1.2 + 1.05 * f * (C[1, 2] * (1 - c) + C[2, 2] * c)
                S0 += k0 * ds; S1 += k1 * ds; S2 += k2 * ds; N0 += k0 * w; N1 += k1 * w; N2 += k2 * w; l = (k0 + k1 + k2) * ds; ew += l; ez += l * s * R
            V[r, 0, 0] += N0; V[r, 0, 1] += N1; V[r, 0, 2] += N2; V[r, 1, 0] += S0; V[r, 1, 1] += S1; V[r, 1, 2] += S2
        if ew > 0: zm[r] = ez / ew
    return V, zm
f32_ = lambda a: np.asarray(a, np.float32)
def _palette(p):
    """(4,3): core | shear | tail | thin bluish sheath at the nozzle lip (default when a palette has three rows)."""
    C = np.asarray(PALETTES[p] if isinstance(p, str) else p, np.float32); return C if len(C) > 3 else np.r_[C, f32_([[.16, .26, 1.]])]
def _nozzles(nozzles, t, length, vac, brightness, shocks, turbulence, spread):
    Q = []
    for i, n in enumerate(nozzles):
        p, d, r, h = n[:4]; h = float(h); h = max(h, 0.); z = g.norm(np.asarray(d, float)); F = g.frame(z); u, v = F[:3, 0], F[:3, 1]; tt = t * 11.3 + i * 5.1; fl = 1 + .05 * np.sin(tt * 2.1) + .035 * np.sin(tt * 4.7 + 1) + .025 * np.sin(tt * 9.1 + 2)
        if vac: L = 46. * length * h ** .4; Rb = L * 1.36 * spread; Lc = 8.
        else: L = 40. * length * (.25 + .75 * h); Rb = 1.6 + L * .088 * spread; Lc = L * .42
        Q.append([*p, *z, *u, *v, r, h, (i * .37) % 1 + .1, L, Rb, Lc, brightness * fl * h ** .6, shocks, turbulence])
    return np.asarray(Q, np.float32).reshape(-1, 21)
def plume_fx(out, cam, nozzles, t=0., palette='gold', vacuum=False, length=1., brightness=1., shocks=1., turbulence=1., spread=1., ground_y=None, splash=1.):
    """Gas layer for `inside=` of dust()/clouds(). ground_y adds the glowing radial wall jet where the plume hits the ground (splash = its brightness)."""
    Q = _nozzles(nozzles, t, length, vacuum, brightness, shocks, turbulence, spread); T = _tex(); C = _palette(palette); O = np.asarray(cam.pos, np.float32); pix = _pix(out, cam); I = []
    if ground_y is not None and not vacuum:
        for i, (q, n) in enumerate(zip(Q, nozzles)):
            p, d, h, st, r = impinge((n[0], n[1], n[2], n[3]), ground_y, t); reach = q[15] * r * .75
            if st > 0 and h < reach: I.append([*p, r * (1 + .06 * h / r), st * brightness * splash * (1 - h / reach) ** .6, i * .37 + .2, d[0], d[2]])
    I = np.asarray(I, np.float32).reshape(-1, 8)
    def run(D, Z, J):
        V, z = _plume(O, D, Z, J, Q, T, t, C, bool(vacuum), pix)
        if len(I): U, y = _splash(O, D, Z, J, I, T, t, C); a = V[:, 1, :3].sum(1) + 1e-9; b = U[:, 1, :3].sum(1); z = np.where(b > 0, (z * a + y * b) / (a + b), z).astype(np.float32); V[..., :3] += U[..., :3] * V[..., 3:]
        return V, z
    return run
def plume(out, cam, nozzles, t=0., palette='gold', vacuum=False, half=None, **kw):
    """Rocket exhaust. nozzles=[(exit centre, exhaust direction, exit radius m, throttle 0..1)]. vacuum=True: under-expanded bluish plume
    (palette 'vacuum' or 'vacuum_gold'). length/brightness/shocks/turbulence/spread are multipliers."""
    f = plume_fx(out, cam, nozzles, t, palette, vacuum, **kw); S, T = solve(out, cam, lambda D, Z, J: f(D, Z, J)[0], t, half); return comp(out, S, T)
def plume_lights(nozzles, power=1., palette='gold', ground_y=None):
    """Point lights matching the plume -> [(x,y,z,soft radius,r,g,b)] for dust(lights=), relight() and Scene.ball (radiance = rgb/(pi r^2))."""
    C = _palette(palette); L = []
    for p, d, r, h, *_ in nozzles:
        p = np.asarray(p, float); d = g.norm(np.asarray(d, float)); I = 55. * power * h * r * r * (C[0] * .45 + C[1] * .55); s = r * 7
        if ground_y is not None and d[1] < -.1: s = min(s, (p[1] - ground_y) / -d[1] * .8)
        q = p + d * s; L.append((*q, r * 2.2, *(I * 4)))
    return np.asarray(L, np.float32).reshape(-1, 7)
@njit(parallel=True, **FM)
def _relit(P, N, A, d, L, wrap):
    H, W = d.shape; o = np.zeros((H, W, 3), np.float32)
    for y in prange(H):
        for x in range(W):
            if d[y, x] <= 0: continue
            for q in range(len(L)):
                a = L[q, 0] - P[y, x, 0]; b = L[q, 1] - P[y, x, 1]; c = L[q, 2] - P[y, x, 2]; r2 = a*a + b*b + c*c; ir = 1 / np.sqrt(r2 + 1e-9); nl = (N[y, x, 0] * a + N[y, x, 1] * b + N[y, x, 2] * c) * ir; nl = max((nl + wrap) / (1 + wrap), 0.); w = nl / (r2 + L[q, 3] ** 2) * .3183
                for k in range(3): o[y, x, k] += w * A[y, x, k] * L[q, 4 + k]
    return o
def relight(out, cam, lights, gain=1., wrap=.1, spec=.03):
    """Deferred (unshadowed) light of plumes/plasma on the rendered geometry, from alb/nrm/depth. Use when the scene was not lit by matching emitters."""
    d = np.asarray(out['depth'], np.float32); H, W = d.shape; f = lambda a: np.ascontiguousarray(a, np.float32); P = f(np.asarray(cam.pos) + cam.rays(W, H) * d[..., None]); return np.asarray(out['rgb'], np.float32) + gain * _relit(P, f(out['nrm']), f(np.asarray(out['alb']) + spec), d, f(lights), wrap)

# ============================================================ atmospheric entry: bow shock + ionised wake
PALETTES.update(entry=((1., .84, .58), (1., .40, .10), (.95, .16, .16)), entry_gold=((1., .84, .52), (1., .43, .085), (1., .17, .03)))
@njit(inline='always', **FM)
def _hullr(x, nl):
    x = min(max(x, 0.) / nl, 1.); return np.sqrt(x * (2 - x) + 1e-9)
@njit(inline='always', **FM)
def _shock(x, so, nl):
    """Shock radius at distance x behind the stagnation point (body radii)."""
    x = max(x + so, 0.); return _hullr(x, nl) * (1 + .4 * so) + so * .7 * min(x, 1.) + .155 * x * x / (x + 1.6)
@njit(parallel=True, **FM)
def _plasma(O, D, Z, J, F, p, T, t, C):
    """F rows (right, up, back) = axes in units of the local radius; p: 0-2 nose | 3 R | 4 length (R) | 5 strength | 6 standoff (R) | 7 body length (R) | 8 streaks | 9 wake | 10 nose length (R)."""
    n = len(D); V = np.zeros((n, 2, 4), np.float32); zm = np.full(n, INF, np.float32); R = p[3]; L = p[4]; so = p[6]; BL = p[7]; nl = p[10]; Rm = _shock(L, so, nl) * 1.04
    for r in prange(n):
        V[r, 0, 3] = 1.; V[r, 1, 3] = 1.; u0 = (O[0] - p[0]) * F[0, 0] + (O[1] - p[1]) * F[0, 1] + (O[2] - p[2]) * F[0, 2]; v0 = (O[0] - p[0]) * F[1, 0] + (O[1] - p[1]) * F[1, 1] + (O[2] - p[2]) * F[1, 2]; x0 = (O[0] - p[0]) * F[2, 0] + (O[1] - p[1]) * F[2, 1] + (O[2] - p[2]) * F[2, 2]
        u1 = D[r, 0] * F[0, 0] + D[r, 1] * F[0, 1] + D[r, 2] * F[0, 2]; v1 = D[r, 0] * F[1, 0] + D[r, 1] * F[1, 1] + D[r, 2] * F[1, 2]; x1 = D[r, 0] * F[2, 0] + D[r, 1] * F[2, 1] + D[r, 2] * F[2, 2]   # s stays in metres
        A = u1*u1 + v1*v1 + 1e-9; B = u0*u1 + v0*v1; disc = B*B - A * (u0*u0 + v0*v0 - Rm*Rm)
        if disc <= 0: continue
        disc = np.sqrt(disc); s0 = max((-B - disc) / A, 0.); s1 = (-B + disc) / A; xx = x1 if abs(x1) > 1e-7 else 1e-7; e0 = (-so * 1.6 - x0) / xx; e1 = (L - x0) / xx
        if e0 > e1: e0, e1 = e1, e0
        s0 = max(s0, e0); zn = Z[r, 0]; s1 = min(min(s1, e1), Z[r, 1])
        if s0 >= s1: continue
        s = s0; S0 = S1 = S2 = 0.; N0 = N1 = N2 = 0.; Tr = 1.; NT = 1.; snap = False; ez = 0.; ew = 0.; first = True
        while s < s1:
            x = x0 + x1 * s; u = u0 + u1 * s; v = v0 + v1 * s; rho = np.sqrt(u*u + v*v); rs = _shock(x, so, nl); ds = R * (.020 + .013 * rs) * (.5 if abs(rho - rs) < .12 else 1.)
            if rho > rs * 1.10 + .05: ds = max(ds, (rho - rs * 1.10) * .5 * R)
            if x < -so * 1.2: ds = max(ds, .5 * (-x - so) * R)
            if first: ds *= .1 + .9 * J[r]; first = False
            if s < zn < s + ds: ds = zn - s + 1e-5
            if s + ds > s1: ds = s1 - s + 1e-6
            m = s + .5 * ds; x = x0 + x1 * m; u = u0 + u1 * m; v = v0 + v1 * m; rho = np.sqrt(u*u + v*v) + 1e-6; xs = max(x + so, 0.); rs = _shock(x, so, nl)
            if xs > 0 and rho < rs * 1.12 + .03 and x < L:
                cu = u / rho; cv = v / rho; xb = max(x, 0.); fl = xb * .050 - t * 2.4; n0 = _tri(T, cu * .70 + .3, cv * .70 + rho * .12, fl, 0) - .5; n1 = _tri(T, cu * 1.7 + .1 + n0 * .15, cv * 1.7 + rho * .33, fl * 1.5, 3) - .5; n2 = _tri(T, u * .20 + n0 * .1, v * .20, xb * .11 - t * 3.6, 1) - .5; st = p[8]
                rs *= 1 + .07 * n0 * min(xb, 1.); rb = _hullr(xb, nl) * .93 * (1 - .55 * _ss(BL * .8, BL * 1.6, xb)); gap = max(rs - rb, .03); eta = (rho - rb) / gap; lead = np.exp(-xb * 1.15); decay = np.exp(-xb / (BL * .85))
                aft = min(xb / (.62 * BL), 1.); out_ = 1 - _ss(.90 - .62 * aft, 1.07, eta * (1 - .5 * aft * n1)); sh = np.exp(-(max(1 - eta, 0.) * gap / .085) ** 1.2) * out_; fil = max(0., .20 + st * (3.6 * n1 + 2.4 * n0)); fil = 1.25 * fil * fil * min(xb * 1.4, 1.) + max(1 - xb * 1.4, 0.) * .6; layer = _ss(-.5, .0, eta) * out_ * np.exp(-max(rho - rb, 0.) / .22)
                e = 5.2 * lead * (1.0 * sh + 1.0 * layer) * (.25 + 1.2 * fil); m_ = 1.9 * decay * ((.40 + 1.2 * lead) * sh * (.12 + 1.15 * fil) + 1.55 * layer * fil + .06 * out_ * _ss(-.1, .3, eta) * fil / (1 + gap))
                wk = 0.
                if x > BL * .55: rw = .62 + .055 * (x - BL * .55); g_ = rho / rw * (1 - 1.1 * n2 - .5 * n1); wk = p[9] * _ss(BL * .55, BL * 1.1, x) * (1 - _ss(.2, 1., g_)) * np.exp(-(x - BL) / 11.) * .8 * max(0., .35 + 2.6 * n2 + 1.4 * n1)
                c = min(max(.35 * eta + xb / 16., 0.), 1.); wc = min(max((x - BL) / 16., 0.), 1.)
                fin = p[5] * (1 - _ss(.7, 1., x / L)) * ds / R * Tr
                k0 = (e * (.55 * C[0, 0] + .45 * C[1, 0]) + m_ * (C[1, 0] * (1 - c) + C[2, 0] * c) + wk * (C[1, 0] * (1 - wc) + C[2, 0] * wc)) * fin; k1 = (e * (.55 * C[0, 1] + .45 * C[1, 1]) + m_ * (C[1, 1] * (1 - c) + C[2, 1] * c) + wk * (C[1, 1] * (1 - wc) + C[2, 1] * wc)) * fin; k2 = (e * (.55 * C[0, 2] + .45 * C[1, 2]) + m_ * (C[1, 2] * (1 - c) + C[2, 2] * c) + wk * (C[1, 2] * (1 - wc) + C[2, 2] * wc)) * fin
                S0 += k0; S1 += k1; S2 += k2; l = k0 + k1 + k2; ez += l * m; ew += l; Tr *= np.exp(-(.10 * m_ + .22 * wk) * ds / R)
            s += ds
            if not snap and s >= zn: N0 = S0; N1 = S1; N2 = S2; NT = Tr; snap = True
        if not snap and zn > s0: N0 = S0; N1 = S1; N2 = S2; NT = Tr
        V[r, 0, 0] = N0; V[r, 0, 1] = N1; V[r, 0, 2] = N2; V[r, 0, 3] = NT; V[r, 1, 0] = S0; V[r, 1, 1] = S1; V[r, 1, 2] = S2; V[r, 1, 3] = Tr
        if ew > 0: zm[r] = ez / ew
    return V, zm
def plasma_fx(out, cam, nose, vel_dir, radius=.9, t=0., length=16., strength=1., palette='entry_gold', aspect=(1., 1.), up=(0, 1, 0), standoff=.10, body=5., nose_len=3.2, streaks=1., wake=1.):
    b = -g.norm(np.asarray(vel_dir, float)); r_ = g.norm(np.cross(np.asarray(up, float), b)); u_ = np.cross(b, r_); F = np.stack([r_ / (radius * aspect[0]), u_ / (radius * aspect[1]), b / radius]).astype(np.float32); fl = 1 + .05 * np.sin(t * 31) + .04 * np.sin(t * 57 + 1); p = np.array([*nose, radius, length, strength * fl, standoff, body, streaks, wake, nose_len], np.float32); O = np.asarray(cam.pos, np.float32); T = _tex(); C = _palette(palette)
    return lambda D, Z, J: _plasma(O, D, Z, J, F, p, T, t, C)
def entry_plasma(out, cam, nose, vel_dir, radius=.9, t=0., half=None, **kw):
    """Atmospheric-entry bow shock wrapped round a body whose foremost point is `nose`, flying along vel_dir. radius = body half-width (m), aspect=(width,height)
    multipliers, length / body (length) in radii, standoff = shock distance in radii, strength 0..1 ramps it in; nose_len = taper length of the nose in radii (0.5 = blunt capsule)."""
    f = plasma_fx(out, cam, nose, vel_dir, radius, t, **kw); S, T = solve(out, cam, lambda D, Z, J: f(D, Z, J)[0], t, half); return comp(out, S, T)
def plasma_lights(nose, vel_dir, radius=.9, strength=1., palette='entry_gold'):
    C = _palette(palette); v = g.norm(np.asarray(vel_dir, float)); nose = np.asarray(nose, float); return np.asarray([(*(nose + v * radius * .5), radius * .5, *(C[0] * 9 * strength * radius ** 2)), (*(nose - v * radius * 1.2), radius * 1.4, *(C[1] * 7 * strength * radius ** 2))], np.float32)

# ============================================================ heat haze
@njit(parallel=True, **FM)
def _hazeint(O, D, Z, Q, T, t):
    """Refractive strength along the ray up to the surface and its mean depth. Q rows: pos | axis | R | length (m) | gain."""
    n = len(D); o = np.zeros((n, 2), np.float32)
    for r in prange(n):
        a = 0.; b = 0.
        for q in range(len(Q)):
            R = Q[q, 6]; L = Q[q, 7]; Rb = 2.2 * R + .22 * L; ox = O[0] - Q[q, 0]; oy = O[1] - Q[q, 1]; oz = O[2] - Q[q, 2]; a0 = ox * Q[q, 3] + oy * Q[q, 4] + oz * Q[q, 5]; a1 = D[r, 0] * Q[q, 3] + D[r, 1] * Q[q, 4] + D[r, 2] * Q[q, 5]; px = ox - a0 * Q[q, 3]; py = oy - a0 * Q[q, 4]; pz = oz - a0 * Q[q, 5]; dx = D[r, 0] - a1 * Q[q, 3]; dy = D[r, 1] - a1 * Q[q, 4]; dz = D[r, 2] - a1 * Q[q, 5]; A = dx*dx + dy*dy + dz*dz + 1e-9; B = px*dx + py*dy + pz*dz; disc = B*B - A * (px*px + py*py + pz*pz - Rb*Rb)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = max((-B - disc) / A, 0.); s1 = min((-B + disc) / A, Z[r])
            if s0 >= s1: continue
            ds = (s1 - s0) / 14
            for i in range(14):
                s = s0 + (i + .5) * ds; x = a0 + a1 * s
                if x < -R or x > L: continue
                X = px + dx * s; Y = py + dy * s; W = pz + dz * s; w = 1.5 * R + .13 * max(x, 0.); e = np.exp(-(X*X + Y*Y + W*W) / (w * w)) * (1 - max(x, 0.) / L) * min((x + R) / R, 1.) * Q[q, 8] * ds / w; a += e; b += e * s
        o[r, 0] = a; o[r, 1] = b / a if a > 1e-6 else 0.
    return o
def heat_haze(img, cam, out, sources, t=0., strength=1., size=.17, rise=2.2, blur=.5):
    """Refraction shimmer behind hot gas. sources=[(pos, dir, radius m, length m[, gain])] (plume nozzles with a length, or a hot patch with dir=up).
    Surfaces in front of the gas are neither distorted nor smeared into it. size = eddy size (m), strength 1 ~ 0.35 % of frame height."""
    d = np.asarray(out['depth'], np.float32); H, W = d.shape; q = 4 if min(H, W) >= 256 else 2; h, w = H // q, W // q; f = lambda a: np.ascontiguousarray(a, np.float32); Q = f([[*s[0], *g.norm(np.asarray(s[1], float)), s[2], s[3], (s[4] if len(s) > 4 else 1.)] for s in sources]); z = np.where(d > 0, d, INF).astype(np.float32); I = _hazeint(f(cam.pos), f(cam.rays(w, h)).reshape(-1, 3), f(cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)).reshape(-1), Q, _tex(), t).reshape(h, w, 2)
    A = cv2.resize(I[..., 0], (W, H), interpolation=cv2.INTER_LINEAR); zh = cv2.resize(I[..., 1], (W, H), interpolation=cv2.INTER_LINEAR); A = 1 - np.exp(-1.2 * A); A[(d > 0) & (d < zh * .97)] = 0
    P = np.asarray(cam.pos) + cam.rays(w, h) * np.maximum(I[..., 1:2], .1); P = f(P).reshape(-1, 3) / size / 8.; T = _tex(); a = _look(T, P + f([0, -rise * t / size / 8., .3 * t]), 0).reshape(h, w) - .5; b = _look(T, P * 1.03 + f([.37, .11 - rise * t / size / 8., .71 - .2 * t]), 0).reshape(h, w) - .5; a2 = _look(T, P * 2.7 + f([.2, -rise * 1.4 * t / size / 3., .5]), 3).reshape(h, w) - .5; b2 = _look(T, P * 2.7 + f([.6, -rise * 1.4 * t / size / 3., .1]), 3).reshape(h, w) - .5
    k = strength * H * .0048; up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); dx = k * A * up(a + .35 * a2); dy = k * A * up(b + .35 * b2); img = np.ascontiguousarray(img, np.float32)
    sd = cv2.remap(z, X + dx, Y + dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE); lk = ((sd < zh * .97) | (sd < z * .97)).astype(np.float32); lk = cv2.GaussianBlur(cv2.dilate(lk, np.ones((5, 5), np.uint8)), (0, 0), 1.); dx *= 1 - lk; dy *= 1 - lk; r = cv2.remap(img, X + dx, Y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if blur: m = np.clip(A * blur, 0, 1)[..., None] * (1 - cv2.dilate((z < zh * .97).astype(np.float32), np.ones((5, 5), np.uint8))[..., None]); r = r * (1 - m) + cv2.GaussianBlur(r, (0, 0), max(H / 1100., .5)) * m
    return np.where(A[..., None] > 1e-4, np.maximum(r, 0), img)
@njit(parallel=True, **FM)
def _look(T, P, c):
    o = np.empty(len(P), np.float32)
    for i in prange(len(P)): o[i] = _tri(T, P[i, 0], P[i, 1], P[i, 2], c)
    return o

# ============================================================ additive streaks (trail, sparks)
@njit(parallel=True, **FM)
def _splat(xy, z, rad, col, dep, H, W):
    """Additive gaussian points; xy pixels, z = distance along the ray, rad = sigma px, col = peak radiance contribution."""
    nt = 4; B = np.zeros((nt, H, W, 3), np.float32); n = len(xy)
    for th in prange(nt):
        for i in range(th, n, nt):
            s = rad[i]; k = int(3 * s) + 1; cx = xy[i, 0] - .5; cy = xy[i, 1] - .5
            if cx < -k or cy < -k or cx > W + k or cy > H + k: continue
            x0 = max(int(np.floor(cx)) - k, 0); x1 = min(int(np.floor(cx)) + k + 1, W - 1); y0 = max(int(np.floor(cy)) - k, 0); y1 = min(int(np.floor(cy)) + k + 1, H - 1); q = .5 / (s * s)
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    d = dep[y, x]
                    if 0 < d < z[i]: continue
                    w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) * q)
                    for c in range(3): B[th, y, x, c] += w * col[i, c]
    o = np.empty((H, W, 3), np.float32)
    for y in prange(H):
        for x in range(W):
            for c in range(3): o[y, x, c] = B[0, y, x, c] + B[1, y, x, c] + B[2, y, x, c] + B[3, y, x, c]
    return o
def project(cam, P, W, H):
    """World points -> pixel xy, distance along the ray, camera-space depth, matching Camera.rays."""
    q = np.asarray(P, float) - cam.pos; z = q @ cam.f; k = max(W, H) * cam.focal / 36.; zz = np.maximum(z, 1e-4); return np.stack([W / 2 + q @ cam.r / zz * k, H / 2 - q @ cam.u / zz * k], -1), np.linalg.norm(q, axis=-1), z, k
def lines(out, cam, A, B, width, colA, colB=None, near=.05, min_px=.55, max_px=60., bias=.004):
    """Additive soft line segments A->B (n,3). width = gaussian sigma in metres, col = radiance at the line centre (thin lines fade instead of aliasing).
    Depth-tested; follows the camera's depth of field. -> (H,W,3)."""
    H, W = out['depth'].shape; A = np.asarray(A, float).reshape(-1, 3); B = np.asarray(B, float).reshape(-1, 3); n = len(A); width = np.broadcast_to(np.asarray(width, float), (n,)); colA = np.broadcast_to(np.asarray(colA, float), (n, 3)); colB = colA if colB is None else np.broadcast_to(np.asarray(colB, float), (n, 3))
    za = (A - cam.pos) @ cam.f; zb = (B - cam.pos) @ cam.f; ok = (za > near) & (zb > near); A, B, width, colA, colB = (x[ok] for x in (A, B, width, colA, colB))
    if not len(A): return np.zeros((H, W, 3), np.float32)
    pa, ra, za, k = project(cam, A, W, H); pb, rb, zb, _ = project(cam, B, W, H); zm = (za + zb) / 2; coc = 0. if not cam.fstop else cam.focal * 1e-3 / cam.fstop / 2 * np.abs(1 / cam.focus - 1 / zm) * k; s0 = width * k / zm; s = np.clip(np.sqrt(s0 ** 2 + min_px ** 2 + (coc * .55) ** 2), 0, max_px); L = np.linalg.norm(pb - pa, axis=1); on = (np.maximum(pa, pb) > -4 * s[:, None]).all(1) & (np.minimum(pa, pb) < np.array([W, H]) + 4 * s[:, None]).all(1); m = np.where(on, np.clip(np.ceil(L / (s * .7)), 1, 4000), 0).astype(int); i = np.repeat(np.arange(len(A)), m); j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m); u = ((j + .5) / m[i])[:, None]
    pos = pa[i] * (1 - u) + pb[i] * u; step = np.maximum(L / np.maximum(m, 1), 0); amp = np.where(L > s * .7, step / (2.5066 * s), np.maximum(L, .8 * min_px) / (2.5066 * s)) * (s0 / s); col = (colA[i] * (1 - u) + colB[i] * u) * amp[i][:, None]; z = ra[i] * (1 - u[:, 0]) + rb[i] * u[:, 0]; f = lambda a: np.ascontiguousarray(a, np.float32); return _splat(f(pos), f(z * (1 - bias)), f(s[i]), f(col), f(out['depth']), H, W)
def trail(out, cam, path, t=0., width=.35, length=None, strands=70, brightness=1., palette='gold', speed=60., twist=.35, sparkle=260, seed=0, head_fade=.0):
    """Golden energy trail along `path` (n,3), path[-1] = head at the vehicle. Fine flowing filaments + hot core + drifting sparkle + faint volume glow, additive, depth tested.
    width = bundle radius (m); length = fade length (m, default the path); speed*t scrolls the world-locked structure towards the tail."""
    C = _palette(palette); p = np.asarray(path, float); L0 = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); n = int(np.clip(L0 / max(width * .30, 1e-3), 60, 700)); p = g.catmull(p, n) if len(p) > 2 else np.linspace(p[0], p[-1], n); seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; d = seg[-1] - seg; length = length or seg[-1]; tn = g.norm(np.gradient(p, axis=0)); u = np.zeros((n, 3)); s0 = np.array([0, 1., 0]) if abs(tn[0][1]) < .9 else np.array([1., 0, 0]); u[0] = g.norm(s0 - tn[0] * (s0 @ tn[0]))
    for i in range(1, n): u[i] = g.norm(u[i-1] - tn[i] * (u[i-1] @ tn[i]))
    v = np.cross(tn, u); r = rng(f'trail{seed}'); T = _tex(); a = speed * t - d; o = np.zeros((*out['depth'].shape, 3), np.float32); fade = np.exp(-2.6 * d / length) * smooth(seg / length, 0, .12) * (1 - head_fade * np.exp(-d / width)); f = lambda x: np.ascontiguousarray(x, np.float32); A, B, w, ca, cb = [], [], [], [], []
    for k in range(strands):
        q = r.random(8); rad = width * (.06 + .94 * q[0] ** 1.5); ph = 6.283 * q[1]; e = f(np.c_[a / (width * 34) + q[2] * 7, np.full(n, q[3]), np.full(n, q[4])]); n0 = _look(T, e, 0) - .5; n1 = _look(T, e * [1.7, 1, 1] + f([.4, .3, .2]), 0) - .5; nb_ = _look(T, f(np.c_[a / (width * 60) + q[5] * 5, np.full(n, q[6]), np.full(n, q[7])]), 0); open_ = (.35 + .65 * smooth(d / length, 0, .5)); an = ph + twist * a / width * .10 * (1 - .6 * q[0]) + 1.6 * n0; rr = rad * open_ * (1 + .9 * n1); P = p + u * (np.cos(an) * rr)[:, None] + v * (np.sin(an) * rr)[:, None]
        hot = 1 - q[0] ** 1.5; I = fade ** (1 + 1.4 * q[6]) * np.clip(nb_ * 3.2 - 1.15, 0, 1.6) * (.8 + 4.5 * hot ** 3) * brightness; c = C[1] * (1 - hot) + (C[0] * .5 + C[1] * .5) * hot; c = C[2] * np.clip(d / length * 1.1, 0, 1)[:, None] + c * (1 - np.clip(d / length * 1.1, 0, 1))[:, None]; col = c * I[:, None]; A.append(P[:-1]); B.append(P[1:]); w.append(np.full(n - 1, width * (.008 + .022 * q[5] ** 2))); ca.append(col[:-1]); cb.append(col[1:])
    o += lines(out, cam, np.concatenate(A), np.concatenate(B), np.concatenate(w), np.concatenate(ca), np.concatenate(cb)); nz = _look(T, f(np.c_[a / (width * 26), 0 * a + .3, 0 * a + .7]), 0)
    for ws, I, c in ((.022, 3.2, C[0] * .6 + C[1] * .4), (.13, .28, C[1]), (.60, .055, C[2] * .5 + C[1] * .5)): col = c * (I * brightness * fade ** (1.8 if ws < .1 else 1.) * (.55 + .9 * nz))[:, None]; o += lines(out, cam, p[:-1], p[1:], width * ws * (.5 + .5 * np.minimum(d / length * 3, 1))[1:], col[:-1], col[1:])
    if sparkle:
        q = r.random((sparkle, 8)); da = (q[:, 0] * length + speed * t * (0.0 + 0)) % length; i = np.clip(np.searchsorted(-d, -da), 1, n - 1); age = da / max(speed, 1e-3); rr = width * (.3 + 1.2 * q[:, 1]) * (.4 + 1.1 * da / length); an = 6.283 * q[:, 2] + 2 * np.sin(t * 3 + 6.28 * q[:, 3]); P = p[i] + u[i] * (np.cos(an) * rr)[:, None] + v[i] * (np.sin(an) * rr)[:, None] - np.array([0, 1., 0]) * (.4 * age ** 2)[:, None]; tw = .4 + .6 * np.sin(t * (20 + 30 * q[:, 4]) + 6.28 * q[:, 5]) ** 2; I = np.interp(da, d[::-1], fade[::-1]) * tw * 14 * q[:, 6] ** 3 * brightness; o += lines(out, cam, P, P + tn[i] * (width * (.03 + .35 * q[:, 7] ** 2))[:, None], width * .012, C[0] * I[:, None])
    return (np.asarray(out['rgb'], np.float32) + o).astype(np.float32)

def warmup():
    """Compile (and disk-cache) every kernel once, ~1 min after a source change: python -c "from src.particles import volumes as V; V.warmup()"."""
    from ..rendering.render import Camera
    o = dict(rgb=np.zeros((64, 36, 3), np.float32), alb=np.ones((64, 36, 3), np.float32) * .5, nrm=np.ones((64, 36, 3), np.float32) * .577, depth=np.zeros((64, 36), np.float32)); o['depth'][40:] = 9.; c = Camera((0, 1.5, -9), (0, 1.5, 0), 35); z = [((0, 2., 0), (0, -1, 0), .15, 1.)]
    dust(o, c, z, 0., t=1., rate=30, half=True, lights=plume_lights(z), inside=[plume_fx(o, c, z, 1., ground_y=0.)]); clouds(o, c, base=-30., half=True); entry_plasma(o, c, (0, 2, -1), (0, 0, -1), t=1.); heat_haze(o['rgb'], c, o, [((0, 1, 0), (0, 1, 0), .2, 2.)]); trail(o, c, [(0, 1, 4), (0, 1.2, 2), (0, 1.5, 0)], 1., strands=2, sparkle=4); relight(o, c, plume_lights(z))
