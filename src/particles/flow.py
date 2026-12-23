"""Simulated ground dust for landings and lift-offs (CPU, deterministic, cached on disk).

1. blow():  incompressible flow on a 3D grid (MacCormack advection, spectral projection with solid floor, vorticity confinement): retro jets push air down, it hits the
   ground, leaves as a radial wall jet, sheds ring vortices and wraps around the hull. Only the velocity history is stored (int16, memory mapped), so a frame needs no re-simulation.
2. _trace(): the dust density at any point and time is the exact transport solution: follow the air parcel back through the stored history and add up the dust it lifted off the
   ground on its way (lift ~ speed squared above a threshold), plus sub-grid turbulence from a Kolmogorov noise volume. No particles and no grid blur: filaments stay sharp at any resolution.
3. Flow: froxel volume (camera aligned) + world light grid (sun, sky, optional ray-traced shadow of the ship) -> same interface as volumes.Puffs, so V.dust(..., engine=Flow(...)) works.
"""
import os, glob, hashlib, functools, numpy as np, cv2, scipy.fft as sf
from numba import njit, prange
from ..core import geo as g
from ..core.timeline import smooth
from . import volumes as V
DISK = os.environ.get('HS_DISK', '/var/tmp/hs_cache'); FM = dict(cache=True, fastmath=True); f32 = lambda a: np.ascontiguousarray(a, np.float32)

@functools.lru_cache(None)
def _turb(n=128, k0=3.5):
    """Tileable divergence-free velocity noise (n,n,n,3), k^-5/3 energy spectrum, unit rms."""
    p = f'{V.CACHE}/flow_turb_{n}_{k0}.npy'
    if os.path.exists(p): return np.load(p)
    r = np.random.default_rng(77); w = r.normal(size=(3, n, n, n)).astype(np.float32); k = np.stack(np.meshgrid(sf.fftfreq(n) * n, sf.fftfreq(n) * n, sf.rfftfreq(n) * n, indexing='ij')).astype(np.float32); q = np.sqrt((k ** 2).sum(0)); q[0, 0, 0] = 1
    a = q ** (-11 / 6) * np.exp(-(k0 / q) ** 2) * np.exp(-(q / (n * .36)) ** 4); W = sf.rfftn(w, axes=(1, 2, 3), workers=4) * a; W -= k * ((k * W).sum(0) / q ** 2); u = sf.irfftn(W, axes=(1, 2, 3), workers=4); u = f32((u / u.std()).transpose(1, 2, 3, 0)); np.save(p + f'.{os.getpid()}.npy', u); os.replace(p + f'.{os.getpid()}.npy', p); return u

# ============================================================ solver
@njit(inline='always', **FM)
def _lin(A, x, y, z):
    """Trilinear, index units, clamped."""
    a, b, c = A.shape; x = min(max(x, 0.), a - 1.001); y = min(max(y, 0.), b - 1.001); z = min(max(z, 0.), c - 1.001); i = int(x); j = int(y); k = int(z); x -= i; y -= j; z -= k; w = 1 - z
    return ((A[i, j, k] * w + A[i, j, k+1] * z) * (1 - y) + (A[i, j+1, k] * w + A[i, j+1, k+1] * z) * y) * (1 - x) + ((A[i+1, j, k] * w + A[i+1, j, k+1] * z) * (1 - y) + (A[i+1, j+1, k] * w + A[i+1, j+1, k+1] * z) * y) * x
@njit(parallel=True, **FM)
def _advect(U, c):
    """MacCormack step with min/max limiter. U (3,nx,ny,nz) m/s, c = dt / cell."""
    _, nx, ny, nz = U.shape; F = np.empty_like(U); o = np.empty_like(U)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = i - c * U[0, i, j, k]; y = j - c * U[1, i, j, k]; z = k - c * U[2, i, j, k]
                for q in range(3): F[q, i, j, k] = _lin(U[q], x, y, z)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = i - c * U[0, i, j, k]; y = j - c * U[1, i, j, k]; z = k - c * U[2, i, j, k]; X = 2 * i - x; Y = 2 * j - y; Z = 2 * k - z; a = min(max(int(x), 0), nx - 2); b = min(max(int(y), 0), ny - 2); d = min(max(int(z), 0), nz - 2)
                for q in range(3):
                    v = F[q, i, j, k] + .5 * (U[q, i, j, k] - _lin(F[q], X, Y, Z)); lo = 1e9; hi = -1e9
                    for e in range(8): w = U[q, a + (e & 1), b + ((e >> 1) & 1), d + (e >> 2)]; lo = min(lo, w); hi = max(hi, w)
                    o[q, i, j, k] = min(max(v, lo), hi)
    return o
@njit(parallel=True, **FM)
def _push(U, lo, h, t, dt, J, hull, wind, N, eps, speed, reach, loft):
    """Forces: jets J rows (exit xyz, dir xyz, strength, impact xz), wall-jet drive, hull drag, vorticity confinement, turbulence seed, sponge."""
    _, nx, ny, nz = U.shape; o = U.copy(); nj = len(J); ih = .5 / h; st = 0.; cx = cz = 0.
    for q in range(nj): st += J[q, 6]; cx += J[q, 7] * J[q, 6]; cz += J[q, 8] * J[q, 6]
    if st > 1e-4: cx /= st; cz /= st
    st = st / max(nj, 1); W = np.zeros((nx, ny, nz, 4), np.float32)
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = (U[2, i, j+1, k] - U[2, i, j-1, k] - U[1, i, j, k+1] + U[1, i, j, k-1]) * ih; b = (U[0, i, j, k+1] - U[0, i, j, k-1] - U[2, i+1, j, k] + U[2, i-1, j, k]) * ih; c = (U[1, i+1, j, k] - U[1, i-1, j, k] - U[0, i, j+1, k] + U[0, i, j-1, k]) * ih; W[i, j, k, 0] = a; W[i, j, k, 1] = b; W[i, j, k, 2] = c; W[i, j, k, 3] = np.sqrt(a*a + b*b + c*c)
    ab = hull[3:6] - hull[:3]; L2 = (ab * ab).sum() + 1e-9
    for i in prange(1, nx - 1):
        x = lo[0] + (i + .5) * h
        for j in range(ny):
            y = lo[1] + (j + .5) * h
            for k in range(1, nz - 1):
                z = lo[2] + (k + .5) * h; u0 = o[0, i, j, k]; u1 = o[1, i, j, k]; u2 = o[2, i, j, k]; a = 0.; b = 0.; m = 0.
                if 0 < j < ny - 1:
                    gx = W[i+1, j, k, 3] - W[i-1, j, k, 3]; gy = W[i, j+1, k, 3] - W[i, j-1, k, 3]; gz = W[i, j, k+1, 3] - W[i, j, k-1, 3]; q = eps * h * dt / (np.sqrt(gx*gx + gy*gy + gz*gz) + 1e-3); u0 += q * (gy * W[i, j, k, 2] - gz * W[i, j, k, 1]); u1 += q * (gz * W[i, j, k, 0] - gx * W[i, j, k, 2]); u2 += q * (gx * W[i, j, k, 1] - gy * W[i, j, k, 0])
                for q in range(nj):
                    s = J[q, 6]
                    if s <= 0: continue
                    X = x - J[q, 0]; Y = y - J[q, 1]; Z = z - J[q, 2]; l = X * J[q, 3] + Y * J[q, 4] + Z * J[q, 5]
                    if l > -.05: r2 = X*X + Y*Y + Z*Z - l*l; w = np.exp(-r2 / (.13 + .05 * l) ** 2) * (1 - np.exp(-dt * 40.)); v = 13. * s; u0 += w * (v * J[q, 3] - u0); u1 += w * (v * J[q, 4] - u1); u2 += w * (v * J[q, 5] - u2)
                    X = x - J[q, 7]; Z = z - J[q, 8]; w = np.exp(-(X*X + Z*Z) / 1.6); a += X * w; b += Z * w
                if y < .75 and st > 1e-3:   # wall jet: outward along the ground, gusting in angle and time
                    X = x - cx; Z = z - cz; r = np.sqrt(X*X + Z*Z) + 1e-6; q = np.sqrt(a*a + b*b) + 1e-6; w = min(r / 1.3, 1.); a = a / q * (1 - w) + X / r * w; b = b / q * (1 - w) + Z / r * w; ca = X / r; sa = Z / r
                    n0 = _ntri(N, ca * .17 + .3, sa * .17 + .6, t * .16, 0) ; n1 = _ntri(N, ca * .55 + .1, sa * .55 + .2, t * .55 + .4, 1); gust = max(1 + .42 * n0 + .30 * n1, .1); v = speed * st * gust * (1 + .30 * np.sin(13.5 * t + 1.6 * n0)) * min(r / .45, 1.) * np.exp(-(r / reach) ** 2); w = np.exp(-(y / .33) ** 2) * np.exp(-(r / reach) ** 2) * (1 - np.exp(-dt * 26.)) * min(st * 3., 1.); u0 += w * (v * a - u0); u2 += w * (v * b - u2)
                if st > 1e-3: r = np.sqrt((x - cx) ** 2 + (z - cz) ** 2); u1 += dt * loft * st * np.exp(-((r - reach * 1.1) / 1.5) ** 2 - y / 1.1)   # hot gas lifts the outer roll
                q = min(max(((x - hull[0]) * ab[0] + (y - hull[1]) * ab[1] + (z - hull[2]) * ab[2]) / L2, 0.), 1.); X = x - hull[0] - q * ab[0]; Y = y - hull[1] - q * ab[1]; Z = z - hull[2] - q * ab[2]; r = np.sqrt(X*X + Y*Y + Z*Z)
                if r < hull[6]: w = 1 - np.exp(-dt * 30. * min((hull[6] - r) / (.35 * hull[6]), 1.)); u0 *= 1 - w; u1 *= 1 - w; u2 *= 1 - w
                sp = np.sqrt(u0*u0 + u1*u1 + u2*u2); q = dt * 1.15 * min(max(sp - 1.7, 0.), 6.); X = x * .11 + t * .13; Y = y * .11 - t * .21; Z = z * .11; u0 += q * _ntri(N, X, Y, Z, 0); u1 += q * _ntri(N, X, Y, Z, 1); u2 += q * _ntri(N, X, Y, Z, 2)
                e = min(min(i, nx - 1 - i), min(k, nz - 1 - k)); w = dt * 6. * max(1 - e / 9., 0.); w += dt * .10
                u0 += w * (wind[0] - u0); u1 += w * (wind[1] - u1); u2 += w * (wind[2] - u2); o[0, i, j, k] = u0; o[1, i, j, k] = u1; o[2, i, j, k] = u2
    return o
@njit(inline='always', **FM)
def _ntri(N, x, y, z, c):
    """Trilinear lookup of the turbulence tile, tile units (wraps)."""
    n = N.shape[0]; x = (x - np.floor(x)) * n; y = (y - np.floor(y)) * n; z = (z - np.floor(z)) * n; i = int(x); j = int(y); k = int(z); x -= i; y -= j; z -= k; i %= n; j %= n; k %= n; a = (i + 1) % n; b = (j + 1) % n; d = (k + 1) % n; w = 1 - z
    return ((N[i, j, k, c] * w + N[i, j, d, c] * z) * (1 - y) + (N[i, b, k, c] * w + N[i, b, d, c] * z) * y) * (1 - x) + ((N[a, j, k, c] * w + N[a, j, d, c] * z) * (1 - y) + (N[a, b, k, c] * w + N[a, b, d, c] * z) * y) * x
def _project(U, h, K):
    """Divergence-free part: Fourier in x, z; cosine (u, w) / sine (v) in y, so the floor and the lid are solid."""
    kx, ky, kz, k2, visc = K; a = sf.dct(U[[0, 2]], 2, axis=2, workers=4); b = sf.dst(U[1], 2, axis=1, workers=4); vh = np.zeros_like(b); vh[:, 1:] = b[:, :-1]; F = lambda x: sf.rfftn(x, axes=(-3, -1), workers=4)
    A, B, C = F(a[0]), F(vh), F(a[1]); p = (1j * kx * A + ky * B + 1j * kz * C) / k2; A += 1j * kx * p; C += 1j * kz * p; B -= ky * p; A *= visc; B *= visc; C *= visc
    I = lambda x: sf.irfftn(x, s=(U.shape[1], U.shape[3]), axes=(-3, -1), workers=4); b = np.zeros_like(b); q = I(B); b[:, :-1] = q[:, 1:]; o = np.empty_like(U); r = sf.idct(np.stack([I(A), I(C)]), 2, axis=2, workers=4); o[0], o[2] = r; o[1] = sf.idst(b, 2, axis=1, workers=4); return o
def blow(tag, jets, hull, t0, t1, wind=(0, 0, 0), size=(20., 4.5, 20.), cell=.125, keep=3.5, center=(0, 0), fps=24, sub=2, speed=14., reach=3.3, eps=.38, visc=.004, loft=5., verbose=True):
    """Simulate (or load) the air flow between t0 (ignition) and t1. jets(t) -> [(exit, dir, radius, throttle)], hull(t) -> (a, b, radius). -> dict(V int16 (T,nx,ny,nz,3), lo, h, t0, dt, q)."""
    js = lambda t: np.array([[*p, *d, th / (1 + (max(p[1], 0) / 4.5) ** 2), *(np.asarray(p) + np.asarray(d) * p[1] / max(-d[1], .1))[[0, 2]]] for p, d, _, th in jets(t)], np.float32).reshape(-1, 9); hl = lambda t: f32(np.r_[tuple(map(np.ravel, hull(t)))]); n = int(np.ceil((t1 - t0) * fps))
    src = open(__file__).read().split('# ============================================================ solver')[1].split('def blow')[0]; key = hashlib.md5((src + repr((t0, t1, wind, size, cell, keep, center, fps, sub, speed, reach, eps, visc, loft)) + ''.join(np.round(np.r_[js(t0 + (t1 - t0) * q).ravel(), hl(t0 + (t1 - t0) * q)], 4).tobytes().hex() for q in np.linspace(0, 1, 9))).encode()).hexdigest()[:12]
    p = f'{DISK}/flow_{tag}_{key}.npy'; d = np.array([round(size[0] / cell), round(size[1] / cell), round(size[2] / cell)]); lo = f32([center[0] - size[0] / 2, 0, center[1] - size[2] / 2]); ky = round(keep / cell); R = dict(lo=lo, h=cell, t0=t0, dt=1 / fps, q=40. / 32000)
    if not os.path.exists(p):
        import time; T = time.time(); os.makedirs(DISK, exist_ok=True); tmp = f'{p}.{os.getpid()}.tmp'; o = np.lib.format.open_memmap(tmp, 'w+', np.int16, (n, int(d[0]), int(ky), int(d[2]), 3)); N = _turb(); w = f32(wind); U = np.zeros((3, *d), np.float32) + w[:, None, None, None]; kx = (2 * np.pi * sf.fftfreq(d[0], cell))[:, None, None]; kz = (2 * np.pi * sf.rfftfreq(d[2], cell))[None, None]; kv = (np.pi * np.arange(d[1]) / size[1])[None, :, None]; k2 = kx ** 2 + kz ** 2 + kv ** 2; k2[0, 0, 0] = 1; dt = 1 / fps / sub; K = [x.astype(np.float32) for x in (kx, kv, kz, k2, np.exp(-visc * dt * k2))]; K0 = K[:4] + [np.float32(1)]
        for i in range(n):
            for s in range(sub): t = t0 + i / fps + (s + .5) * dt; U = _push(U, lo, cell, t, dt, js(t), hl(t), w, N, eps, speed, reach, loft); U = f32(_project(U, cell, K)); U = _advect(U, dt / cell)
            o[i] = np.clip(_project(U, cell, K0)[:, :, :ky].transpose(1, 2, 3, 0) / R['q'], -32000, 32000).astype(np.int16)
        o.flush(); del o; os.replace(tmp, p)
        for q in sorted(glob.glob(f'{DISK}/flow_{tag}_*.npy'), key=os.path.getmtime)[:-2]: os.remove(q)          # half a gigabyte each: keep the two newest
        verbose and print(f'flow {tag}: {n} frames, {time.time() - T:.0f}s', flush=True)
    return dict(R, V=np.load(p, mmap_mode='r'))

# ============================================================ dust transport
@njit(inline='always', **FM)
def _vel(A, q, x, y, z):
    """Trilinear velocity (m/s) from one int16 frame, index units, clamped (outflow is extrapolated beyond the box)."""
    a, b, c = A.shape[:3]; x = min(max(x, 0.), a - 1.001); y = min(max(y, 0.), b - 1.001); z = min(max(z, 0.), c - 1.001); i = int(x); j = int(y); k = int(z); x -= i; y -= j; z -= k; u = v = w = 0.
    for e in range(8):
        g_ = (x if e & 1 else 1 - x) * (y if e & 2 else 1 - y) * (z if e & 4 else 1 - z); p = A[i + (e & 1), j + ((e >> 1) & 1), k + (e >> 2)]; u += g_ * p[0]; v += g_ * p[1]; w += g_ * p[2]
    return u * q, v * q, w * q
@njit(inline='always', **FM)
def _ntri3(N, x, y, z):
    n = N.shape[0]; x = (x - np.floor(x)) * n; y = (y - np.floor(y)) * n; z = (z - np.floor(z)) * n; i = int(x); j = int(y); k = int(z); x -= i; y -= j; z -= k; i %= n; j %= n; k %= n; i1 = (i + 1) % n; j1 = (j + 1) % n; k1 = (k + 1) % n; a = b = c = 0.
    for e in range(8): g_ = (x if e & 1 else 1 - x) * (y if e & 2 else 1 - y) * (z if e & 4 else 1 - z); p = N[i1 if e & 1 else i, j1 if e & 2 else j, k1 if e & 4 else k]; a += g_ * p[0]; b += g_ * p[1]; c += g_ * p[2]
    return a, b, c
@njit(parallel=True, **FM)
def _trace(P, xi, A, q, lo, h, T0, DT, t, N, T, K, sec):
    """Dust at points P seen at time t - xi. K: 0 lift | 1 threshold speed | 2 lift layer (m) | 3 turbulence floor (m/s) | 4 turbulence / speed | 5 turbulence tile (1/m) | 6 fallout time | 7 settling (m/s) | 8 life | 9 swept radius | 10 its growth (m/s) | 11-12 centre xz | 13 patchiness | 14 age (s) from which slow dust takes longer steps
    sec rows: azimuth (rad), half width, gain: directions with less or more dust. -> (n,2) density, mean age"""
    n = len(P); o = np.zeros((n, 2), np.float32); nt = len(A)
    for r in prange(n):
        x = P[r, 0]; y = P[r, 1]; z = P[r, 2]
        if y < 0: continue
        s = t - xi[r]; k = int(np.floor((s - T0) / DT)); st = s - (T0 + k * DT); dk = 1; rho = 0.; ag = 0.; first = True; pu = pv = pw = 0.
        if k >= nt: k = nt - 1; st = DT
        while k >= 0 and t - s < K[8]:
            F = A[k - dk // 2]
            if first: pu, pv, pw = _vel(F, q, (x - lo[0]) / h - .5, (y - lo[1]) / h - .5, (z - lo[2]) / h - .5); first = False
            u = pu; v = pv; w = pw; X = x - .5 * st * u; Y = max(y - .5 * st * v, .004); Z = z - .5 * st * w; u, v, w = _vel(F, q, (X - lo[0]) / h - .5, (Y - lo[1]) / h - .5, (Z - lo[2]) / h - .5); pu = u; pv = v; pw = w   # midpoint rule, predictor = the previous midpoint
            sp = np.sqrt(u*u + v*v + w*w); a = (K[3] + K[4] * sp) * min(Y * 8. + .25, 1.); X1 = X * K[5] + .05 * s; Y1 = Y * K[5] - .11 * s; Z1 = Z * K[5]; n0, n1, n2 = _ntri3(N, X1, Y1, Z1); u += a * n0; v += a * n1 - K[7]; w += a * n2
            e = Y / K[2]
            if e < 3.:
                l = np.sqrt(u*u + w*w) - K[1]
                if l > 0:
                    dx = X - K[11]; dz = Z - K[12]; R = np.sqrt(dx*dx + dz*dz); rc = K[9] + K[10] * max(s - T0, 0.); g_ = V._ss(rc * .55, rc * 1.5, R)
                    if g_ > 0:
                        n0 = V._tri(T, X * .31 + .2, .37 + .02 * s, Z * .31, 0); n1 = V._tri(T, X * 1.3, .1 + .35 * s, Z * 1.3, 1); az = np.arctan2(dx, dz)
                        for c in range(len(sec)): d = az - sec[c, 0]; d -= 6.2831853 * np.floor(d / 6.2831853 + .5); g_ *= 1 + (sec[c, 2] - 1) * np.exp(-(d / sec[c, 1]) ** 2)
                        f = K[0] * l * l * np.exp(-e * e) * g_ * max(1 + K[13] * (1.7 * (n0 - .5) + 1.5 * (n1 - .5)), .03) * np.exp(-(t - s) / K[6]) * st; rho += f; ag += f * (t - s)
            x -= st * u; y -= st * v; z -= st * w; y = y if y > .002 else .004 - y * .2; s -= st; k -= dk; dk = 1 if t - s <= K[14] or sp >= 3.2 or Y <= .30 else 3 if t - s > 2.4 * K[14] and sp < 2. else 2; dk = min(dk, k + 1); st = dk * DT          # two or three frames at once where old dust drifts slowly above the lift layer
            if y > 9. or abs(x) > 40. or abs(z) > 40.: break
        o[r, 0] = rho; o[r, 1] = ag / (rho + 1e-9)
    return o
@njit(parallel=True, **FM)
def _flight(O, D, R, tn, lr, G, vlo, vs, sun, E, sky, gnd, alb, LT, K):
    """Light every filled froxel once: R (h,w,ns) density -> (h,w,ns,4) rgb emission per metre and extinction. K as in volumes._march plus 19 local self-shadow (m)."""
    h, w, ns = R.shape; o = np.zeros((h, w, ns, 4), np.float32); nl = len(LT)
    for i in prange(h):
        for j in range(w):
            dx = D[i, j, 0]; dy = D[i, j, 1]; dz = D[i, j, 2]; c = dx * sun[0] + dy * sun[1] + dz * sun[2]; ph0 = K[3] * V._hg(c, K[1]) + (1 - K[3]) * V._hg(c, K[2]); ph1 = K[3] * V._hg(c, K[1] * .6) + (1 - K[3]) * V._hg(c, K[2] * .6); ph2 = K[3] * V._hg(c, K[1] * .3) + (1 - K[3]) * V._hg(c, K[2] * .3); ph3 = .0795775; ms = K[18]; msn = 4.2 / (1 + ms + ms * ms + ms * ms * ms)
            for s in range(ns):
                rho = R[i, j, s] * K[8]
                if rho <= 1e-4: continue
                q = tn * np.exp((s + .5) * lr); du = .25 * q * lr / vs; X = O[0] + dx * q; Y = O[1] + dy * q; W = O[2] + dz * q; vx = (X - vlo[0]) / vs; vy = (Y - vlo[1]) / vs; vz = (W - vlo[2]) / vs; ax = dx * du; ay = dy * du; az = dz * du
                od = .5 * (V._smp(G, vx - ax, vy - ay, vz - az, 0) + V._smp(G, vx + ax, vy + ay, vz + az, 0)) * K[8] + rho * K[19]; sv = .5 * (V._smp(G, vx - ax, vy - ay, vz - az, 1) + V._smp(G, vx + ax, vy + ay, vz + az, 1)); cv = np.exp(-rho * K[19] * .7)
                e0 = np.exp(-od); a = K[4]; e1 = np.exp(-a * od); e2 = np.exp(-a * a * od); e3 = np.exp(-a * a * a * od); hz = 1. / (1. + max(Y - K[14], 0.) / K[15]); sv2 = sv * (.4 + .6 * cv); l0 = l1 = l2 = 0.
                for m in range(nl): a = LT[m, 0] - X; b = LT[m, 1] - Y; d = LT[m, 2] - W; d2 = a*a + b*b + d*d; u = np.exp(-K[13] * np.sqrt(d2)) * (.5 + .5 * cv) / (d2 + LT[m, 3] ** 2); l0 += u * LT[m, 4]; l1 += u * LT[m, 5]; l2 += u * LT[m, 6]
                lm = (l0, l1, l2); o[i, j, s, 3] = rho
                for k in range(3): al = alb[k]; al2 = al * al; o[i, j, s, k] = rho * (E[k] * (al * ph0 * e0 + al2 * ms * ph1 * e1 + al2 * al * ms * ms * ph2 * e2 + al2 * al2 * ms * ms * ms * ph3 * e3) * msn + al * (sky[k] * sv2 + gnd[k] * hz * cv) + al * lm[k])
    return o
@njit(parallel=True, **FM)
def _fmarch(O, D, Z, Q, tn, lr, B, asp, cut):
    """Integrate the lit froxels Q (h,w,ns,4; slices tn * exp(i * lr)) along rays, exactly up to the three depth limits Z (n,3). B rows: right, up, forward; asp = tan half fov. -> V (n,3,4)"""
    n = len(D); V_ = np.empty((n, 3, 4), np.float32); h, w, ns = Q.shape[:3]; el = np.exp(lr)
    for r in prange(n):
        dx = D[r, 0]; dy = D[r, 1]; dz = D[r, 2]; f = dx * B[2, 0] + dy * B[2, 1] + dz * B[2, 2]; px = (dx * B[0, 0] + dy * B[0, 1] + dz * B[0, 2]) / f / asp[0]; py = (dx * B[1, 0] + dy * B[1, 1] + dz * B[1, 2]) / f / asp[1]; x = min(max((px + 1) * .5 * w - .5, 0.), w - 1.001); y = min(max((1 - py) * .5 * h - .5, 0.), h - 1.001); i = int(y); j = int(x); y -= i; x -= j; w0 = (1-y)*(1-x); w1 = (1-y)*x; w2 = y*(1-x); w3 = y*x
        S0 = S1 = S2 = 0.; Tr = 1.; t = tn
        for m in range(3): V_[r, m, 0] = V_[r, m, 1] = V_[r, m, 2] = V_[r, m, 3] = -1.
        for s in range(ns):
            if Tr < cut: break
            e = t * el; q00 = Q[i, j, s]; q01 = Q[i, j+1, s]; q10 = Q[i+1, j, s]; q11 = Q[i+1, j+1, s]; rho = q00[3] * w0 + q01[3] * w1 + q10[3] * w2 + q11[3] * w3
            if rho > 1e-5:
                k0 = (q00[0] * w0 + q01[0] * w1 + q10[0] * w2 + q11[0] * w3) / rho; k1 = (q00[1] * w0 + q01[1] * w1 + q10[1] * w2 + q11[1] * w3) / rho; k2 = (q00[2] * w0 + q01[2] * w1 + q10[2] * w2 + q11[2] * w3) / rho
                for m in range(3):
                    z = Z[r, m]
                    if t <= z < e: att = np.exp(-rho * (z - t)); g_ = Tr * (1 - att); V_[r, m, 0] = S0 + g_ * k0; V_[r, m, 1] = S1 + g_ * k1; V_[r, m, 2] = S2 + g_ * k2; V_[r, m, 3] = Tr * att
                att = np.exp(-rho * (e - t)); g_ = Tr * (1 - att); S0 += g_ * k0; S1 += g_ * k1; S2 += g_ * k2; Tr *= att
            else:
                for m in range(3):
                    if t <= Z[r, m] < e: V_[r, m, 0] = S0; V_[r, m, 1] = S1; V_[r, m, 2] = S2; V_[r, m, 3] = Tr
            t = e
        for m in range(3):
            if Z[r, m] <= tn: V_[r, m, 0] = V_[r, m, 1] = V_[r, m, 2] = 0.; V_[r, m, 3] = 1.
            elif V_[r, m, 3] < 0: V_[r, m, 0] = S0; V_[r, m, 1] = S1; V_[r, m, 2] = S2; V_[r, m, 3] = Tr
    return V_

@functools.lru_cache(2)
def _eddies(c):
    """Turbulence tile without its smallest eddies (blur c in cells): they fold the dust into popcorn, Flow._mix() replaces them."""
    from scipy.ndimage import gaussian_filter; return f32(gaussian_filter(_turb(), (c, c, c, 0), mode='wrap')) if c else _turb()
BOX = ((-9.5, 0, -8.), (9.5, 3.6, 9.5)); VOX = .10
def grid(box=BOX, vox=VOX):
    """Centres (n,3) of the light grid: ray-trace the sun against the scene there and pass the result (n,) as sunvis."""
    vd = np.ceil(np.subtract(box[1], box[0]) / vox).astype(int); return np.stack(np.meshgrid(*[o + (np.arange(n) + .5) * vox for o, n in zip(box[0], vd)], indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
class Flow(V.Puffs):
    """Lit dust volume at time t from blow() history, for one camera. Use as V.dust(..., engine=Flow(...)). sunvis = 0..1 at the points of grid() puts the real shadow of the ship into the dust.
    lift scales the density, sectors [(azimuth deg from +Z towards +X, half width deg, gain)] thins or thickens the dust by direction, open_ (r0, r1 m) keeps the air clear close to the camera, avoid (a, b, r0, r1) the skin of a hull with the axis a-b, mixing = size (m) of the eddies that blur one second old dust, res = froxel height in pixels, ss = samples through each froxel (more = less mottling), lid = where the dust fades out below the lid of the box (parts of its height)."""
    def __init__(s, F, cam, t, W, H, sun_dir, sun_rgb, sky_rgb, albedo=(.60, .39, .25), ground_rgb=None, lights=(), sunvis=None, sectors=(), lift=.55, thresh=2.2, layer=.085, turb=(.10, .20), tile=.33, fall=2.6, settle=.10, life=3., clean=(.5, .55), center=(0, 0), patch=1., 
                 near=.7, far=17., slices=130, res=380, vox=VOX, box=BOX, g1=.68, g2=-.22, mix=.70, ms=.55, msw=.60, gain=1., light_k=.9, ground_h=1.6, cut=.01, local=.10, soft=.75, sky_dirs=5, open_=None, avoid=None, mixing=.065, cutoff=1.6, ss=1, coarse=.45, lid=(.97, .62)):
        s.n = 1; s.sun = g.norm(np.asarray(sun_dir, float)); s.E = np.asarray(sun_rgb, float); s.sky = np.asarray(sky_rgb, float); alb = np.asarray(albedo, float); s.T = V._tex(); N = _eddies(cutoff); k0 = max(int((t - life - F['t0']) / F['dt']) - 1, 0); k1 = int((t - F['t0']) / F['dt']) + 1; A = np.ascontiguousarray(F['V'][k0:max(k1, k0 + 1)]); T0 = F['t0'] + k0 * F['dt']
        K = f32([lift, thresh, layer, *turb, tile, fall, settle, life, clean[0] + clean[1] * (T0 - F['t0']), clean[1], *center, patch, coarse]); sec = f32([[np.radians(a), np.radians(b), c] for a, b, c in sectors]).reshape(-1, 3); ck = f32(cam.pos)
        def trace(P, xi):
            """Density and age at P; what the clear zones remove anyway is not traced at all."""
            b = f32(F['V'].shape[1:4:2]) * F['h']; q = P[:, ::2] - f32(F['lo'][::2]); w = smooth(np.minimum(q, b - q).min(1), .5, 2.3) * smooth(P[:, 1], lid[0] * box[1][1], lid[1] * box[1][1])          # soft at the lid and at the walls of the box, where the simulation piles dust up into pillars
            if open_: w = w * smooth(np.linalg.norm(P - ck, axis=1), *open_)
            if avoid: a, b = f32(avoid[0]), f32(avoid[1]) - f32(avoid[0]); u = np.clip((P - a) @ b / (b @ b), 0, 1); w = w * smooth(np.linalg.norm(P - a - u[:, None] * b, axis=1), *avoid[2:])
            r = np.zeros((len(P), 2), np.float32); m = w > .006
            if m.any(): r[m] = _trace(f32(P[m]), f32(xi)[m], A, F['q'], F['lo'], F['h'], T0, F['dt'], t, N, s.T, K, sec); r[:, 0] *= w
            return r
        s.trace = trace
        # world light grid
        s.vs = vox; s.vlo = f32(box[0]); vd = np.ceil((np.subtract(box[1], box[0])) / vox).astype(int); C = [o + (np.arange(n) + .5) * vox for o, n in zip(s.vlo, vd)]; c2 = [c[::2] + vox / 2 for c in C]; Q = np.stack(np.meshgrid(*c2, indexing='ij'), -1).reshape(-1, 3); lo_ = s.trace(Q, np.zeros(len(Q)))[:, 0].reshape([len(c) for c in c2]); up = lambda a: a.repeat(2, 0).repeat(2, 1).repeat(2, 2)[:vd[0], :vd[1], :vd[2]]
        s.mask = m = _dil(lo_ > .010, 2); m = up(m); Q = np.stack(np.meshgrid(*C, indexing='ij'), -1)[m]; rho = np.zeros(vd, np.float32); rho[m] = s.trace(Q, np.zeros(len(Q)))[:, 0]
        if sunvis is not None: sv = np.asarray(sunvis, np.float32).reshape(vd)
        dirs = [(0, 1, 0)] + [(np.cos(a) * .77, .64, np.sin(a) * .77) for a in (.6, 2.17, 3.74, 5.31)][:sky_dirs - 1]
        with V.ThreadPoolExecutor(4) as ex: od, *vis = ex.map(lambda d: V._sweep(rho, d, vox), [s.sun, *dirs])
        if sunvis is not None: od = od + 7. * (1 - sv) / gain
        s.G = f32(np.stack([od, sum(np.exp(-.38 * v) for v in vis) / len(dirs)], -1)); s.alb = f32(alb); s.gnd = f32(alb * (s.E * max(s.sun[1], 0) / np.pi + s.sky) * .30 if ground_rgb is None else ground_rgb); s.LT = f32(np.asarray(lights, float).reshape(-1, 7)); s.K = f32([0, g1, g2, mix, ms, 0, 0, 0, gain, 0, 0, 0, 0, light_k, 0, ground_h, 0, cut, msw, local])
        # froxels
        h = min(res, H); w = round(h * W / H); D = f32(cam.rays(w, h)); s.tn = near; s.lr = np.log(far / near) / slices; s.O = O = f32(cam.pos); L = max(W, H); s.asp = f32([W / L * 18 / cam.focal, H / L * 18 / cam.focal]); s.B = f32([cam.r, cam.u, cam.f]); d2 = np.array(s.mask.shape); R = np.zeros((h, w, slices), np.float32)
        for a in range(0, slices, 10):          # fixed, evenly spread sample depths: no grain and nothing that flickers from frame to frame
            b = min(a + 10, slices); r = np.zeros((h, w, b - a), np.float32); age = np.zeros_like(r)
            for m in range(ss):
                e = near * np.exp((np.arange(a, b) + (m + .5) / ss) * s.lr); P = O + D[:, :, None] * f32(e)[..., None]; i = np.floor((P - s.vlo) / (2 * vox)).astype(np.int32); ok = ((i >= 0) & (i < d2)).all(-1); i[~ok] = 0; ok &= s.mask[i[..., 0], i[..., 1], i[..., 2]]; q = P[ok]
                if len(q): q = s.trace(q, np.zeros(len(q), np.float32)); r[ok] += q[:, 0] / ss; age[ok] += q[:, 1] * q[:, 0] / ss
            if mixing: r = s._mix(r, age / (r + 1e-9), mixing * h / (2 * s.asp[1]) / (near * np.exp((np.arange(a, b) + .5) * s.lr)))
            R[..., a:b] = r
        if soft: R = _soft(R, soft)
        s.Q = _flight(s.O, D, R, s.tn, s.lr, s.G, s.vlo, s.vs, f32(s.sun), f32(s.E), f32(s.sky), s.gnd, s.alb, s.LT, s.K)
    @staticmethod
    def _mix(r, age, sg):
        """Turbulent mixing below the scale of the simulation: the older the dust, the softer its edges (sg = blur in pixels per slice). Without it back-traced dust stays razor sharp and looks like popcorn."""
        for k, q in enumerate(sg):
            x = np.ascontiguousarray(r[..., k])
            if x.max() <= 0: continue
            for f, w0 in ((.45, .85), (1.2, .75)): b = cv2.GaussianBlur(x, (0, 0), max(q * f, .3)); w = np.clip(cv2.GaussianBlur(x * age[..., k], (0, 0), max(q * f, .3)) / (b + 1e-6) / (.5 if f < 1 else 1.1), 0, 1) * w0; x = x * (1 - w) + b * w
            r[..., k] = x
        return r
    def trans(s, P):
        """Transmittance from the camera to the points P (n,3)."""
        d = np.asarray(P, float) - s.O; z = np.linalg.norm(d, axis=1); D = f32(d / np.maximum(z, 1e-6)[:, None]); return s._run(D, np.c_[z, z, z])[:, 0, 3] * (d @ s.B[2] > .05)
    def _run(s, D, Z, J=None): return _fmarch(s.O, f32(D), f32(Z), s.Q, s.tn, s.lr, s.B, s.asp, s.K[17])
    def layer(s, out, cam, inside=()):
        f = np.float32
        def run(D, Z, J):
            gas = [q(D, Z, J) for q in inside]; zp = np.full(len(D), V.INF, f); Sg = np.zeros((len(D), 2, 3), f); Tg = np.ones((len(D), 2, 1), f)
            if gas: w = [v[:, 1, :3].sum(1) + 1e-9 for v, _ in gas]; zp = (sum(a * z for a, (_, z) in zip(w, gas)) / sum(w)).astype(f); Sg = sum(v[..., :3] for v, _ in gas); Tg = np.prod([v[..., 3:] for v, _ in gas], 0)
            M = s._run(D, np.c_[Z, zp], J); r = M[:, :2].copy(); r[..., :3] += np.where(zp[:, None] < Z, M[:, 2:3, 3], M[:, :2, 3])[..., None] * Sg; r[..., 3:] *= Tg; return r
        return run
@njit(parallel=True, **FM)
def _dil(m, r):
    a, b, c = m.shape; o = np.zeros((a, b, c), np.bool_)
    for i in prange(a):
        for j in range(b):
            for k in range(c):
                f = False
                for x in range(max(i - r, 0), min(i + r + 1, a)):
                    for y in range(max(j - r, 0), min(j + r + 1, b)):
                        for z in range(max(k - r, 0), min(k + r + 1, c)): f |= m[x, y, z]
                o[i, j, k] = f
    return o
def _soft(R, s):
    """Small separable blur (3 taps per axis, in place) that removes froxel sampling noise."""
    a = np.exp(-.5 / (s * s)); c = 1 / (1 + 2 * a); k = f32([a * c, c, a * c])
    for i in range(R.shape[2]):
        x = np.ascontiguousarray(R[..., i])
        if x.any(): R[..., i] = cv2.sepFilter2D(x, -1, k, k, borderType=cv2.BORDER_REPLICATE)
    _softz(R, a * c, c); return R
@njit(parallel=True, **FM)
def _softz(R, a, c):
    h, w, n = R.shape
    for i in prange(h):
        for j in range(w):
            p = R[i, j, 0]
            for k in range(n): q = R[i, j, k]; R[i, j, k] = c * q + a * (p + R[i, j, min(k + 1, n - 1)]); p = q
