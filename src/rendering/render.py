"""CPU path-tracing backend (Mitsuba 3 / Embree / LLVM) + OIDN. A Scene is a list of (Mesh, material)."""
import os, sys, time, fcntl, numpy as np
def _process_gate(n=3):
    """At most n processes that hold scenes in memory at once (about 4 GB each on a 15 GB box). The slot is kept until the process ends. HS_NOGATE=1 skips it."""
    if os.environ.get('HS_NOGATE'): return None
    fs = [open(f'/dev/shm/hs_proc{i}', 'w') for i in range(n)]; t = time.time(); told = False
    while True:
        for f in fs:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
            except OSError: pass
        if not told and time.time() - t > 3: told = True; print('waiting for a free process slot (3 heavy processes are running)', file=sys.stderr, flush=True)
        time.sleep(.5)
_GATE = _process_gate()
import mitsuba as mi, drjit as dr
mi.set_variant('llvm_ad_rgb'); mi.set_log_level(mi.LogLevel.Error)
from ..core import geo as g
from . import materials as M
from .oidn import denoise
ST = mi.ScalarTransform4f

class Camera:
    """focal in full-frame mm mapped to the LONG side (36 mm) of the frame. fstop -> real DoF; focus: distance or point."""
    def __init__(s, pos, look, focal=35, up=(0, 1, 0), fstop=None, focus=None, roll=0.):
        s.pos = np.asarray(pos, float); s.look = np.asarray(look, float); s.focal = focal; s.fstop = fstop; f = g.norm(s.look - s.pos); up = np.asarray(up, float)
        if roll: up = g.R(f, roll)[:3, :3] @ up
        s.up = up; s.f = f; s.r = g.norm(np.cross(f, up)); s.u = np.cross(s.r, f)
        s.focus = np.linalg.norm(s.look - s.pos) if focus is None else (float(focus) if np.isscalar(focus) else abs((np.asarray(focus, float) - s.pos) @ f))
    def fov(s): return 2 * np.degrees(np.arctan(18. / s.focal))
    def rays(s, W, H):
        """Per-pixel unit directions (H,W,3), matching the rendered image."""
        t = 18. / s.focal; L = max(W, H); x = (np.arange(W) + .5 - W / 2) / (L / 2) * t; y = -(np.arange(H) + .5 - H / 2) / (L / 2) * t; X, Y = np.meshgrid(x, y); return g.norm(s.f + X[..., None] * s.r + Y[..., None] * s.u)
    def dict(s, W, H):
        d = {'type': 'perspective', 'fov': s.fov(), 'fov_axis': 'larger', 'near_clip': .005, 'far_clip': 1e7, 'to_world': ST().look_at(s.pos.tolist(), (s.pos + s.f).tolist(), s.up.tolist()), 'sampler': {'type': 'independent'},
             'film': {'type': 'hdrfilm', 'width': W, 'height': H, 'rfilter': {'type': 'box'}, 'pixel_format': 'rgb', 'component_format': 'float32'}}
        if s.fstop: d.update(type='thinlens', aperture_radius=s.focal * 1e-3 / s.fstop / 2, focus_distance=float(s.focus))
        return d

class Scene:
    def __init__(s): s.items = {}; s.extra = {}; s.inst = []; s.n = 0
    def add(s, mesh, mat, tf=None):
        """mat: registry name (str), materials.Mat, or a callable result. Meshes sharing a material are merged."""
        if mesh is None or len(mesh.F) == 0: return s
        if isinstance(mat, str): mat = M.get(mat)
        if mesh.N is None: mesh = mesh.smooth(35)
        if mat.uv and mesh.UV is None: mesh = mesh.boxuv(mat.uv)
        if tf is not None: mesh = mesh.tf(tf)
        s.items.setdefault(id(mat), (mat, []))[1].append(mesh); return s
    def add_parts(s, parts, tf=None):
        for m, mt in parts: s.add(m, mt, tf)
        return s
    def instance(s, parts, tfs):
        """parts [(Mesh, mat)...] instanced at many 4x4 transforms (cheap memory)."""
        s.inst.append((parts, [np.asarray(x, float) for x in tfs])); return s
    def light(s, name, d): s.extra[name] = quad_light(name, d) if isinstance(d, dict) and d.get('type') == 'rectangle' and 'emitter' in d else d; return s
    # --- lights
    def hdri(s, path, scale=1., yaw=0.): return s.light('env', {'type': 'envmap', 'filename': path, 'scale': scale, 'to_world': ST().rotate([0, 1, 0], yaw)})
    def env_array(s, rgb, scale=1.):
        """Equirect HDR numpy array (H,W,3). Use envmap() below to build one with a soft sun disc."""
        return s.light('env', {'type': 'envmap', 'bitmap': mi.Bitmap(np.asarray(rgb, np.float32)), 'scale': scale})
    def constant(s, rgb): return s.light('const', {'type': 'constant', 'radiance': {'type': 'rgb', 'value': list(rgb)}})
    def sun(s, to_sun, irradiance, name='sun'): return s.light(name, {'type': 'directional', 'direction': (-np.asarray(to_sun, float)).tolist(), 'irradiance': {'type': 'rgb', 'value': list(irradiance)}})
    def softbox(s, pos, look, w, h, rgb, name=None):
        s.n += 1; return s.light(name or f'box{s.n}', {'type': 'rectangle', 'to_world': ST().look_at(list(map(float, pos)), list(map(float, look)), [0.013, 1, 0.017]).scale([w / 2, h / 2, 1]), 'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': list(rgb)}}, 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0}}})
    def ball(s, pos, r, rgb): s.n += 1; return s.light(f'ball{s.n}', {'type': 'sphere', 'center': list(map(float, pos)), 'radius': r, 'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': list(rgb)}}})
    # --- build
    def build(s):
        d = {'type': 'scene'}; k = 0
        for mat, ms in s.items.values(): d[f'm{k}'] = to_mi(g.join(ms), mat, k); k += 1
        for q, (parts, tfs) in enumerate(s.inst):
            grp = {'type': 'shapegroup'}
            for m, mat in parts:
                mat = M.get(mat) if isinstance(mat, str) else mat; m = m if m.N is not None else m.smooth(35); m = m.boxuv(mat.uv) if mat.uv and m.UV is None else m; grp[f's{k}'] = to_mi(m, mat, k); k += 1
            d[f'g{q}'] = grp
            for i, tf in enumerate(tfs): d[f'i{q}_{i}'] = {'type': 'instance', 'shapegroup': {'type': 'ref', 'id': f'g{q}'}, 'to_world': ST(tf)}
        d.update(s.extra); return mi.load_dict(d, parallel=False)

def quad_light(name, d):
    """A 'rectangle' area light as a two-triangle mesh. Mitsuba writes the frame of a rectangle into the compiled kernel, so a light that moves would cost a new compilation (15-40 s) every frame."""
    M_ = d['to_world']; M_ = np.array(M_.matrix if hasattr(M_, 'matrix') else M_, float).reshape(4, 4); P = np.array([[-1, -1, 0, 1], [1, -1, 0, 1], [1, 1, 0, 1], [-1, 1, 0, 1.]]) @ M_.T; n = np.linalg.inv(M_[:3, :3]).T @ [0, 0, 1.]; n /= np.linalg.norm(n)
    F = np.array([[0, 1, 2], [0, 2, 3]]); F = F if np.cross(P[1, :3] - P[0, :3], P[2, :3] - P[0, :3]) @ n > 0 else F[:, ::-1]; p = mi.Properties(); p['mesh_bsdf'] = mi.load_dict(d.get('bsdf', {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': 0}})); p['mesh_emitter'] = mi.load_dict(d['emitter'])
    x = mi.Mesh(name, 4, 2, has_vertex_normals=True, has_vertex_texcoords=True, props=p); q = mi.traverse(x); q['vertex_positions'] = mi.Float(_al(P[:, :3], np.float32)); q['vertex_normals'] = mi.Float(_al(np.tile(n, 4), np.float32)); q['vertex_texcoords'] = mi.Float(_al([0, 0, 1, 0, 1, 1, 0, 1], np.float32)); q['faces'] = mi.UInt32(_al(F, np.uint32)); q.update(); return x

def _al(a, dt):
    """Flat copy on a 64-byte boundary. Dr.Jit reads numpy memory in place and compiles other gathers when it is not aligned: by chance, so frames of one shot kept getting new kernels (35-45 s each)."""
    a = np.asarray(a).ravel(); b = np.empty(a.size + 64 // np.dtype(dt).itemsize, dt); o = (-b.ctypes.data % 64) // b.itemsize; b[o:o + a.size] = a; return b[o:o + a.size]
def to_mi(m, mat, k=0):
    p = mi.Properties(); p['mesh_bsdf'] = mat.bsdf()
    if mat.emit is not None: p['mesh_emitter'] = mi.load_dict({'type': 'area', 'radiance': mat.emit if isinstance(mat.emit, dict) else {'type': 'rgb', 'value': list(mat.emit)}})
    uv = m.UV is not None; x = mi.Mesh(f'mesh{k}', len(m.V), len(m.F), has_vertex_normals=True, has_vertex_texcoords=uv, props=p); q = mi.traverse(x)
    q['vertex_positions'] = mi.Float(_al(m.V, np.float32)); q['vertex_normals'] = mi.Float(_al(m.N, np.float32)); q['faces'] = mi.UInt32(_al(m.F, np.uint32))
    if uv: q['vertex_texcoords'] = mi.Float(_al(np.c_[m.UV[:, 0], m.UV[:, 1] + (.004 * m.UV[:, 0] if mat.bump is not None else 0)]   # tiny shear: Mitsuba bumpmap is NaN where dp_du is parallel to world Z
        , np.float32))
    q.update(); return x

CAP = 4.2e6   # samples per wavefront pass (W*H*spp): keeps peak RAM low with no measurable speed loss
def slot(n=2):
    """At most n heavy renders at once on this 4-core box (shared by every process)."""
    fs = [open(f'/dev/shm/hs_slot{i}', 'w') for i in range(n)]
    while True:
        for f in fs:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
            except OSError: pass
        time.sleep(.15)

def sensor(d):
    """Camera dict -> Mitsuba sensor whose lens values are variables. As plain numbers Dr.Jit writes them into the kernel, so every focus pull compiled a new one (35-45 s per frame)."""
    s = mi.load_dict(d); q = mi.traverse(s); k = [x for x in ('aperture_radius', 'focus_distance') if x in q]
    for x in k: q[x] = dr.opaque(mi.Float, float(np.ravel(q[x])[0]))
    if k: q.update()
    return s
_INT = {}
def sample(ms, sen, spp, seed, depth=8, volpath=False, aovs='al:albedo,nn:sh_normal,dd:depth', rr=5):
    """One wavefront pass -> (H,W,3 + aov channels). Mitsuba's own nested `aov` integrator traces the light transport twice; here colour and features are two renders with the same seed,
    which gives the same camera rays and the same picture for half the time and half the compilation."""
    I = _INT.get(k := (depth, volpath, rr)) or _INT.setdefault(k, mi.load_dict({'type': 'volpath' if volpath else 'path', 'max_depth': depth, 'rr_depth': rr})); A = _INT.get(aovs) or _INT.setdefault(aovs, mi.load_dict({'type': 'aov', 'aovs': aovs})); seed = int(seed) % 4294967291
    c = np.array(mi.render(ms, sensor=sen, integrator=I, spp=spp, seed=seed), np.float32)[..., :3]; a = np.array(mi.render(ms, sensor=sen, integrator=A, spp=spp, seed=seed), np.float32); return np.concatenate([c, a[..., a.shape[2] - _nch(aovs):]], -1)
def _nch(aovs): return sum({'albedo': 3, 'sh_normal': 3, 'geo_normal': 3, 'position': 3, 'uv': 2, 'depth': 1}.get(x.split(':')[1], 1) for x in aovs.split(','))
def render(scene, cam, W=540, H=960, spp=32, depth=8, volpath=False, seed=0, dn=True, clamp=40., verbose=True):
    """-> dict(rgb linear HDR, alb, nrm, depth, raw). `scene` may be a Scene or a list of (Scene|mi scene, Camera) sub-frames for true motion blur.
    volpath=True lets light pass through `alpha`/glass_thin materials (visor, canopy) for shadow rays."""
    lock = slot(); t0 = time.time(); subs = scene if isinstance(scene, list) else [(scene, cam)]; acc = None; tot = 0
    cap = max(1, int(CAP // (W * H))); n = max(1, round(spp / len(subs)))
    for si, (sc, cm) in enumerate(subs):
        ms = sc.build() if isinstance(sc, Scene) else sc; sen = sensor(cm.dict(W, H)); left = n; k = 0
        while left > 0:
            c = min(cap, left); im = sample(ms, sen, c, seed * 7919 + si * 101 + k, depth, volpath); bad = np.isnan(im[..., :3]).any(-1).mean(); im = np.nan_to_num(im, posinf=0, neginf=0)
            if bad > 2e-4 and verbose and not k: print(f'WARNING: {bad:.2%} NaN pixels (they render black)', flush=True)
            acc = im * c if acc is None else acc + im * c; tot += c; left -= c; k += 1
    im = acc / tot; rgb = im[..., :3]
    if clamp: l = rgb.max(-1, keepdims=True); rgb = rgb * np.minimum(1, clamp / np.maximum(l, 1e-6))
    out = dict(raw=rgb, alb=im[..., 3:6], nrm=im[..., 6:9], depth=im[..., 9]); out['rgb'] = denoise(rgb, out['alb'], out['nrm']) if dn else rgb; lock.close()
    if verbose: print(f'render {W}x{H} {tot}spp {time.time() - t0:.1f}s', flush=True)
    return out

def envmap(W=2048, sky=lambda d: np.zeros(d.shape), suns=()):
    """Equirect HDR from sky(dirs)->rgb plus suns [(to_sun, angular_radius_deg, irradiance_rgb)] (soft, importance-sampled)."""
    H = W // 2; u = (np.arange(W) + .5) / W; v = (np.arange(H) + .5) / H; U, V_ = np.meshgrid(u, v); th = V_ * np.pi; ph = U * 2 * np.pi; d = np.stack([np.sin(ph) * np.sin(th), np.cos(th), -np.cos(ph) * np.sin(th)], -1); im = np.asarray(sky(d), np.float32).copy()
    for to, r, E in suns:
        c = d @ g.norm(np.asarray(to, float)); m = c > np.cos(np.radians(r)); m = m if m.any() else c == c.max(); sa = (np.sin(th) * (np.pi / H) * (2 * np.pi / W))[m].sum(); im[m] += np.asarray(E, np.float32) / sa
    return im
