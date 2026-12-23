"""Film finishing in scene-linear Rec.709 -> display. All deterministic per frame seed."""
import numpy as np, cv2
def aces(x):
    """ACES filmic (Hill RRT+ODT fit)."""
    a = np.array([[.59719, .35458, .04823], [.076, .90834, .01566], [.0284, .13383, .83777]]); b = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]]); v = x @ a.T; v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .432951) + .238081); return np.clip(v @ b.T, 0, 1)
def bloom(x, thresh=1., strength=.12, radius=1.):
    """Energy-preserving multi-scale glare; keeps detail (soft knee, no milky veil)."""
    h, w = x.shape[:2]; l = x.max(-1, keepdims=True); s = np.minimum(x * np.clip((l - thresh) / np.maximum(l, 1e-6), 0, 1), 60).astype(np.float32); o = np.zeros_like(s); W = (.36, .27, .18, .12, .07)
    for k, q in enumerate(W): d = 2 ** (k + 1); t = cv2.resize(s, (max(4, w // d), max(4, h // d)), interpolation=cv2.INTER_AREA); t = cv2.GaussianBlur(t, (0, 0), 2.2 * radius * h / 1920 + .6); o += q * cv2.resize(t, (w, h), interpolation=cv2.INTER_CUBIC)
    return x + strength * np.maximum(o, 0)
def warp(x, k=0., ca=0.):
    """Lens distortion k (+barrel) and lateral chromatic aberration ca (fraction at the corner)."""
    h, w = x.shape[:2]; Y, X = np.mgrid[:h, :w].astype(np.float32); cx, cy = (w - 1) / 2, (h - 1) / 2; R = np.hypot(cx, cy); u = (X - cx) / R; v = (Y - cy) / R; r2 = u * u + v * v; o = np.empty_like(x); x = np.log1p(np.maximum(x, 0)) if k or ca else x   # resample in log so small HDR highlights cannot ring to black
    lo = cv2.erode(np.ascontiguousarray(x, np.float32), np.ones((3, 3), np.uint8)) if k or ca else None
    for c, q in enumerate((1 + ca, 1, 1 - ca)):
        f = (1 + k * r2) / (1 + max(k, 0)) * (1 + (q - 1) * r2); mx = (u * f * R + cx).astype(np.float32); my = (v * f * R + cy).astype(np.float32); rm = lambda a, m: cv2.remap(np.ascontiguousarray(a, np.float32), mx, my, m, borderMode=cv2.BORDER_REFLECT)
        o[..., c] = np.maximum(rm(x[..., c], cv2.INTER_CUBIC), rm(lo[..., c], cv2.INTER_LINEAR)) if k or ca else rm(x[..., c], cv2.INTER_LINEAR)
    return np.maximum(np.expm1(o) if k or ca else o, 0)
def grade(x, exposure=0., contrast=1., sat=1., temp=0., lift=(0, 0, 0), gain=(1, 1, 1), split=None, tonemap=True):
    """exposure in stops; temp>0 warmer; split=(shadow_rgb, highlight_rgb) multipliers."""
    x = x * 2. ** exposure * np.array([1 + .1 * temp, 1, 1 - .1 * temp]) * np.asarray(gain)
    if contrast != 1: x = .18 * np.power(np.maximum(x, 1e-6) / .18, contrast)
    l = (x @ [.2126, .7152, .0722])[..., None]
    if split is not None: t = l / (l + .18); x = x * (np.asarray(split[0]) * (1 - t) + np.asarray(split[1]) * t)
    x = np.maximum(l + (x - l) * sat, 0) + np.asarray(lift); y = aces(x) if tonemap else np.clip(x, 0, 1); return np.where(y <= .0031308, y * 12.92, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - .055)
GRAIN = .0062   # one film stock for the whole film (about 1 level rms at 1080x1920); a shot can only switch it off with grain=0
def finish(hdr, seed=0, bloom_t=1., bloom_s=.1, vignette=.22, k=.02, ca=.0008, grain=.012, sharpen=.25, **gr):
    x = warp(bloom(np.asarray(hdr, np.float32), bloom_t, bloom_s).astype(np.float32), k, ca); h, w = x.shape[:2]; Y, X = np.mgrid[:h, :w]; r2 = ((X - w / 2) / (w / 2)) ** 2 * .35 + ((Y - h / 2) / (h / 2)) ** 2 * .65; x = x * (1 - vignette * r2 ** 1.3)[..., None]; y = grade(x, **gr)
    if sharpen: y = y + sharpen * (y - cv2.GaussianBlur(y, (0, 0), 1.0 * h / 1920 + .35))
    if grain: grain = GRAIN; n = np.random.default_rng(seed).normal(size=(h, w, 1)).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), .6 * h / 1920 + .2)[..., None]; l = y.mean(-1, keepdims=True); y = y + grain * n / n.std() * (.35 + l * (1 - l) * 2)
    return np.clip(y, 0, 1)
def fog(hdr, depth, color, density, H=None, horizon=None):
    """Exponential aerial perspective; color rgb or HxWx3. depth==0 (sky) is left alone unless horizon given."""
    d = np.where(depth <= 0, 1e9 if horizon else 0, depth); t = np.exp(-density * d)[..., None]; return hdr * t + np.asarray(color) * (1 - t)
def save(path, img, q=95):
    import os; os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); cv2.imwrite(path, (np.clip(img, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
def sheet(imgs, cols=4, h=600, labels=None):
    r = [cv2.resize(np.asarray(i, np.float32), (int(i.shape[1] * h / i.shape[0]), h), interpolation=cv2.INTER_AREA).copy() for i in imgs]
    if labels:
        for i, t in enumerate(labels): u = np.ascontiguousarray(np.clip(r[i], 0, 1) * 255).astype(np.uint8); cv2.putText(u, str(t)[:44], (8, 24), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); r[i] = u.astype(np.float32) / 255
    w = max(a.shape[1] for a in r); r = [np.pad(a, ((0, 0), (0, w - a.shape[1]), (0, 0))) for a in r]; r += [np.zeros_like(r[0])] * (-len(r) % cols); return np.concatenate([np.concatenate(r[i:i + cols], 1) for i in range(0, len(r), cols)])
