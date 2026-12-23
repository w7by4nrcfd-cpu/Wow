"""Sound synthesis toolbox (NumPy / SciPy only, no samples). Mono sources are (N,) arrays, the mix is (N,2) at 48 kHz. Everything is seeded, so the track is reproducible."""
import functools, zlib, numpy as np
from scipy import signal as sg
SR = 48000; TAU = 2 * np.pi
def rng(tag): return np.random.default_rng(zlib.crc32(str(tag).encode()))
def T(d): return np.arange(int(round(d * SR))) / SR
def db(x): return 10 ** (x / 20)
def noise(d, tag=0, color=0.):
    """White noise; color = spectral slope in dB per octave (-3 pink, -6 brown)."""
    n = int(round(d * SR)); X = np.fft.rfft(rng(tag).normal(size=n)); f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.); X *= (f / 1000) ** (color / 6.02); x = np.fft.irfft(X, n); return x / x.std()
def adsr(d, a=.01, r=.1, hold=None, curve=2.):
    """Attack - hold - release; without hold the release starts r seconds before the end."""
    t = T(d); e = np.clip(t / max(a, 1e-4), 0, 1) ** .7; e1 = d - r if hold is None else a + hold; return e * np.clip(1 - (t - e1) / max(r, 1e-4), 0, 1) ** curve
def decay(d, tau, a=.002): t = T(d); return np.clip(t / a, 0, 1) * np.exp(-t / tau)
def curve(d, pts, kind='lin'):
    """Automation line through (time, value) points; kind 'exp' interpolates the logarithm (pitch, cutoff)."""
    t, v = np.array(pts, float).T; x = T(d); return np.exp(np.interp(x, t, np.log(v))) if kind == 'exp' else np.interp(x, t, v)
def osc(f, d=None, shape='sin', ph=0.):
    """Oscillator with constant or time-varying frequency; saw and square are band limited by additive synthesis."""
    f = np.full(int(round(d * SR)), float(f)) if np.isscalar(f) else np.asarray(f, float); p = TAU * np.cumsum(f) / SR + ph
    if shape == 'sin': return np.sin(p)
    K = int(min(16000 / max(f.min(), 20), 70)); o = np.zeros(len(f)); st = 1 if shape == 'saw' else 2
    for k in range(1, K + 1, st): o += np.sin(k * p) / k * np.clip((19000 - k * f) / 3000, 0, 1)
    return o * (.6 if st == 1 else .8)
def add(*xs):
    """Sum of mono sounds of different length."""
    o = np.zeros(max(len(x) for x in xs))
    for x in xs: o[:len(x)] += x
    return o
def filt(x, lo=None, hi=None, order=2):
    if lo and hi: s = sg.butter(order, [lo, hi], 'band', fs=SR, output='sos')
    elif lo: s = sg.butter(order, lo, 'high', fs=SR, output='sos')
    else: s = sg.butter(order, hi, 'low', fs=SR, output='sos')
    return sg.sosfilt(s, x, axis=0)
def sweep(x, fn, n=1024):
    """Time-varying filter: fn(f, t) -> gain on the STFT grid. f in Hz (F,1), t in seconds (1,K)."""
    f, t, X = sg.stft(x, SR, nperseg=n, noverlap=n * 3 // 4); return sg.istft(X * fn(f[:, None], t[None]), SR, nperseg=n, noverlap=n * 3 // 4)[1][:len(x)]
def band(fc, q=1.): return lambda f, t: np.exp(-(np.log2(np.maximum(f, 1.) / fc(t)) / q) ** 2)
def lowpass(fc, s=2.): return lambda f, t: 1 / (1 + (f / fc(t)) ** (2 * s)) ** .5
def L(*pts):
    """Log-interpolated control line for band() and lowpass()."""
    a, b = np.array(pts, float).T; return lambda t: np.exp(np.interp(t, a, np.log(b)))
def sat(x, k=1.5): return np.tanh(x * k) / np.tanh(k)
def modal(d, freqs, amps, taus, tag=0):
    """Struck object: decaying partials."""
    t = T(d); r = rng(tag); return sum(a * np.exp(-t / q) * np.sin(TAU * f * t + r.uniform(0, 6)) for f, a, q in zip(freqs, amps, taus))
def metal(d, f0, tag=0, n=14, bright=1., ring=.35, spread=1.):
    """Plate or beam hit: inharmonic partials plus a short contact click."""
    r = rng(tag); k = np.arange(1, n + 1); f = f0 * (k ** 1.55) * (1 + .08 * spread * r.normal(size=n)); m = f < 17000; f = f[m]; a = r.uniform(.4, 1, len(f)) * np.exp(-np.arange(len(f)) / (4. * bright)); x = modal(d, f, a, ring * (f0 / f) ** .55 * r.uniform(.6, 1.4, len(f)), tag)
    c = filt(noise(d, (tag, 'c')), 900, 9000) * decay(d, .006, .0004) * .5 * bright; return (x / (np.abs(x).max() + 1e-9) + c)
def thud(d=.9, f0=120., f1=38., tau=.22, click=.15, tag=0):
    """Drum-like low impact with a falling pitch."""
    t = T(d); f = f1 + (f0 - f1) * np.exp(-t / .035); return osc(f) * decay(d, tau, .0015) + click * filt(noise(d, (tag, 'th')), 200, 3500) * decay(d, .012, .0005)
def pluck(f, d, tag=0, bright=.5, damp=.996, pos=.18):
    """Karplus-Strong string (oud / qanun like) with fractional tuning."""
    N = SR / f; n = int(N); fr = N - n; r = rng((tag, round(f, 2))); b = r.uniform(-1, 1, n); b = sg.lfilter([bright], [1, bright - 1], b); m = max(1, int(n * pos)); b = b - np.roll(b, m); L_ = int(round(d * SR)); x = np.zeros(L_); x[:n] = b[:L_]
    a = np.zeros(n + 3); a[0] = 1; g1 = damp * .5; a[n] -= g1 * (1 - fr); a[n + 1] -= g1 * (1 - fr) + g1 * fr; a[n + 2] -= g1 * fr; y = sg.lfilter([1.], a, x); e = np.ones(L_); k = min(L_, int(.03 * SR)); e[-k:] = np.linspace(1, 0, k); return y / (np.abs(y).max() + 1e-9) * e
def saws(f, d, n=7, det=.12, tag=0):
    """Detuned saw stack -> (N,2) wide."""
    r = rng((tag, 'saw')); o = np.zeros((int(round(d * SR)), 2))
    for i in range(n):
        c = (i - (n - 1) / 2) / max((n - 1) / 2, 1); x = osc(f * 2 ** (c * det / 12), d, 'saw', r.uniform(0, 6)); p = (c * (-1) ** i * .8 + 1) / 2; o += x[:, None] * np.array([np.cos(p * np.pi / 2), np.sin(p * np.pi / 2)])
    return o / n ** .5
def stereo(x, pan=0.):
    """pan -1..1, constant or an array over time."""
    p = (np.asarray(pan) + 1) * np.pi / 4; return np.stack([x * np.cos(p), x * np.sin(p)], 1) * 1.2
def wide(x, tag=0, amt=.5):
    """Decorrelated stereo from mono."""
    n = 512; r = rng((tag, 'w')); h = lambda: np.r_[1., r.normal(size=n - 1) * np.exp(-np.arange(1, n) / 90) * .12 * amt * 3]; a, b = h(), h(); return np.stack([sg.fftconvolve(x, a)[:len(x)], sg.fftconvolve(x, b)[:len(x)]], 1)
def doppler(x, path, c=343.):
    """x emitted by a source moving along path(t) -> (N,3) metres, listener at the origin looking along -Z: distance gain, pan and pitch by a moving delay."""
    t = np.arange(len(x)) / SR; P = np.asarray(path(t), float); d = np.maximum(np.linalg.norm(P, axis=1), .5); y = np.interp(t - d / c, t, x, left=0, right=0); return stereo(y / d ** .9 * d.min() ** .9, np.clip(P[:, 0] / d, -1, 1) * .85)
@functools.lru_cache(None)
def ir(kind='hall'):
    """Synthetic room: early reflections and a diffuse tail whose high frequencies die first."""
    d, pre, bright, early = dict(hall=(2.6, .028, .45, 7), room=(.35, .004, .5, 10), city=(1.7, .06, .35, 5), metal=(.9, .006, .9, 14), space=(4.5, .05, .25, 3), canyon=(3.0, .12, .3, 4))[kind]; n = int((d * 1.4 + pre) * SR); t = np.arange(n) / SR; o = np.zeros((n, 2))
    for ch in (0, 1):
        r = rng((kind, ch)); w = r.normal(size=n); x = np.zeros(n)
        for lo, hi, k in ((60, 400, 1.15), (400, 2000, 1.), (2000, 6000, .55 + .4 * bright), (6000, 15000, .25 + .45 * bright)): x += filt(w, lo, hi) * np.exp(-6.9 * t / (d * k))
        x = np.roll(x * np.clip(t / .012, 0, 1), int(pre * SR)); x[:int(pre * SR)] = 0; x /= np.sqrt((x ** 2).sum())
        for i in range(early): j = int((pre + r.uniform(.002, .055 * d ** .5)) * SR); x[j] += r.choice([-1, 1]) * .35 / (1 + i * .5)
        o[:, ch] = x
    return o
def reverb(x, kind='hall', wet=.3, dry=1.):
    x = np.stack([x, x], 1) if x.ndim == 1 else x; h = ir(kind); y = np.stack([sg.fftconvolve(x[:, c], h[:, c]) for c in (0, 1)], 1); y[:len(x)] = y[:len(x)] * wet + x * dry; y[len(x):] *= wet; return y
class Track:
    """Stereo canvas of the film length (plus tail)."""
    def __init__(s, d=42.): s.x = np.zeros((int(d * SR), 2))
    def put(s, t, y, gain=0., pan=0., norm=True):
        """Add y at time t (s). Its peak lands at `gain` dBFS (norm=False: plain gain)."""
        y = np.asarray(y); y = y / (np.abs(y).max() + 1e-9) if norm else y; y = stereo(y, pan) if y.ndim == 1 else y; i = int(round(t * SR)); j = max(0, -i); i = max(i, 0); n = min(len(y) - j, len(s.x) - i)
        if n > 0: s.x[i:i + n] += y[j:j + n] * db(gain)
        return s
def lufs(x):
    """Integrated loudness, ITU-R BS.1770-4."""
    y = sg.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0); y = sg.lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y, axis=0); n, h = int(.4 * SR), int(.1 * SR); c = np.vstack([np.zeros((1, 2)), np.cumsum(y ** 2, 0)]); i = np.arange(0, len(y) - n + 1, h); p = ((c[i + n] - c[i]) / n).sum(1); l = -.691 + 10 * np.log10(np.maximum(p, 1e-12)); g1 = l > -70; r = -.691 + 10 * np.log10(p[g1].mean()) - 10; return -.691 + 10 * np.log10(p[g1 & (l > r)].mean())
def true_peak(x): return 20 * np.log10(np.abs(sg.resample_poly(x, 4, 1, axis=0)).max() + 1e-12)
def limit(x, ceil=-1.3, look=.004, rel=.12):
    """Look-ahead limiter on the 4x oversampled peak."""
    c = db(ceil); pk = np.abs(sg.resample_poly(x, 4, 1, axis=0)).max(1); pk = pk[:len(pk) // 4 * 4].reshape(-1, 4).max(1); pk = np.r_[pk, np.zeros(len(x))][:len(x)]; g = np.minimum(1, c / np.maximum(pk, 1e-9)); from scipy.ndimage import minimum_filter1d, uniform_filter1d
    n = int(look * SR) * 2 + 1; g = minimum_filter1d(g, n); G = -np.log(g); e = _release(G, np.exp(-1 / (rel * SR))); g = uniform_filter1d(np.exp(-e), n // 2 | 1); return x * np.minimum(g, 1)[:, None]
def _release(G, a):
    import numba
    @numba.njit(cache=False)
    def f(G, a):
        o = np.empty_like(G); s = 0.
        for i in range(len(G)): s = max(G[i], s * a); o[i] = s
        return o
    return f(G, a)
