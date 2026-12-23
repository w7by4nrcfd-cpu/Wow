"""Final mix: score ducked by the effects, comic silence, bus glue, loudness -14 LUFS, true peak below -1 dBTP, 48 kHz stereo."""
import os, subprocess
from .synth import *
from ..animation.edit import EVENTS as E, SHOTS
from ..core.timeline import DURATION
def follower(x, a=.004, r=.25): p = filt(np.abs(x).max(1), None, 60); from .synth import _release; return _release(np.maximum(p, 0), np.exp(-1 / (r * SR)))
def silence(n):
    """Music is out from the moment the rider looks up until the button is pressed; same for the breath before the last joke."""
    t = np.arange(n) / SR; g = np.interp(t, [0, E['silence'] - .02, E['silence'] + .05, E['button'] - .8, E['button'] - .3, 100], [1, 1, 0, 0, 1, 1]); return g * np.interp(t, [0, E['text'] - .12, E['text'] + .05, E['thumb'] - .2, E['thumb'] - .1, 100], [1, 1, .0, .0, 1, 1])
def eq(x, pts):
    """Static linear-phase EQ through (Hz, dB) points, log-frequency interpolation; below 110 Hz the image folds to mono so the low end survives phone speakers and codecs."""
    n = len(x); f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.); a, b = np.array(pts, float).T; g = db(np.interp(np.log2(f), np.log2(a), b)); X = np.fft.rfft(x, axis=0) * g[:, None]; m = X.mean(1, keepdims=True); k = np.clip((np.log2(f) - np.log2(80.)) / np.log2(160. / 80.), 0, 1)[:, None]; return np.fft.irfft(m + (X - m) * k, n, axis=0)
TILT = ((20, -6.), (45, -3.5), (90, -3.), (160, -1.5), (300, 0.), (700, .5), (1500, 1.5), (3000, 3.), (6000, 4.), (12000, 5.), (20000, 3.))      # corrects the measured dark balance of the raw sum
def master(fx, stems, target=-14., ceil=-1.4):
    n = int(DURATION * SR); g = silence(n)[:, None]; m = sum(db(k) * stems[s][:n] for s, k in (('pads', -1.), ('perc', -.5), ('low', -1.5), ('lead', 0.), ('pluck', .5))); m = m * g; e = follower(fx[:n]); duck = 1 / (1 + (e / .30) ** 1.5 * .9); x = m * duck[:, None] + fx[:n]; x = eq(filt(x, 24, None), TILT)
    c = follower(x, r=.35); x = x / np.maximum(1, c / .5)[:, None] ** .35                                                                              # gentle bus compression
    t = np.arange(n) / SR; x = x * np.minimum(np.clip(t / .01, 0, 1), np.clip((DURATION - t) / .35, 0, 1) ** 1.5)[:, None]; k = 0.
    for _ in range(6): y = limit(x * db(k), ceil); k += target - lufs(y)
    return limit(x * db(k), ceil)
def save(path, x, bits=24):
    os.makedirs(os.path.dirname(path), exist_ok=True); p = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', f'pcm_s{bits}le', path], input=x.astype(np.float32).tobytes()); assert p.returncode == 0; return path
