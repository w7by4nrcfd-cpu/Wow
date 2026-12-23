"""Render film frames straight from the 3D scenes: resumable, one PNG per film frame, no duplicated frames, no screen capture.
  animate.py --size 540x960 --spp 8 --step 2 --out output/frames/animatic            whole film at 30 fps
  animate.py --size 1080x1920 --spp 16 --range 10-16 --out output/frames/1080        the transformation at 60 fps
  animate.py ... --part 0/2                                                          first of two workers (interleaved blocks of 24 frames, so that every worker reuses its compiled kernels)
Files are called f00000.png .. f02399.png after the 60 fps film frame. Existing files are skipped, so a stopped run simply continues; writing is atomic. log.jsonl holds the seconds per frame and every error.
--slates draws a labelled grey card for a shot that does not exist yet (animatic only)."""
import sys, os, gc, time, json, importlib, argparse, traceback; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np, cv2
from src.animation import edit
def card(W, H, a, b, t):
    im = np.full((H, W, 3), 38, np.uint8); s = W / 540
    for i, x in enumerate((a, b, f't {t:.2f} s', 'shot not built yet')): cv2.putText(im, x, (int(40 * s), int((430 + 46 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, .8 * s, (200, 200, 200) if i < 3 else (110, 160, 240), max(1, int(1.6 * s)), cv2.LINE_AA)
    return im
def save(path, bgr): tmp = f'{path}.{os.getpid()}.png'; assert cv2.imwrite(tmp, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]); os.replace(tmp, path)
def dither(im, i): """Float 0..1 RGB -> 8 bit with triangular noise of one step, which keeps skies free of banding."""; r = np.random.default_rng(i); n = r.random(im.shape, np.float32) - r.random(im.shape, np.float32); return np.clip(im * 255 + n * .5 + .5, 0, 255).astype(np.uint8)[..., ::-1]
def main():
    p = argparse.ArgumentParser(); p.add_argument('--size', default='540x960'); p.add_argument('--spp', type=int, default=8); p.add_argument('--step', type=int, default=1); p.add_argument('--range', default='0-40'); p.add_argument('--shot', default=''); p.add_argument('--out', required=True); p.add_argument('--part', default='0/1'); p.add_argument('--slates', action='store_true'); p.add_argument('--limit', type=int, default=0); a = p.parse_args()
    W, H = map(int, a.size.split('x')); lo, hi = map(float, a.range.split('-')); k, n = map(int, a.part.split('/')); os.makedirs(a.out, exist_ok=True); fr = [i for i in range(0, int(edit.DURATION * edit.FPS), a.step) if lo - 1e-9 <= i / edit.FPS < hi - 1e-9]; fr = [i for i in fr if not a.shot or '.'.join(edit.frame(i)[:2]) == a.shot]; fr = [i for j, i in enumerate(fr) if (j // 24) % n == k]
    log = open(f'{a.out}/log.jsonl', 'a'); mods, done, bad, t0 = {}, 0, 0, time.time()
    for i in fr:
        gc.collect()      # the last scene must be gone before the next one is built: its objects would shift the numbers that the compiled kernels contain
        f = f'{a.out}/f{i:05d}.png'
        if os.path.exists(f): continue
        m, s, t = edit.frame(i); t1 = time.time()
        try:
            if m not in mods:
                try: mods[m] = importlib.import_module('src.scenes.' + m).SHOTS
                except ModuleNotFoundError as e:
                    if not (e.name or '').startswith('src.scenes'): raise
                    mods[m] = {}
            if s not in mods[m]:
                if a.slates: save(f, card(W, H, m, s, t))
                continue
            im = np.asarray(mods[m][s](t, W, H, a.spp), np.float32); assert im.shape == (H, W, 3), f'wrong size {im.shape}'; assert np.isfinite(im).all(), 'NaN or inf in the picture'
            save(f, dither(im, i)); done += 1; bad = 0; r = dict(frame=i, shot=f'{m}.{s}', t=round(t, 4), sec=round(time.time() - t1, 1), mean=round(float(im.mean()), 4))
        except Exception as e: bad += 1; r = dict(frame=i, shot=f'{m}.{s}', t=round(t, 4), error=repr(e)[:300]); traceback.print_exc()
        log.write(json.dumps(r) + '\n'); log.flush(); print(r, flush=True)
        if bad >= 3: sys.exit('three errors in a row, stopping')
        if a.limit and done >= a.limit: break
    print(f'{done} frames in {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': main()
