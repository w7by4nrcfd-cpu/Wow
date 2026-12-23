"""Technical check of a finished file and a contact sheet with one frame every half second: qa.py <film.mp4> [out folder]
Lists black, flat, repeated and flashing frames, stream data, loudness and true peak. The sheets must still be looked at: numbers say nothing about picture quality."""
import sys, os, json, subprocess, numpy as np, cv2
def main():
    f = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else 'output/qa'; os.makedirs(out, exist_ok=True); info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', f], capture_output=True, text=True).stdout); v = next(s for s in info['streams'] if s['codec_type'] == 'video'); W, H = v['width'], v['height']; n, d = map(int, v['r_frame_rate'].split('/')); fps = n / d; w = 270; h = round(H * w / W / 2) * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE); prev = None; rep = dict(size=f'{W}x{H}', fps=fps, codec=v['codec_name'], pix_fmt=v['pix_fmt'], color=v.get('color_space'), duration=float(info['format']['duration']), black=[], flat=[], repeated=[], jump=[]); th = []; k = 0; m0 = None
    while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        im = np.frombuffer(b, np.uint8).reshape(h, w, 3); t = round(k / fps, 3); x = im.astype(np.float32); m = x.mean()
        if m < 3: rep['black'].append(t)
        if x.std() < 2: rep['flat'].append(t)
        if prev is not None: e = np.abs(x - prev).mean(); e < .02 and rep['repeated'].append(t); abs(m - m0) > 45 and rep['jump'].append(t)
        if k % round(fps / 2) == 0: c = im.copy(); cv2.putText(c, f'{t:.1f}', (6, 20), 0, .6, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(c, f'{t:.1f}', (6, 20), 0, .6, (255, 255, 255), 1, cv2.LINE_AA); th.append(c)
        prev, m0 = x, m; k += 1
    rep['frames'] = k
    for q in range(0, len(th), 20): r = th[q:q + 20] + [np.zeros_like(th[0])] * (20 - len(th[q:q + 20])); cv2.imwrite(f'{out}/sheet_{q // 20 + 1}.jpg', np.vstack([np.hstack(r[j:j + 7] + [np.zeros_like(th[0])] * (7 - len(r[j:j + 7]))) for j in range(0, 20, 7)]), [1, 92])
    e = subprocess.run(['ffmpeg', '-hide_banner', '-i', f, '-af', 'ebur128=peak=true', '-vn', '-f', 'null', '-'], capture_output=True, text=True).stderr.split('Summary:')[-1]; rep['audio'] = ' '.join(e.split())[:260]; json.dump(rep, open(f'{out}/report.json', 'w'), indent=1); print(json.dumps({a: (b if not isinstance(b, list) else f'{len(b)}: {b[:12]}') for a, b in rep.items()}, indent=1))
if __name__ == '__main__': main()
