"""Frames + mix -> MP4 (H.264 High, CRF 16, preset slow, yuv420p, Rec.709, AAC 320k 48 kHz): encode.py <frame folder> <out.mp4> [--fps 60] [--audio output/audio/mix.wav] [--range 0-40] [--draft]
Refuses to encode when a frame is missing: nothing is duplicated to fill a hole."""
import sys, os, re, subprocess, argparse, tempfile
def main():
    p = argparse.ArgumentParser(); p.add_argument('src'); p.add_argument('dst'); p.add_argument('--fps', type=int, default=60); p.add_argument('--audio', default='output/audio/mix.wav'); p.add_argument('--range', default='0-40'); p.add_argument('--draft', action='store_true'); a = p.parse_args()
    st = 60 // a.fps; lo, hi = [round(float(x) * 60) for x in a.range.split('-')]; want = list(range(lo, hi, st)); fs = [os.path.abspath(f'{a.src}/f{i:05d}.png') for i in want]; miss = [i for i, f in zip(want, fs) if not os.path.exists(f)]
    if miss: sys.exit(f'{len(miss)} frames are missing, first: {miss[:8]}')
    with tempfile.TemporaryDirectory() as d:
        for j, f in enumerate(fs): os.symlink(f, f'{d}/{j:05d}.png')
        c = ['ffmpeg', '-v', 'error', '-stats', '-y', '-framerate', str(a.fps), '-i', f'{d}/%05d.png'] + (['-ss', str(lo / 60), '-t', str((hi - lo) / 60), '-i', a.audio] if a.audio != 'none' else [])
        c += ['-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p', '-c:v', 'libx264', '-profile:v', 'high', '-crf', '23' if a.draft else '16', '-preset', 'medium' if a.draft else 'slow', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart']
        c += ['-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-ac', '2'] if a.audio != 'none' else []; os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True); subprocess.run(c + ['-t', str((hi - lo) / 60), a.dst], check=True)
    print(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,profile,width,height,r_frame_rate,nb_frames,pix_fmt,color_space,bit_rate,sample_rate,channels:format=duration,size', '-of', 'compact', a.dst], capture_output=True, text=True).stdout)
if __name__ == '__main__': main()
