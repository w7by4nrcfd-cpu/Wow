"""Build the sound track: mix.py [out folder, default output/audio] -> mix.wav plus stems, prints loudness and true peak."""
import os, sys; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.audio import sfx, music, mix; from src.audio.synth import *
if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'output/audio'; fx, st = sfx.track(), music.track(); y = mix.master(fx, st); mix.save(f'{out}/mix.wav', y); n = len(y); mix.save(f'{out}/stem_sfx.wav', fx[:n] / max(1, np.abs(fx).max())); m = sum(st.values())[:n]; mix.save(f'{out}/stem_music.wav', m / max(1, np.abs(m).max())); print(f'{n / SR:.2f} s  {lufs(y):.1f} LUFS  {true_peak(y):.2f} dBTP')
