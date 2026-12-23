"""assets/licenses.json -> HungerStation-Asset-Licenses.txt"""
import json, os
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); L = json.load(open(f'{R}/assets/licenses.json')); o = ['MISSION MARS - asset sources and licences', 'Independent, unofficial concept ad. Not affiliated with or endorsed by HungerStation, NASA, or any asset author.', '']
for k in sorted(L, key=lambda k: (L[k]['license'], k)): v = L[k]; o += [k, f"  Title/Author : {v.get('title', '-')} / {v['author']}", f"  Licence      : {v['license']}", f"  Source       : {v['source']}", '']
o += ['Procedural (created in this project): hero motorcycle/spacecraft and all other geometry not listed above.', '', 'Software: Mitsuba 3 (BSD-3), Intel Open Image Denoise (Apache-2.0), NumPy/SciPy/Numba (BSD), OpenCV (Apache-2.0), manifold3d (Apache-2.0), FFmpeg (LGPL/GPL).']
open(f'{R}/HungerStation-Asset-Licenses.txt', 'w').write('\n'.join(o)); print(len(L), 'assets')
