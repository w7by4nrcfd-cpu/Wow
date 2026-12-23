# MISSION MARS — production bible (read fully before writing code)
Independent, unofficial 40 s vertical (9:16) spec ad. Hero: a delivery rider's motorcycle transforms into a spacecraft in Riyadh and flies to Mars.
Look target: photoreal feature-film VFX / premium automotive commercial. NOT cartoon, NOT low-poly, NOT game-like. No Blender/bpy, no AI image/video generation.

## Stack
Python `/opt/hs/bin/python` (run from the project root, `import src...`). Mitsuba 3 CPU path tracer + OIDN. 4 CPU cores, no GPU, shared by several people:
* `render()` takes a machine-wide slot (max 2 renders at once) - never bypass it. Look-dev at 360x640 or 432x768, 12-24 spp; one 540x960 32 spp check at the end.
* Keep every command under ~60 s. Split independent work, cache heavy meshes to `/dev/shm/hs_cache/*.npz` keyed by parameters, keep a single process < 2.5 GB RAM.
* Everything is a pure function of time t and fixed seeds (`src/core/timeline.py`: rng(tag), smooth, smoother, mech, lerp). Any frame must render standalone.
* Do not modify src/core, src/rendering, src/postprocessing or files you do not own; if you find a bug there, report it in your result. Put scratch files in /tmp/claude-0/s/463341080234/scratchpad/<your module>/ . Do not use git.

## Conventions
Metres, Y up, right-handed, vehicles/characters face +Z. Scene-linear Rec.709. sRGB hex -> `materials.srgb('#FFD600')`.
Camera focal lengths are full-frame mm on the LONG (vertical) side: 18 wide, 24 chase, 35 medium, 50 character, 85 product, 100 macro.

## API (read the source, it is short)
`src/core/geo.py` Mesh(V,F,N,UV) .move .rot .scale .mirror .sym .smooth(angle) .boxuv(m/tile) .subdiv .displace .shell; join, T,R,S,frame,between; catmull,rrect,superellipse; loft,extrude(bevel),box(bevel),lathe,cyl(bevel,bore),sphere,torus,tube,coil,bolt,array_ring,scatter; diff/union/inter booleans; decal(); fbm(P,freq,octaves,ridged=)
`src/rendering/render.py` Scene: add(mesh,mat,tf) add_parts([(mesh,mat)],tf) instance(parts,[4x4]) hdri constant sun softbox ball env_array; envmap(W,sky(dirs)->rgb,suns=[(to_sun,radius_deg,irradiance)]); Camera(pos,look,focal,fstop,focus,roll) (.rays(W,H) for compositing); render(scene,cam,W,H,spp,depth,volpath) -> dict rgb(alinear, denoised) raw alb nrm depth(0 = sky). List of (Scene,Camera) = temporal sub-frames = true motion blur.
`src/rendering/materials.py` Mat(...) + registry `get(name)`: paint_yellow paint_yellow_matte paint_black satin_black plastic_black paint_white carbon steel chrome brushed gunmetal titanium cast_alu anodized_gold copper rubber grip glass visor_dark visor_gold visor_clear glass_thin(canopy; volpath=True) led_white led_yellow led_red led_amber; pbr('<polyhaven folder>',uv=metres); micro(kind) tileable detail maps; worn(base) roughness. Create your own Mats in your module (cache with functools.lru_cache so identical materials merge).
`src/core/gltf.py` load(path).parts(pose,keep,morph,mats) incl. skinning. `src/postprocessing/post.py` finish(hdr,exposure=,contrast=,sat=,temp=,split=,bloom_s=...), fog, save, sheet.
Mirror/chrome needs something to reflect: always light with an environment (HDRI or envmap()), never bare point lights.

## Assets
assets/hdri/*.hdr, assets/textures/<polyhaven>, assets/textures/planets, assets/models/<polyhaven rocks>, assets/models/nasa/*.glb (weak materials -> override with mats=).
Get more: `scripts/download-assets/base.py phtex <names>`; Poly Haven models via ph_model in sources.py; `scripts/download-assets/sketchfab.py search "q"...` and `... get name=uid` (CC-BY/CC0 only). Sketchfab may answer 401 (key being fixed by the owner): test once with `curl -s -o /dev/null -w %{http_code} https://api.sketchfab.com/v3/me`; if not 200, build the thing procedurally instead and do not retry in a loop. If downloaded GLB is Draco: `node scripts/download-assets/undraco.mjs file.glb`. Preview: `scripts/render/preview_models.py out.jpg a.glb b.glb`.
Every external file must land in assets/licenses.json (the scripts do it). Never use unknown/NC/ND licences. Only use the hosts these scripts already use; if a host is refused do not look for a way around it. No visible real third-party logos (car/phone/bike brands): remove or cover them. Do not draw or imitate the HungerStation logo - leave a named blank panel; the director adds the official file.

## Realism checklist (critique EVERY test render against this, look at the image with Read)
1 Bevels on every hard edge, no razor edges. 2 Real-world scale and proportions. 3 Three levels of detail: silhouette, secondary forms (panel gaps, vents, brackets), tertiary (bolts, seams, labels, cables). 4 No large flat uniform areas: roughness breakup, dust in crevices, wear. 5 Plausible light: one clear key, coloured fill, contact shadows, reflections with structure. 6 Atmosphere/depth cues outdoors. 7 No floating or interpenetrating objects. 8 Composition reads in 9:16.

## Licensed Sketchfab models (added later)
- `assets/models/sketchfab/`: helmet_b (rider helmet base), burger_b (photo-scanned burger + fries), burger_c (box, cup, fries), astro_c (EVA suit, skinned), man_blend (man with 50 face blendshapes), engine3, spacekit. All CC BY 4.0, listed in `assets/licenses.json`.

## Shot stage (read this before writing a scene)
- The full API text of every module, with its known weaknesses, is in `docs/modules.json` (list of {module, api, weaknesses, ...}). Read the entries you use.
- One file per film scene: `src/scenes/s01_hungry.py`, `s02_notification.py`, `s03_transformation.py`, `s04_escape.py`, `s05_race.py`, `s06_landing.py`, `s07_delivery.py`, `s08_brand.py`. Each has `SHOTS = {name: fn}` with `fn(t, W, H, spp) -> image`; render with `scripts/render/still.py`. Write shots as pure functions of t: they are reused for the animation.
- Core changes since the modules were built: gltf.py no longer flips V (image row 0 is v=0 everywhere); decal() UVs are v-up, so pass decal images flipped; lens warp no longer rings; Mat.copy works on glTF materials; render() passes are capped at 4.2 M samples (less RAM) and it warns about NaN pixels; bump NaN fixed in to_mi.
- Official logo not received yet: logo panels stay plain (no white sticker, no invented logo or wordmark). The yellow is a placeholder too.
- At most ONE render process per agent. Look tests: 270x480 or 360x640 at 8-16 spp. Finals: 1080x1920, run with nohup in the background and polled.

## Round 2 (core changes, read this)
- `docs/shots_wf2.json` holds round 1 of the eight previews: artists' API notes (`artists`) and the critic's review (`critic.shots`). Start from your shot's entries.
- `render()` is about twice as fast: colour and denoiser features are traced separately with the same seed (`render.sample()`), the picture is identical. Never nest an integrator inside `{'type': 'aov'}` yourself; call `render()` or `R.sample()`.
- Moving `rectangle` lights became two-triangle meshes inside `Scene.light`, because Mitsuba compiles the frame of a rectangle into the kernel. RULE: a new kernel costs 15-40 s. It is reused (from ~/.drjit) when W, H, the number and order of meshes, materials and lights and all scalar material constants stay the same. So: do not crop the film into bands with different crop offsets, keep the same look-test size, and keep the scene STRUCTURE constant over t (move things, do not add or drop them; an object that is off gets intensity ~0 or sits far away, never vanishes from the list).
- At most 3 processes that import the renderer run at once (gate in render.py, the 4th waits and says so). Do not hold a Python process open while you think. The geometry cache lives on disk now (/dev/shm/hs_cache is a link), so out-of-memory kills should be over.
- Film grain is fixed in `post.GRAIN` for all shots. Brand yellow is `#FFD000` everywhere (placeholder until the official logo arrives).
- Every shot will be animated at 60 fps, so the cost of one frame matters: target under 60 s of pure rendering + compositing at 1080x1920 with 8 spp. Do not make shots slower; make them faster where you can do it without a visible loss.

## The cut, the sound and the frame runner
- `src/animation/edit.py` is the master cut: `SHOTS` maps film time to (scene module, shot, shot time) and `EVENTS` holds the moments that picture and sound must hit together. When a shot moves an event (a lock, the touchdown, a button), change it there too, otherwise the sound is late. `LOCKS` there repeats the values of `s03_transformation.LOCKS`.
- `scripts/audio-mix/mix.py` builds the whole track (sfx.py, music.py, mix.py; NumPy/SciPy synthesis, no samples) into `output/audio/`, about 70 s.
- `scripts/render/animate.py` renders film frames, resumable; `scripts/export/encode.py` refuses to encode when a frame is missing; `scripts/export/qa.py` lists black, flat and repeated frames and writes contact sheets.

## Brand mark (update, replaces the earlier "no logo yet" rule)
* The client supplied reference images. `src/core/brandlogo.py` holds the framed mark, the sticker and the app icon as vectors (data in `assets/logos/`, not in the public repository). Never redraw, tint or distort it.
* It sits on the delivery box (both sides, back, lid), the ship's flanks, the rider's chest and back plates and the phone screen. `hero.parts()` and `rider.parts()` add it by themselves; scenes do nothing.
* Paint yellow is `hero.YL` = brand #FFD700 as albedo. The rival stays unbranded. End card: `src/scenes/s08_brand.py`.

## Round 3 (director's decisions, read this)
* `docs/shots_round2.json` holds round 2: the artists' API notes (`artists`) and an independent review (`critic.shots`, `critic.overall`). Pictures of rounds 1 and 2 are in `output/previews/round1/` and `round2/`.
* One hero exhaust for the whole film: white-hot core to amber, a short blue base only at the nozzle lip, straight along the nozzle axis, tapered, soft edges, faint shock diamonds. Blue flames belong to the rival only. It lives in `src/particles/jets.py`; every scene uses it (belly jets and main engines).
* One ship: hull charcoal satin (diffuse about sRGB 42,40,38), yellow panels brand yellow, neutral smoke canopy with a readable sky reflection. It belongs to `src/vehicles/`; scenes do not swap these materials.
* The hero is lit by the scene's own sun: strong rim on the sun side, darker near side with real reflections of that place, no even fill from the camera.
* The official mark is approved and must be visible in shots with the bike, ship, box or phone. The wrist display of the astronaut and the phone show the same time, 12:04.
* Speed fix: kernels were recompiled at random (35-45 s per frame) because Dr.Jit read mesh arrays in place and they were not aligned in memory. `render._al()` aligns them now. With the same scene structure, and the previous scene released (`gc.collect()`), the second frame reuses the kernel. Pass NumPy data to `mi.Float(...)` through `_al` in new code too. `s06_landing` was checked over consecutive frames; check yours with `dr.kernel_history()` when a frame spends long before the first pixel.
