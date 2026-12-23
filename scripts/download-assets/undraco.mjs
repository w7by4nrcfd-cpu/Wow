// Decode Draco / Meshopt / quantisation in place so the Python loader can read plain glTF buffers.
import {NodeIO} from '@gltf-transform/core'; import {ALL_EXTENSIONS} from '@gltf-transform/extensions'; import draco from 'draco3dgltf'; import {MeshoptDecoder} from 'meshoptimizer';
await MeshoptDecoder.ready; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'draco3d.decoder': await draco.createDecoderModule(), 'meshopt.decoder': MeshoptDecoder});
for (const f of process.argv.slice(2)) { try { const d = await io.read(f); for (const e of d.getRoot().listExtensionsUsed()) if (/draco|meshopt/.test(e.extensionName)) e.dispose(); await io.write(f, d); console.log('ok', f) } catch (e) { console.log('FAIL', f, e.message) } }
