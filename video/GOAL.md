# Packing a Robot Brain: presentation film (script v12)

5–6 minute website film, cardboard-diorama look, narration in `voice/final/` (script: `script.md`).
Custom WebGL2 engine in `site/js/` (no three.js). Props are authored in Forma-Pipe (`site/forma/*.fp`,
vendored `vendor/forma-3d/`) and exported to GLB; materials are PBR-lite with an HDR post chain (bloom, SSAO, DOF, ACES).

- Dev with hot reload (keeps the timeline position; `.fp` edits reload assets in place): `node tools/dev.mjs 8765`
- Rebuild props: `node tools/build_assets.mjs [name]`
- Serve (static + presenter sync relay): `node tools/serve.mjs 8080`
- Live: https://brain.ohrats.party/ (container `vla-brain`, Traefik file `vla-brain.yaml`). Presenter: `/?present`; follower: `/?follow`.
- Keys: Enter next segment, Space, ←/→, G gentle mode, C captions, F fullscreen.

Facts: 2.77B params; 475/500; 5.6 GB; 73 ms per 7-action chunk. Say "within the margin"; 4 GB is a target.
`kit/`, `boards/`, `shots/`, `tools/animatic.py` are the superseded Blender pipeline (design reference only).
