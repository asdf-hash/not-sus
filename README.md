# chest enlargement

Enlarges the chest of a converted GLB avatar (`cloth`, `skin`, `hair`, `ornament` materials, skin joints `breast_L`/`breast_R`).
No Blender needed.

    python3 chest_official.py IN.glb OUT.glb NAME [--waist] [--no-chest]

- `NAME` must be a key of `CFG` in `chest_blender.py` (miko, keqing, mona, ganyu, ganyutw, eula, raiden).
- Always build from the unshaped model: running it on its own output stacks the change.
- `CHEST_OVR='{"AMP":1.0,"LOWR":0.6}'` overrides settings (AMP = size, CY = height, LOWR = how far down it reaches).

Files: `chest_official.py` (entry point), `chest_blender.py` (settings and shape; read as text, never imported: its `import bpy` only works inside Blender), `glb.py` (small GLB reader). Needs Python 3 and numpy.
