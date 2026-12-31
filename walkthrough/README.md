# Walkthrough

Walk through a Gaussian splat of your home, restricted to tubes around curves drawn in Blender.
The splat must be Z up and in the same coordinates as the Blender scene.

1. **Draw the paths in Blender.** Add curves where the camera may go and set
   *Curve data > Geometry > Bevel > Depth* to the allowed distance from each curve.
   Overlap curves that should connect.
2. **Export them.** Save the `.blend`, open `export_camera_paths.py` in the Text Editor and run it.
   It writes `camera_paths.json` next to the `.blend`.
3. **Run the viewer** from this folder, then open <http://localhost:8000>:

   ```sh
   python3 -m http.server 8000 --bind 127.0.0.1
   ```

Choose the `.ply` and `camera_paths.json`, then walk with the up and down arrows and turn with the
left and right arrows. `P` shows the paths. The files stay on your computer; the page only
downloads three.js and Spark from a CDN.
