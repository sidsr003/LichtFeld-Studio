"""Exports the curves in a Blender scene as camera paths for the walkthrough viewer.

Save the .blend file, open this script in Blender's Text Editor and run it. It exports the
selected curves, or every curve if none is selected, to camera_paths.json next to the .blend.
Each spline stays a separate path, so disjoint and branching paths are not joined up.
"""

import json

import bpy
from mathutils.geometry import interpolate_bezier

TOTAL_POINTS = 100    # shared between all paths according to their length
DEFAULT_RADIUS = 0.3  # in scene units, for curves without a bevel depth
FINE = 64             # evaluation steps per Bezier segment, before even spacing


def dense_polyline(obj, spline):
    """The spline as many points in world coordinates."""
    if spline.type == "BEZIER":
        knots = list(spline.bezier_points)
        pairs = list(zip(knots, knots[1:]))
        if spline.use_cyclic_u:
            pairs.append((knots[-1], knots[0]))
        points = []
        for a, b in pairs:
            segment = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, FINE)
            points.extend(segment[1:] if points else segment)
    elif spline.type == "POLY":
        points = [p.co.to_3d() for p in spline.points]
        if spline.use_cyclic_u:
            points.append(points[0])
    else:
        raise ValueError(f"{obj.name}: convert the NURBS spline to Bezier or Poly first")
    return [obj.matrix_world @ p for p in points]


def length(points):
    return sum((b - a).length for a, b in zip(points, points[1:]))


def resample(points, spacing):
    """Points evenly spaced along the polyline, keeping both ends."""
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + (b - a).length)
    count = max(2, round(lengths[-1] / spacing) + 1)
    result, i = [], 0
    for k in range(count):
        target = lengths[-1] * k / (count - 1)
        while i < len(points) - 2 and lengths[i + 1] < target:
            i += 1
        step = lengths[i + 1] - lengths[i]
        t = (target - lengths[i]) / step if step > 0 else 0.0
        result.append(points[i].lerp(points[i + 1], min(max(t, 0.0), 1.0)))
    return result


def main():
    if not bpy.data.filepath:
        raise ValueError("Save the .blend file first")
    curves = [o for o in bpy.context.selected_objects if o.type == "CURVE"]
    curves = curves or [o for o in bpy.context.scene.objects if o.type == "CURVE"]
    splines = [(obj, dense_polyline(obj, spline)) for obj in curves for spline in obj.data.splines]
    splines = [(obj, points) for obj, points in splines if len(points) >= 2]
    if not splines:
        raise ValueError("There are no curves to export")
    spacing = sum(length(points) for _, points in splines) / TOTAL_POINTS

    paths = []
    for obj, points in splines:
        radius = obj.data.bevel_depth * max(abs(v) for v in obj.matrix_world.to_scale())
        paths.append({
            "name": obj.name,
            "radius": round(radius if radius > 0 else DEFAULT_RADIUS, 4),
            "points": [[round(c, 4) for c in p] for p in resample(points, spacing)],
        })

    output = bpy.path.abspath("//camera_paths.json")
    with open(output, "w", encoding="utf-8") as file:
        json.dump({"paths": paths}, file)
    for path in paths:
        print(f"{path['name']}: {len(path['points'])} points, radius {path['radius']}")
    print(f"Wrote {output}")


main()
