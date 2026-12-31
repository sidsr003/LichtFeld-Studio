// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// The camera may be anywhere within `radius` of any path. Z is up.

export function parsePaths(data) {
  const isPoint = (p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);
  const isPath = (path) => path.radius > 0 && path.points?.length >= 2 && path.points.every(isPoint);
  if (!data?.paths?.length || !data.paths.every(isPath)) {
    throw new Error("Not a camera_paths.json file from export_camera_paths.py");
  }
  return data.paths;
}

// Moves the position `p` back inside the paths, and sets its height to that of the path.
export function constrain(p, paths) {
  let best = null;
  for (const { points, radius } of paths) {
    for (let i = 1; i < points.length; i++) {
      const [ax, ay, az] = points[i - 1];
      const [bx, by, bz] = points[i];
      const dx = bx - ax;
      const dy = by - ay;
      const lengthSq = dx * dx + dy * dy;
      const along = lengthSq > 0 ? ((p.x - ax) * dx + (p.y - ay) * dy) / lengthSq : 0;
      const t = Math.min(Math.max(along, 0), 1);
      const x = ax + t * dx;
      const y = ay + t * dy;
      const z = az + t * (bz - az);
      // The height difference counts too, so that a path on another floor is not picked.
      const outside = Math.hypot(p.x - x, p.y - y, p.z - z) - radius;
      if (!best || outside < best.outside) best = { outside, radius, x, y, z };
    }
  }
  const away = Math.hypot(p.x - best.x, p.y - best.y);
  if (away > best.radius) {
    p.x = best.x + ((p.x - best.x) * best.radius) / away;
    p.y = best.y + ((p.y - best.y) * best.radius) / away;
  }
  p.z = best.z;
}
