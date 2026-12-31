// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { constrain, parsePaths } from "./paths.js";

const WALK_SPEED = 1.0;           // scene units per second
const TURN_SPEED = Math.PI / 2;   // radians per second
const FIELD_OF_VIEW = 70;         // vertical, in degrees

const panel = document.getElementById("panel");
const plyInput = document.getElementById("ply");
const pathsInput = document.getElementById("paths");
const startButton = document.getElementById("start");
const message = document.getElementById("message");

const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.add(new SparkRenderer({ renderer }));
const camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, window.innerWidth / window.innerHeight, 0.01, 1000);
camera.up.set(0, 0, 1);

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const pressed = new Set();
const pathLines = new THREE.Group();
pathLines.visible = false;
scene.add(pathLines);

window.addEventListener("keydown", (event) => {
  if (event.key.startsWith("Arrow")) event.preventDefault();
  if (event.key.toLowerCase() === "p" && !event.repeat) pathLines.visible = !pathLines.visible;
  pressed.add(event.key);
});
window.addEventListener("keyup", (event) => pressed.delete(event.key));
window.addEventListener("blur", () => pressed.clear());

for (const input of [plyInput, pathsInput]) {
  input.addEventListener("change", () => {
    startButton.disabled = !(plyInput.files.length && pathsInput.files.length);
  });
}

startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  message.textContent = "Loading...";
  try {
    const paths = parsePaths(JSON.parse(await pathsInput.files[0].text()));
    const file = plyInput.files[0];
    const splat = new SplatMesh({ fileBytes: await file.arrayBuffer(), fileName: file.name });
    await splat.initialized;
    scene.add(splat);
    walk(paths);
    startButton.blur();
    panel.hidden = true;
  } catch (error) {
    console.error(error);
    message.textContent = `Could not load: ${error.message}`;
    startButton.disabled = false;
  }
});

function walk(paths) {
  for (const { points, radius } of paths) {
    // Drawn along the bottom of the tube: at eye height the line would be seen edge-on.
    const geometry = new THREE.BufferGeometry().setFromPoints(
      points.map(([x, y, z]) => new THREE.Vector3(x, y, z - radius)),
    );
    // "transparent" puts the line in the same pass as the splats, so that it is drawn over them.
    const material = new THREE.LineBasicMaterial({ color: 0xff00ff, depthTest: false, transparent: true });
    const line = new THREE.Line(geometry, material);
    line.renderOrder = 1;
    pathLines.add(line);
  }

  // Start at the beginning of the first path, looking along it.
  const [start, ...rest] = paths[0].points;
  const position = new THREE.Vector3(...start);
  const ahead = rest.find((p) => Math.hypot(p[0] - start[0], p[1] - start[1]) > 0.2) ?? rest.at(-1);
  let yaw = Math.atan2(ahead[1] - start[1], ahead[0] - start[0]);
  let height = position.z;
  const clock = new THREE.Clock();
  const target = new THREE.Vector3();

  renderer.setAnimationLoop(() => {
    // Capped so that one slow frame cannot carry the camera through a wall into another path.
    const dt = Math.min(clock.getDelta(), 0.05);
    const turn = (pressed.has("ArrowLeft") ? 1 : 0) - (pressed.has("ArrowRight") ? 1 : 0);
    const move = (pressed.has("ArrowUp") ? 1 : 0) - (pressed.has("ArrowDown") ? 1 : 0);
    yaw += turn * TURN_SPEED * dt;
    if (move) {
      position.x += Math.cos(yaw) * move * WALK_SPEED * dt;
      position.y += Math.sin(yaw) * move * WALK_SPEED * dt;
      constrain(position, paths);
    }
    // Eased, so that paths meeting at slightly different heights do not make the view jump.
    height += (position.z - height) * (1 - Math.exp(-8 * dt));
    camera.position.set(position.x, position.y, height);
    camera.lookAt(target.set(position.x + Math.cos(yaw), position.y + Math.sin(yaw), height));
    renderer.render(scene, camera);
  });
}
