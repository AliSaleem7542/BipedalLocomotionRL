// How the robot looks. Decoration only: the physics uses the simple shapes shown
// by "Physics view", and nothing here changes how the robot moves.
// Metres; x forward, y left, z up, from each body's own origin (configs/robot.yaml).
import * as THREE from "three";

const HALF_PI = Math.PI / 2;

// Adds meshes to the bodies and returns the materials used.
export function dressRobot(bodies, scarf = 0x0f8f87) {
  const paint = {
    shell: new THREE.MeshPhysicalMaterial({ color: 0xf1f2ee, roughness: 0.38, clearcoat: 0.6, clearcoatRoughness: 0.25 }),
    dark: new THREE.MeshStandardMaterial({ color: 0x26323a, roughness: 0.5, metalness: 0.3 }),
    metal: new THREE.MeshStandardMaterial({ color: 0x9aa9ad, roughness: 0.3, metalness: 0.85 }),
    beak: new THREE.MeshPhysicalMaterial({ color: 0xfa8a10, roughness: 0.45, clearcoat: 0.3 }),
    scarf: new THREE.MeshStandardMaterial({ color: scarf, roughness: 0.85 }),
    eye: new THREE.MeshPhysicalMaterial({ color: 0x0b1013, roughness: 0.08, clearcoat: 1 }),
    glint: new THREE.MeshBasicMaterial({ color: 0xffffff }),
  };
  torso(bodies.torso, paint);
  for (const [side, out] of [["left", 1], ["right", -1]]) {
    thigh(bodies[`${side}_thigh`], paint, out);
    shank(bodies[`${side}_shank`], paint, out);
    foot(bodies[`${side}_foot`], paint);
  }
  return Object.values(paint);
}

function add(parent, geometry, material, position = [0, 0, 0], rotation = [0, 0, 0], scale = [1, 1, 1]) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(...position);
  mesh.rotation.set(...rotation);
  mesh.scale.set(...scale);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

// A smooth body of revolution around z through the given [radius, height] points.
function turned(points, smooth = true) {
  let outline = points.map(([r, z]) => new THREE.Vector2(r, z));
  if (smooth) outline = new THREE.SplineCurve(outline).getPoints(48).map((p) => p.setX(Math.max(p.x, 0)));
  return new THREE.LatheGeometry(outline, 56).rotateX(HALF_PI);
}

function reshape(geometry, change) {
  const p = geometry.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    change(v.fromBufferAttribute(p, i));
    p.setXYZ(i, v.x, v.y, v.z);
  }
  geometry.computeVertexNormals();
  return geometry;
}

function torso(body, paint) {
  // A pear: full breast in front, narrowing into the neck.
  const pear = turned([[0.0005, -0.047], [0.026, -0.046], [0.041, -0.036], [0.048, -0.016], [0.046, 0.008], [0.037, 0.028], [0.026, 0.042], [0.022, 0.050]]);
  add(body, reshape(pear, (v) => {
    const breast = Math.exp(-(((v.z + 0.012) / 0.03) ** 2));
    v.x = v.x * 0.96 + (v.x > 0 ? 0.10 * v.x : 0.05 * v.x) * breast;
  }), paint.shell);
  add(body, new THREE.CylinderGeometry(0.031, 0.027, 0.014, 40).rotateX(HALF_PI), paint.dark, [0, 0, -0.045]);

  // Tail and folded wings.
  const tail = reshape(new THREE.SphereGeometry(1, 28, 18), (v) => {
    v.z = v.z * 0.35 + 0.55 * Math.max(-v.x, 0) ** 2;
    v.y *= 0.75 + 0.25 * v.x;
  });
  add(body, tail, paint.shell, [-0.044, 0, -0.008], [0, 0, 0], [0.026, 0.021, 0.021]);
  for (const out of [1, -1]) {
    const wing = reshape(new THREE.SphereGeometry(1, 36, 22), (v) => {
      const back = Math.max(-v.x, 0);
      v.z = v.z * (1 - 0.45 * back) + 0.18 * back;
    });
    add(body, wing, paint.shell, [-0.006, out * 0.0445, -0.004], [out * 0.10, 0.22, 0], [0.034, 0.0075, 0.022]);
    add(body, new THREE.CylinderGeometry(0.0055, 0.0055, 0.004, 24), paint.dark, [0.012, out * 0.0505, 0.001]);
  }

  // Scarf with a loose end.
  add(body, new THREE.TorusGeometry(0.0255, 0.0062, 14, 48), paint.scarf, [0.002, 0, 0.042], [0, 0.10, 0], [1, 1, 0.9]);
  const end = reshape(new THREE.BoxGeometry(0.004, 0.014, 0.034, 2, 4, 8), (v) => { v.x -= 9 * (v.z - 0.017) ** 2; });
  add(body, end, paint.scarf, [-0.026, 0.013, 0.027], [0.25, 0.25, 0.1]);

  // Head.
  const head = new THREE.Group();
  head.position.set(0.010, 0, 0.069);
  body.add(head);
  add(head, new THREE.SphereGeometry(1, 48, 32), paint.shell, [0, 0, 0], [0, 0, 0], [0.034, 0.0325, 0.031]);
  const bill = (thick, lift) => reshape(new THREE.SphereGeometry(1, 36, 20), (v) => {
    v.y *= 0.78 + 0.22 * v.x;                       // wider towards the tip
    v.z = v.z * thick * (1 - 0.45 * v.x) + lift * v.x * v.x;
  });
  add(head, bill(1, 0.45), paint.beak, [0.038, 0, -0.005], [0, 0.06, 0], [0.020, 0.0165, 0.0062]);
  // The lower half hangs from its back end, so that the beak can open (scene.js).
  const jaw = new THREE.Group();
  jaw.name = "jaw";
  jaw.position.set(0.020, 0, -0.0085);
  head.add(jaw);
  add(jaw, bill(0.8, 0.2), paint.beak, [0.014, 0, -0.002], [0, 0.14, 0], [0.016, 0.0135, 0.0042]);
  for (const out of [1, -1]) {
    add(head, new THREE.SphereGeometry(0.0068, 28, 20), paint.eye, [0.0215, out * 0.0215, 0.0075]);
    add(head, new THREE.SphereGeometry(0.0019, 12, 10), paint.glint, [0.0268, out * 0.0245, 0.0112]);
  }
  for (const [lean, size] of [[-0.75, 0.9], [-0.35, 1.15], [0.05, 0.85]]) {     // tuft
    const feather = new THREE.ConeGeometry(0.0032, 0.016 * size, 12).rotateX(HALF_PI).translate(0, 0, 0.007 * size);
    add(head, feather, paint.shell, [-0.004, 0, 0.0285], [0, lean, 0]);
  }
}

// A motor seen from the side: dark housing, bright cap on the outside.
function motor(body, paint, radius, width, out) {
  add(body, new THREE.CylinderGeometry(radius, radius, width, 36), paint.dark);
  add(body, new THREE.CylinderGeometry(radius * 0.62, radius * 0.7, 0.0025, 32), paint.beak, [0, out * (width / 2 + 0.001), 0], [out > 0 ? 0 : Math.PI, 0, 0]);
  add(body, new THREE.CylinderGeometry(radius * 0.22, radius * 0.22, 0.002, 6), paint.metal, [0, out * (width / 2 + 0.0028), 0]);
}

function thigh(body, paint, out) {
  motor(body, paint, 0.0145, 0.026, out);
  add(body, turned([[0.0005, -0.053], [0.0085, -0.050], [0.0095, -0.038], [0.0125, -0.022], [0.0135, -0.010], [0.0105, 0.001], [0.0005, 0.005]]), paint.shell, [0, 0, 0], [0, 0, 0], [1.05, 0.88, 1]);
}

function shank(body, paint, out) {
  motor(body, paint, 0.0118, 0.023, out);
  for (const y of [-0.0048, 0.0048]) {
    add(body, new THREE.CylinderGeometry(0.0026, 0.0026, 0.052, 16).rotateX(HALF_PI), paint.metal, [-0.003, y, -0.028]);
  }
  add(body, turned([[0.0005, -0.047], [0.0062, -0.044], [0.0072, -0.030], [0.0086, -0.016], [0.0005, -0.007]]), paint.shell, [0.0022, 0, 0]);
}

function foot(body, paint) {
  // Webbed, with three toes. Exactly as long, wide and flat-soled as the real contact box.
  const heel = -0.0325, tip = 0.0425, half = 0.0225, s = new THREE.Shape();
  s.moveTo(heel, 0);
  s.bezierCurveTo(heel, 0.012, heel + 0.012, 0.0135, -0.006, 0.0145);
  s.bezierCurveTo(0.010, 0.017, 0.018, half, 0.029, half);
  s.bezierCurveTo(0.036, half, 0.037, 0.016, 0.0325, 0.0115);
  s.bezierCurveTo(0.036, 0.008, tip, 0.006, tip, 0);
  s.bezierCurveTo(tip, -0.006, 0.036, -0.008, 0.0325, -0.0115);
  s.bezierCurveTo(0.037, -0.016, 0.036, -half, 0.029, -half);
  s.bezierCurveTo(0.018, -half, 0.010, -0.017, -0.006, -0.0145);
  s.bezierCurveTo(heel + 0.012, -0.0135, heel, -0.012, heel, 0);
  const bevel = 0.002;
  const web = new THREE.ExtrudeGeometry(s, { depth: 0.0075 - 2 * bevel, bevelSize: 0, bevelThickness: bevel, bevelOffset: 0, bevelSegments: 3, curveSegments: 14 });
  add(body, web, paint.beak, [0, 0, -0.020 + bevel]);
  for (const [angle, length] of [[0, 0.050], [0.42, 0.043], [-0.42, 0.043]]) {    // toes
    const toe = new THREE.CapsuleGeometry(0.0036, length - 0.008, 8, 16).rotateZ(-HALF_PI).translate(length / 2, 0, 0);
    add(body, toe, paint.beak, [-0.010, 0, -0.0130], [0, 0.03, angle], [1, 1, 0.75]);
  }
  add(body, turned([[0.0005, -0.014], [0.0125, -0.013], [0.0105, -0.007], [0.0075, 0.001], [0.0005, 0.003]]), paint.beak, [0, 0, 0]);
  add(body, new THREE.CylinderGeometry(0.0095, 0.0095, 0.021, 32), paint.dark);
}

// The classic pattern: 12 dark pentagons between 20 light hexagons.
export function footballTexture() {
  const g = (1 + Math.sqrt(5)) / 2, dark = [];
  for (const a of [-1, 1]) for (const b of [-1, 1]) {
    dark.push([0, a, b * g], [a, b * g, 0], [b * g, 0, a]);
  }
  const unit = (v) => v.map((x) => x / Math.hypot(...v));
  const centres = dark.map(unit), faces = [];
  for (let i = 0; i < 12; i++) for (let j = i + 1; j < 12; j++) for (let k = j + 1; k < 12; k++) {
    const near = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2] > 0.4;
    const [p, q, r] = [centres[i], centres[j], centres[k]];
    if (near(p, q) && near(q, r) && near(p, r)) faces.push(unit([p[0] + q[0] + r[0], p[1] + q[1] + r[1], p[2] + q[2] + r[2]]));
  }
  const W = 1024, H = 512, canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const context = canvas.getContext("2d"), image = context.createImageData(W, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const theta = Math.PI * (y + 0.5) / H, phi = 2 * Math.PI * (x + 0.5) / W;
    const d = [-Math.cos(phi) * Math.sin(theta), Math.cos(theta), Math.sin(phi) * Math.sin(theta)];
    let first = -9, second = -9, pentagon = false;
    const look = (c, handicap, isDark) => {
      const near = d[0] * c[0] + d[1] * c[1] + d[2] * c[2] - handicap;
      if (near > first) { second = first; first = near; pentagon = isDark; } else if (near > second) second = near;
    };
    for (const c of centres) look(c, 0.028, true);
    for (const c of faces) look(c, 0, false);
    const seam = first - second < 0.012, tone = seam ? 120 : pentagon ? 28 : 240, i = 4 * (y * W + x);
    image.data[i] = image.data[i + 1] = image.data[i + 2] = tone;
    image.data[i + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}
