// The 3D view. Draws the poses it is given and never moves the robot by itself.
import * as THREE from "three";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { RoomEnvironment } from "./vendor/three/RoomEnvironment.js";
import { RoundedBoxGeometry } from "./vendor/three/RoundedBoxGeometry.js";
import { dressRobot, footballTexture } from "./robot_look.js";

const FLOOR = 0x0c1719, LEFT = 0x338ced, RIGHT = 0xe76624;
const SCALE = 10;              // the robot is 25 cm tall; larger units suit shadows better
const GRID = 0.5;              // m covered by one tile of the floor texture
const PRINTS = 240;            // footprints kept
const LANE = 0.42;             // m between the robots of the comparison; only in the picture
const SCARVES = [0x7d8a8c, 0x0f8f87, 0xd2700a];
// Marks are smaller than the foot: its steps are shorter than its feet, so whole prints would overlap.
const FOOT = [0.005, 0.010, 0.013];      // forward offset, half length, half width

export class RobotScene {
  constructor(canvas, model) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 0.9;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(FLOOR);
    this.scene.fog = new THREE.Fog(FLOOR, 9, 32);
    const generator = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = generator.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.3;
    generator.dispose();

    // MuJoCo's axes: x forward, y left, z up, in metres.
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2;
    this.world.scale.setScalar(SCALE);
    this.scene.add(this.world);

    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
    this.camera.position.set(3.2, 2.9, 8.8);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 1.1, 0);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 2.5;
    this.controls.maxDistance = 22;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;
    this.follow = true;

    this.addLights();
    this.addFloor();
    this.model = model;
    this.addRobot(model);
    this.others = null;            // the robots of the comparison, once it is opened
    this.comparing = this.playing = false;
    this.addFootprints();
    this.arrow = this.makeArrow();
    this.world.add(this.arrow);
    this.addGoal();
    this.watchClicks();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  addLights() {
    this.sun = new THREE.DirectionalLight(0xfff1dd, 2.3);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.radius = 4;
    this.sun.shadow.normalBias = 0.02;
    Object.assign(this.sun.shadow.camera, { left: -3, right: 3, top: 4, bottom: -2, near: 1, far: 20 });
    const rim = new THREE.DirectionalLight(0x6fd3d0, 0.7);
    rim.position.set(-6, 4, -7);
    this.scene.add(this.sun, this.sun.target, rim);
  }

  addFloor() {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 512;
    const g = canvas.getContext("2d");
    g.fillStyle = "#0f1f22";
    g.fillRect(0, 0, 512, 512);
    g.fillStyle = "#172d31";                       // every 10 cm
    for (let i = 1; i < 5; i++) {
      g.fillRect(i * 102.4 - 1, 0, 2, 512);
      g.fillRect(0, i * 102.4 - 1, 512, 2);
    }
    g.fillStyle = "#264449";                       // every 50 cm
    g.fillRect(0, 0, 512, 3);
    g.fillRect(0, 0, 3, 512);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(16, 16);                     // an 8 m floor
    texture.anisotropy = 8;
    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(16 * GRID, 16 * GRID),
      new THREE.MeshStandardMaterial({ map: texture, roughness: 0.8 }));
    this.floor.receiveShadow = true;
    this.world.add(this.floor);
  }

  addRobot(model) {
    this.bodies = model.bodies.map(() => new THREE.Group());
    this.world.add(...this.bodies);
    const byName = Object.fromEntries(model.bodies.map((name, i) => [name, this.bodies[i]]));
    this.look = dressRobot(byName);
    this.jaw = byName.torso.getObjectByName("jaw");
    this.talking = false;
    this.shapes = [];
    this.shapesShown = false;
    const outline = new THREE.MeshBasicMaterial({ color: 0x7fe3dc, wireframe: true, transparent: true, opacity: 0.35 });
    for (const s of model.shapes) {
      const name = model.bodies[s.body], loose = !/^(torso|left_|right_)/.test(name);
      const mesh = new THREE.Mesh(geometry(s), loose ? objectMaterial(s, name) : outline);
      mesh.position.set(...s.pos);
      mesh.quaternion.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]);
      if (loose) mesh.castShadow = mesh.receiveShadow = true;
      else { mesh.visible = false; this.shapes.push(mesh); }
      this.bodies[s.body].add(mesh);
    }
    this.torso = this.bodies[model.bodies.indexOf("torso")];
    this.ball = this.bodies[model.bodies.indexOf("football")];
    this.feet = ["left_foot", "right_foot"].map((n) => model.bodies.indexOf(n));
  }

  addFootprints() {
    const [, length, width] = FOOT, s = new THREE.Shape();   // a webbed foot
    s.moveTo(-length, 0);
    s.lineTo(length * 0.55, width);
    s.quadraticCurveTo(length * 0.5, width * 0.5, length, 0);
    s.quadraticCurveTo(length * 0.5, -width * 0.5, length * 0.55, -width);
    s.closePath();
    this.prints = new THREE.InstancedMesh(new THREE.ShapeGeometry(s), new THREE.MeshBasicMaterial({
      transparent: true, opacity: 0.8, depthWrite: false }), PRINTS);
    this.prints.frustumCulled = false;
    this.printInfo = [];
    this.clearFootprints();
    this.world.add(this.prints);
  }

  makeArrow() {
    const material = new THREE.MeshBasicMaterial({ color: 0xfa9e1f });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 1, 12), material);
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.012, 0.028, 20), material);
    shaft.rotation.z = head.rotation.z = -Math.PI / 2;     // along +x
    const arrow = new THREE.Group();
    arrow.add(shaft, head);
    arrow.visible = false;
    return arrow;
  }

  // -- the comparison: several robots next to each other, seen from the front ------
  setComparing(on) {
    if (on === this.comparing) return;
    this.comparing = on;
    this.others ??= SCARVES.map((scarf, i) => {
      const group = new THREE.Group(), arrow = this.makeArrow();
      const names = this.model.bodies.filter((name) => /^(torso|left_|right_)/.test(name));
      const bodies = names.map(() => new THREE.Group());
      group.position.y = (i - 1) * LANE;
      group.add(...bodies, arrow);
      this.world.add(group);
      dressRobot(Object.fromEntries(names.map((name, n) => [name, bodies[n]])), scarf);
      return { group, bodies, arrow, torso: bodies[names.indexOf("torso")] };
    });
    for (const o of this.others) o.group.visible = on;
    for (const body of this.bodies) body.visible = false;      // until its next pose
    this.arrow.visible = false;
    this.goal.visible = false;
    if (on) this.view = [this.camera.position.clone().sub(this.controls.target), this.controls.target.y];
    const target = this.controls.target, far = Math.max(1, 1.6 / this.camera.aspect);
    const from = on ? new THREE.Vector3(18.5, 4.6, 2.2).multiplyScalar(far) : this.view[0];
    target.set(on ? 0 : this.torso.position.x * SCALE, on ? 1.2 : this.view[1], on ? 0 : -this.torso.position.y * SCALE);
    this.camera.position.copy(target).add(from);
    [this.scene.fog.near, this.scene.fog.far] = on ? [20 * far, 45 * far] : [9, 32];
    const wide = on ? 8 : 3;
    Object.assign(this.sun.shadow.camera, { left: -wide, right: wide }).updateProjectionMatrix();
    this.controls.maxDistance = on ? 22 * far : 22;
    this.resize();
  }

  // -- the match: a second robot in the same world -------------------------------
  setPlaying(on) {
    if (on === this.playing) return;
    this.playing = on;
    if (!this.rival) {
      const names = this.model.bodies.filter((name) => /^(torso|left_|right_)/.test(name));
      const bodies = names.map(() => new THREE.Group());
      this.world.add(...bodies);
      dressRobot(Object.fromEntries(names.map((name, n) => [name, bodies[n]])), SCARVES[2]);
      this.rival = { bodies, torso: bodies[names.indexOf("torso")] };
    }
    for (const body of [...this.bodies, ...this.rival.bodies]) body.visible = false;     // until the next pose
    this.arrow.visible = this.goal.visible = false;
    this.middle = null;
    const target = this.controls.target;
    if (on) this.oneView = [this.camera.position.clone().sub(target), target.y];
    target.y = on ? 0.6 : this.oneView[1];
    const from = on ? new THREE.Vector3(-15.5, 13.7, 12).multiplyScalar(Math.max(1, 1.5 / this.camera.aspect)) : this.oneView[0];
    this.camera.position.copy(target).add(from);
    [this.scene.fog.near, this.scene.fog.far] = on ? [20, 45] : [9, 32];
    const wide = on ? 10 : 3;
    Object.assign(this.sun.shadow.camera, { left: -wide, right: wide, top: on ? 10 : 4, bottom: on ? -10 : -2 }).updateProjectionMatrix();
    this.controls.maxDistance = on ? 34 : 22;
  }

  setRival(a, b, mix) { move(this.rival.bodies, a, b, mix); }

  setPoses(a, b, mix) {
    this.others.forEach(({ bodies }, i) => move(bodies, a[i].poses, b[i].poses, mix));
  }

  headsOnScreen() {
    // At one height, also above a robot that lies on the floor.
    return this.others.map(({ group, torso }) => this.onScreen(group, torso.position.x, torso.position.y, 0.28));
  }

  // The simple shapes that carry the mass and touch things, over a faded robot.
  showShapes(on) {
    this.shapesShown = on;
    for (const mesh of this.shapes) mesh.visible = on;
    for (const material of this.look) {
      material.transparent = on;
      material.opacity = on ? 0.25 : 1;
      material.needsUpdate = true;
    }
  }

  // A click that is not a drag reports the point of the floor under it, in metres.
  watchClicks() {
    let start = null;
    const ray = new THREE.Raycaster(), floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.canvas.addEventListener("pointerdown", (e) => { start = [e.clientX, e.clientY]; });
    this.canvas.addEventListener("pointerup", (e) => {
      if (!start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 5) return;
      const box = this.canvas.getBoundingClientRect(), hit = new THREE.Vector3();
      ray.setFromCamera(new THREE.Vector2((e.clientX - box.left) / box.width * 2 - 1,
        1 - (e.clientY - box.top) / box.height * 2), this.camera);
      if (this.playing && this.ball.visible) {        // the ball itself, not the floor seen behind it
        const ball = this.ball.getWorldPosition(new THREE.Vector3());
        if (ray.ray.distanceToPoint(ball) < 0.7) return this.onFloorClick?.(ball.x / SCALE, -ball.z / SCALE, false);
      }
      if (ray.ray.intersectPlane(floor, hit)) this.onFloorClick?.(hit.x / SCALE, -hit.z / SCALE, e.shiftKey);
    });
  }

  addGoal() {
    const ring = (inner, outer, opacity) => new THREE.Mesh(new THREE.RingGeometry(inner, outer, 64),
      new THREE.MeshBasicMaterial({ color: 0xfa9e1f, transparent: true, opacity, depthWrite: false }));
    this.goal = new THREE.Group();
    this.goal.add(ring(0.094, 0.100, 0.9), ring(0, 0.012, 0.9), ring(0.012, 0.094, 0.10));  // 10 cm: counts as reached
    this.goal.position.z = 0.001;
    this.goal.visible = false;
    this.world.add(this.goal);
  }

  showGoal(point) {
    this.goal.visible = !!point;
    if (point) this.goal.position.set(point[0], point[1], 0.001);
  }

  clearFootprints() {
    this.printInfo.length = 0;
    this.prints.count = 0;
  }

  // `pose` is the foot body's [x, y, z, qw, qx, qy, qz] when it touched down.
  addFootprint(side, pose) {
    const [x, y, , w, i, j, k] = pose;
    const yaw = Math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k));
    this.printInfo.push({ side, yaw, x: x + FOOT[0] * Math.cos(yaw), y: y + FOOT[0] * Math.sin(yaw) });
    if (this.printInfo.length > PRINTS) this.printInfo.shift();
    const matrix = new THREE.Matrix4(), color = new THREE.Color(), floor = new THREE.Color(0x0f1f22);
    this.printInfo.forEach((p, n) => {
      matrix.makeRotationZ(p.yaw).setPosition(p.x, p.y, 0.0006);
      const age = (this.printInfo.length - n) / PRINTS;
      this.prints.setMatrixAt(n, matrix);
      this.prints.setColorAt(n, color.set(p.side ? RIGHT : LEFT).lerp(floor, age));
    });
    this.prints.count = this.printInfo.length;
    this.prints.instanceMatrix.needsUpdate = this.prints.instanceColor.needsUpdate = true;
  }

  // The real push lasts 0.1 s, too short to notice, so the arrow stays a little longer.
  showPush([x, y], arrow = this.arrow) {
    const force = Math.hypot(x, y), length = 0.02 + 0.02 * force;
    arrow.rotation.z = Math.atan2(y, x);
    arrow.children[0].scale.y = length;
    arrow.children[0].position.x = -0.075 - length / 2;
    arrow.children[1].position.x = -0.065;
    arrow.visible = true;
    arrow.userData.until = performance.now() + 450;
  }

  // Two frames' poses and how far (0 to 1) the moment to draw lies between them.
  setPose(a, b, mix) {
    move(this.bodies, a, b, mix);
  }

  playersOnScreen() { return [this.torso, this.rival.torso].map((t) => this.onScreen(this.world, t.position.x, t.position.y, 0.28)); }

  // Where the top of the head is on the screen, in pixels.
  headOnScreen() { return this.onScreen(this.torso, 0.01, 0, 0.115); }

  onScreen(body, x, y, z) {
    const v = body.localToWorld(new THREE.Vector3(x, y, z)).project(this.camera);
    return [(v.x + 1) / 2 * this.canvas.clientWidth, (1 - v.y) / 2 * this.canvas.clientHeight];
  }

  render(elapsed) {
    // Decoration, like the rest of the look: the beak is not part of the physics.
    const open = this.talking ? 0.16 + 0.16 * Math.sin(performance.now() / 45) : 0;
    this.jaw.rotation.y += (open - this.jaw.rotation.y) * 0.4;
    const p = this.torso.position.clone();
    if (this.comparing) {           // follow the middle of the group
      const middle = (values) => (Math.min(...values) + Math.max(...values)) / 2;
      p.set(middle(this.others.map((o) => o.torso.position.x)),
        middle(this.others.map((o) => o.group.position.y + o.torso.position.y)), 0);
    }
    if (this.playing) {             // the middle of the robots and the ball, moving there gently
      p.add(this.rival.torso.position).multiplyScalar(0.5).add(this.ball.position).multiplyScalar(0.5);
      p.copy(this.middle ? this.middle.lerp(p, 1 - Math.exp(-1.5 * elapsed)) : (this.middle = p.clone()));
    }
    this.floor.position.set(Math.round(p.x / GRID) * GRID, Math.round(p.y / GRID) * GRID, 0);
    const x = p.x * SCALE, z = -p.y * SCALE;
    this.sun.position.set(x + 3, 8, z + 4);
    this.sun.target.position.set(x, 0, z);
    if (this.follow) {
      const target = this.controls.target, dx = x - target.x, dz = z - target.z;
      target.x += dx; target.z += dz;
      this.camera.position.x += dx; this.camera.position.z += dz;
    }
    for (const { arrow, torso } of [this, ...(this.others ?? [])]) {
      if (!arrow.visible) continue;
      arrow.position.copy(torso.position);
      arrow.visible = performance.now() < arrow.userData.until;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Leave room for the control bar that covers the bottom of a wide window.
    // The comparison is wide: move it out from behind the panel on the left.
    const aside = this.comparing && !this.presenting ? -110 : 0;
    if (w > 1000) this.camera.setViewOffset(w, h, aside, h * 0.05, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }
}

const q0 = new THREE.Vector3();

function move(bodies, a, b, mix) {
  const q = new THREE.Quaternion();
  bodies.forEach((body, n) => {
    const p = a[n], r = b[n];
    body.visible = !!(p && r);       // the objects may have been taken away
    if (!body.visible) return;
    body.position.set(p[0], p[1], p[2]).lerp(q0.set(r[0], r[1], r[2]), mix);
    body.quaternion.set(p[4], p[5], p[6], p[3]).slerp(q.set(r[4], r[5], r[6], r[3]), mix);
  });
}

const BLOCKS = [0x00a888, 0x9887ef, 0xe24d8b];
let blocks = 0;
function objectMaterial(shape, name) {
  return new THREE.MeshStandardMaterial(shape.type === "sphere"
    ? { map: footballTexture(), roughness: 0.4 }
    : { color: BLOCKS[blocks++ % BLOCKS.length], roughness: 0.55 });
}

function geometry({ type, size }) {
  const [a, b, c] = size;
  switch (type) {
    case "sphere": return new THREE.SphereGeometry(a, 32, 20);
    case "box": return new RoundedBoxGeometry(2 * a, 2 * b, 2 * c, 3, Math.min(a, b, c) * 0.4);
    case "capsule": return new THREE.CapsuleGeometry(a, 2 * b, 10, 24).rotateX(Math.PI / 2);
    case "cylinder": return new THREE.CylinderGeometry(a, a, 2 * b, 32).rotateX(Math.PI / 2);
    default: throw new Error(`cannot draw a ${type}`);
  }
}
