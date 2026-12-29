// Connects the page to the simulation: shows its frames and sends the user's actions.
import { RobotScene } from "./scene.js";
import { MatchPanel } from "./match.js";
import { SideBySide } from "./side_by_side.js";
import { Speech } from "./speech.js";
import { buildTorques, drawFeet, drawSpeed, drawTraining, trim } from "./charts.js";

const $ = (id) => document.getElementById(id);
const DELAY = 0.05;            // s shown behind the newest frame, so that there is one to move towards
const FALLS = { tilt: "It tipped over", height: "It sank down", body_contact: "Its body touched the floor" };

const [setup, trained] = await Promise.all(
  ["api/setup", "api/history"].map(async (url) => (await fetch(url)).json()));
const { model, policies, rates } = setup;
const scene = new RobotScene($("scene"), model);
const speech = new Speech($("bubble"), (on) => { scene.talking = on; });
const sideBySide = setup.compare && new SideBySide(setup.compare, policies);
const matchPanel = setup.match && new MatchPanel(setup.match, (name) => send({ type: "level", name }));
const ballIndex = model.bodies.indexOf("football");
const showTorques = buildTorques($("torques"), model.joints, model.torque_limits);

let socket, frames = [], history = [], playhead = 0, latest = null, dirty = false;
const send = (message) => socket?.readyState === WebSocket.OPEN && socket.send(JSON.stringify(message));

// -- frames from the simulation ----------------------------------------------
function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.error) console.warn(message.error);
    else receive(message);
  };
  socket.onclose = () => {
    say("Not connected. Start the simulator again: python -m bipedal_rl.simulator");
    setTimeout(connect, 1000);
  };
}

function receive(frame) {
  const before = latest;
  latest = frame;
  if (frame.demo?.line && frame.demo.line.id !== before?.demo?.line?.id) speech.tell(frame.demo.line.text);
  if (!frame.compare && !before?.compare && (!before || frame.time !== before.time || frame.goal !== before.goal)) speech.watch(before, frame, ballIndex);
  dirty = true;
  if (!before || !frame.compare !== !before.compare || !frame.match !== !before.match || frame.episode !== before.episode || frame.time < before.time) {
    frames = [];
    history = [];
    playhead = frame.time;
    scene.clearFootprints();
  }
  if (frame.time !== frames.at(-1)?.time) {
    const previous = frames.at(-1);
    frames.push(frame);
    if (frames.length > 60) frames.shift();
    if (frame.compare) {
      frame.compare.robots.forEach((r, i) => (r.push[0] || r.push[1]) && scene.others && scene.showPush(r.push, scene.others[i].arrow));
      return;
    }
    history.push({ time: frame.time, raw: frame.speed, command: frame.command, contact: frame.contact, speed: 0 });
    const recent = history.slice(-25);             // 0.5 s: about one full stride
    history.at(-1).speed = recent.reduce((sum, p) => sum + p.raw, 0) / recent.length;
    trim(history);
    frame.contact.forEach((down, side) => {
      if (down && !previous?.contact[side] && !frame.fall) scene.addFootprint(side, frame.poses[scene.feet[side]]);
    });
  }
  if (!frame.compare && (frame.push[0] || frame.push[1])) scene.showPush(frame.push);
}

let before = performance.now();
function draw(now) {
  const elapsed = Math.min((now - before) / 1000, 0.1);
  before = now;
  if (frames.length) {
    showMode(latest);
    const target = latest.paused ? latest.time : latest.time - DELAY * latest.rate;
    if (!latest.paused) playhead += elapsed * latest.rate;
    const error = target - playhead;               // follow the simulation's clock smoothly
    playhead += Math.abs(error) > 0.25 ? error : error * 0.08;
    let i = frames.length - 1;
    while (i > 0 && frames[i - 1].time > playhead) i--;
    const b = frames[i], a = frames[Math.max(i - 1, 0)];
    const mix = b === a ? 1 : Math.min(Math.max((playhead - a.time) / (b.time - a.time), 0), 1);
    if (latest.compare) scene.setPoses(a.compare.robots, b.compare.robots, mix);
    else scene.setPose(a.poses, b.poses, mix);
    if (latest.match) scene.setRival(a.match.rival.poses, b.match.rival.poses, mix);
  }
  scene.render(elapsed);
  const [x, y] = scene.headOnScreen();
  speech.draw([x, scene.playing ? y - 34 : y]);     // above the label
  if (scene.playing) matchPanel.place(scene.playersOnScreen());
  if (scene.comparing) sideBySide.place(scene.headsOnScreen());
  if (dirty) { dirty = false; showState(); }
  requestAnimationFrame(draw);
}

// -- what the panels show ----------------------------------------------------
function say(text) {
  $("message").hidden = !text;
  if (text && $("message").textContent !== text) $("message").textContent = text;
}

let otherForce = 4, shownChapter = null, shownPolicy = null, readingsAt = 0;
function showState() {
  $("pause").textContent = $("demo-pause").textContent = latest.paused ? "Resume" : "Pause";
  $("pause").setAttribute("aria-pressed", latest.paused);
  for (const b of $("rates").children) b.setAttribute("aria-checked", Number(b.dataset.rate) === latest.rate);
  $("reset").textContent = latest.match ? "New match" : "New start";
  if (latest.demo) showDemo(latest.demo);
  showCommand();
  if (latest.compare) return say(sideBySide.show(latest.compare));
  const f = latest, policy = current();
  if (policy.id !== shownPolicy) { shownPolicy = policy.id; showPolicy(policy); }
  const helped = setup.get_up && policy.gets_up;
  say(f.getting_up ? "Getting up by itself" : f.fall ? `${FALLS[f.fall] ?? "It fell"}. ${helped ? "It will get up by itself" : "New start in a moment"}.` : "");
  if (f.match) say(matchPanel.show(f.match, f.fall));
  $("got-up").hidden = !helped;
  $("get-ups").textContent = f.get_ups;

  drawSpeed($("speed-chart"), history);
  drawFeet($("feet-chart"), history);
  showTorques(f.torque);
  $("falls").textContent = f.falls;
  $("upright").textContent = `${Math.floor(f.upright / 60)}:${String(Math.floor(f.upright % 60)).padStart(2, "0")}`;
  if (performance.now() - readingsAt > 200 || f.paused) {        // slow enough to read
    readingsAt = performance.now();
    const speed = history.at(-1)?.speed ?? 0;
    $("speed").textContent = speed.toFixed(2).replace("-0.00", "0.00").replace("-", "−");
    $("tilt").textContent = `${f.tilt.toFixed(0)}°`;
  }
  $("asked").textContent = f.command > 0 ? `asked for ${f.command.toFixed(2)}` : "asked to stand";

  if (policy.told_speed && document.activeElement !== $("command")) $("command").value = f.wanted;
  showCommand();
  const ball = f.objects ? (policy.steers ? "Shift + click puts the ball there. " : "Click the floor to put the ball there. ") : "";
  $("hint").textContent = `${policy.steers ? "Click the floor and the robot walks there. " : ""}${ball}Drag to turn the view.`;
  if (f.match) $("hint").textContent = f.match.autopilot ? "Your robot goes for the ball by itself. Click to take over."
    : "Click the ball and your robot goes for it. Click the floor and it walks there. Drag to turn the view.";
  $("chase").textContent = f.match ? "Autopilot" : "Chase ball";
  $("chase").disabled = !(policy.steers && f.objects);
  $("chase").setAttribute("aria-pressed", f.match ? f.match.autopilot : f.chasing);
  scene.showGoal(f.chasing ? null : f.goal);
  $("objects").setAttribute("aria-pressed", f.objects);
}

// One robot or the comparison; with all controls, or with only a caption for the demo.
function showMode({ compare, match, demo }) {
  if (scene.comparing === !!compare && scene.playing === !!match && scene.presenting === !!demo) return;
  if (scene.presenting !== !!demo) { scene.presenting = !!demo; scene.resize(); }
  if (!!compare !== scene.comparing) {              // at the usual 2 N nobody falls
    [$("force").value, otherForce] = [otherForce, $("force").value];
  }
  if (!match) scene.setPlaying(false);
  scene.setComparing(!!compare);
  if (match) scene.setPlaying(true);
  speech.until = 0;
  $("bubble").hidden = true;
  document.body.classList.toggle("comparing", !!compare);
  document.body.classList.toggle("presenting", !!demo);
  document.body.classList.toggle("playing", !!match);
  $("one").setAttribute("aria-checked", !compare && !match);
  $("play").setAttribute("aria-checked", !!match);
  $("several").setAttribute("aria-checked", !!compare);
}

function showDemo({ chapter, titles, note, time, length }) {
  if (shownChapter !== chapter) {
    shownChapter = chapter;
    $("demo-title").textContent = titles[chapter];
    $("demo-note").textContent = note;
    $("demo-step").textContent = `${chapter + 1} of ${titles.length}`;
  }
  $("demo-progress").style.transform = `scaleX(${time / length})`;
}

function showPolicy(policy) {
  for (const b of $("policies").children) b.setAttribute("aria-checked", b.dataset.id === policy.id);
  $("checkpoint").replaceChildren(...(policy.file
    ? ["Running ", code(policy.file), " (", code(policy.hash), ")",
      policy.mirror ? ". For right turns the network sees itself in a mirror." : ".",
      ...(setup.get_up && policy.gets_up ? [" After a fall: ", code(setup.get_up.file), "."] : [])]
    : ["No network is running."]));
  $("command").disabled = !policy.told_speed;
  drawTraining($("training"), trained[policy.id], policy.steps);
}

function code(text) {
  const element = document.createElement("code");
  element.textContent = text;
  return element;
}

function showCommand() {
  const told = policies.find((p) => p.id === shownPolicy)?.told_speed, speed = Number($("command").value);
  const limited = steers() && speed > 0.15;
  $("command-value").textContent = limited ? "0.15 m/s while steering" : !told ? "Always asked to stand" : speed ? `${speed.toFixed(2)} m/s` : "Stand still";
  $("force-value").textContent = `${Number($("force").value).toFixed(1)} N for 0.1 s`;
}

// -- the user's actions --------------------------------------------------------
function choice(box, dataset, content, action) {
  const button = document.createElement("button");
  button.setAttribute("role", "radio");
  Object.assign(button.dataset, dataset);
  button.append(...content);
  button.onclick = action;
  box.append(button);
}
for (const p of policies) {
  const name = document.createElement("b"), note = document.createElement("span");
  name.textContent = p.label;
  note.textContent = p.note;
  choice($("policies"), { id: p.id }, [name, note], () => send({ type: "policy", id: p.id }));
}
for (const r of rates) choice($("rates"), { rate: r }, [`${r}×`], () => send({ type: "rate", value: r }));

const compare = (on) => send({ type: "compare", on });
const play = (on) => send({ type: "match", on });
const demo = (on) => send({ type: "demo", on });
const push = (direction) => send({ type: "push", direction, force: Number($("force").value) });
const pause = () => send({ type: "pause", on: !latest?.paused });
const reset = () => send({ type: "reset" });
const objects = () => send({ type: "objects", on: !latest?.objects });
const shapes = () => {
  scene.showShapes(!scene.shapesShown);
  $("shapes").setAttribute("aria-pressed", scene.shapesShown);
};
const chase = () => send({ type: "chase", on: !(latest?.match ? latest.match.autopilot : latest?.chasing) });
const current = () => policies.find((p) => p.id === (latest?.match ? setup.match.policy : latest?.policy));
const steers = () => current()?.steers;
scene.onFloorClick = (x, y, shift) => {
  if (steers() && !shift) send({ type: "go", x, y });
  else if (latest?.objects) send({ type: "ball", x, y });
};
const follow = () => {
  scene.follow = !scene.follow;
  $("follow").setAttribute("aria-pressed", scene.follow);
};
$("command").max = model.max_command;
$("force").max = model.max_push;
$("command").oninput = () => { send({ type: "command", speed: Number($("command").value) }); showCommand(); };
$("force").oninput = showCommand;
$("pause").onclick = $("demo-pause").onclick = pause;
$("modes").hidden = !sideBySide;
$("demo").hidden = !setup.demo;
$("demo").textContent = `Guided demo, ${Math.round(setup.demo)} s`;
$("play").hidden = !matchPanel;
$("one").onclick = () => (latest?.match ? play(false) : compare(false));
$("play").onclick = () => play(true);
$("several").onclick = () => compare(true);
$("demo").onclick = () => demo(true);
$("demo-stop").onclick = () => demo(false);
$("reset").onclick = reset;
$("follow").onclick = follow;
$("objects").onclick = objects;
$("shapes").onclick = shapes;
$("chase").onclick = chase;
const voice = () => {
  speech.setSound(!speech.sound);
  $("voice").setAttribute("aria-pressed", speech.sound);
};
$("voice").onclick = voice;
for (const b of document.querySelectorAll("[data-push]")) b.onclick = () => push(b.dataset.push);

addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const slider = event.target.type === "range", button = event.target.tagName === "BUTTON";
  const arrows = { ArrowUp: "forward", ArrowDown: "backward", ArrowLeft: "left", ArrowRight: "right" };
  if (arrows[event.key] && !slider) { event.preventDefault(); push(arrows[event.key]); }
  else if (event.key === " " && !button) { event.preventDefault(); pause(); }
  else if (event.key === "g") demo(true);
  else if (event.key === "Escape" && latest?.demo) demo(false);
  else if (event.key === "s") compare(!latest?.compare);
  else if (event.key === "m") play(!latest?.match);
  else if (event.key === "r") reset();
  else if (event.key === "f") follow();
  else if (event.key === "o") objects();
  else if (event.key === "p") shapes();
  else if (event.key === "c") chase();
  else if (event.key === "v") voice();
  else if (policies[event.key - 1]) send({ type: "policy", id: policies[event.key - 1].id });
});

connect();
requestAnimationFrame(draw);
window.simulator = { get latest() { return latest; }, scene, speech };     // for tests and the console
