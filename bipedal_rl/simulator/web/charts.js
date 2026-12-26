// The measurements beside the scene.
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLORS = { left: css("--left"), right: css("--right"), text: css("--text"), quiet: css("--quiet"),
  line: css("--line"), raised: css("--raised") };

function prepare(canvas) {
  const ratio = devicePixelRatio, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "11px system-ui, sans-serif";
  return [g, w, h];
}

const SPEED_SECONDS = 8, FEET_SECONDS = 4, LABELS = 34;

export function drawSpeed(canvas, history) {
  const [g, w, h] = prepare(canvas), now = history.at(-1)?.time ?? 0;
  const top = 0.3, bottom = -0.1, right = w - LABELS;
  const x = (t) => right * (1 - (now - t) / SPEED_SECONDS);
  const y = (v) => h * (top - Math.min(Math.max(v, bottom), top)) / (top - bottom);
  g.fillStyle = COLORS.quiet;
  g.textBaseline = "middle";
  for (const v of [0, 0.1, 0.2]) {
    g.fillRect(0, 0, 0, 0);
    g.globalAlpha = 0.25;
    g.fillRect(0, Math.round(y(v)), right, 1);
    g.globalAlpha = 1;
    g.fillText(v.toFixed(1), right + 8, y(v));
  }
  const line = (key, color, dash, width) => {
    g.beginPath();
    history.forEach((p, i) => g[i ? "lineTo" : "moveTo"](x(p.time), y(p[key])));
    g.setLineDash(dash);
    g.strokeStyle = color;
    g.lineWidth = width;
    g.stroke();
    g.setLineDash([]);
  };
  g.save();
  g.beginPath(); g.rect(0, 0, right, h); g.clip();
  line("command", COLORS.quiet, [4, 4], 1.5);
  line("speed", COLORS.text, [], 2);
  g.restore();
}

export function drawFeet(canvas, history) {
  const [g, w, h] = prepare(canvas), now = history.at(-1)?.time ?? 0;
  const start = 40, x = (t) => w - (w - start) * (now - t) / FEET_SECONDS;
  g.textBaseline = "middle";
  ["left", "right"].forEach((side, i) => {
    const y = i * (h / 2 + 1), height = h / 2 - 3;
    g.fillStyle = COLORS.quiet;
    g.fillText(side === "left" ? "Left" : "Right", 0, y + height / 2);
    g.fillStyle = COLORS.raised;
    g.fillRect(start, y, w - start, height);
    g.fillStyle = COLORS[side];
    let from = null;
    const close = (t) => {
      if (from !== null) g.fillRect(Math.max(x(from), start), y, x(t) - Math.max(x(from), start), height);
      from = null;
    };
    for (const p of history) {
      if (p.time < now - FEET_SECONDS) continue;
      if (p.contact[i]) from ??= p.time;
      else close(p.time);
    }
    close(now);
  });
}

export function trim(history) {
  while (history.length && history.at(-1).time - history[0].time > SPEED_SECONDS) history.shift();
}

export function buildTorques(box, joints, limits) {
  const names = { hip_pitch: "hip", hip_roll: "hip roll", knee: "knee", ankle: "ankle" };
  const rows = joints.map((joint, i) => {
    const [side, ...rest] = joint.split("_");
    const label = document.createElement("span"), track = document.createElement("div");
    const bar = document.createElement("i"), value = document.createElement("span");
    label.textContent = `${side === "left" ? "Left" : "Right"} ${names[rest.join("_")]}`;
    track.className = "track"; value.className = "value";
    bar.style.background = COLORS[side];
    track.append(bar);
    box.append(label, track, value);
    return { bar, value, limit: limits[i] };
  });
  return (torques) => rows.forEach(({ bar, value, limit }, i) => {
    bar.style.transform = `scaleX(${Math.max(-1, Math.min(1, torques[i] / limit))})`;
    value.textContent = `${torques[i] < 0 ? "−" : ""}${Math.abs(torques[i]).toFixed(2)}`;
  });
}

const METRICS = {
  alternation: ["Learning to use both feet in turn", "Share of steps taken with the other foot; 0 until it takes 5 steps in 10 s"],
  survival: ["Learning to stay up when pushed", "Share of pushed 10 s episodes survived"],
};

// Real evaluations from the training runs. Lines are not joined between runs.
export function drawTraining(section, history, checkpoint) {
  const title = section.querySelector("h2"), box = section.querySelector("div"), note = section.querySelector("p");
  section.hidden = !history;
  if (!history) return;
  let offset = 0;
  const runs = history.runs.map(({ run, steps, values }, i) => {
    const before = history.runs[i - 1];
    if (before && steps[0] < before.steps.at(-1)) offset += before.steps.at(-1);   // counted from 0 again
    return { run, points: steps.map((s, n) => ({ steps: s + offset, value: values[n], run })) };
  });
  const all = runs.flatMap((r) => r.points), total = all.at(-1).steps;
  // The evaluation of the checkpoint that is running now, in the last of the runs.
  const chosen = runs.at(-1).points.reduce((a, b) =>
    (Math.abs(b.steps - offset - checkpoint) < Math.abs(a.steps - offset - checkpoint) ? b : a));
  const W = 240, H = 114, L = 30, R = 34, T = 18, B = 20;
  const x = (s) => L + (W - L - R) * s / total, y = (v) => T + (H - T - B) * (1 - v);
  const [heading, meaning] = METRICS[history.metric];
  title.textContent = heading;
  const separate = runs.some((r) => r.points[0].steps > 0 && r.points[0].steps === offset);
  note.textContent = `${meaning}, tested without noise during training.` +
    (separate ? ` ${runs.length} runs, each from the best checkpoint of the one before.` : "") +
    " The dot is the policy running now.";

  const percent = (v) => `${Math.round(v * 100)}%`, million = (s) => `${+(s / 1e6).toFixed(1)}M`;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${heading}: from ${percent(all[0].value)} to ${percent(chosen.value)} after ${million(chosen.steps)} training steps">`;
  for (const v of [0, 0.5, 1]) {
    svg += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${COLORS.line}"/>` +
      `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v * 100}</text>`;
  }
  svg += `<text x="${L}" y="${H - 4}">0</text><text x="${W - R}" y="${H - 4}" text-anchor="end">${million(total)} steps</text>`;
  runs.forEach(({ points }) => {
    svg += `<polyline fill="none" stroke="${COLORS.left}" stroke-width="2" stroke-linejoin="round" points="${points.map((p) => `${x(p.steps)},${y(p.value)}`).join(" ")}"/>`;
  });
  svg += `<text class="end" x="${x(chosen.steps) + 7}" y="${y(chosen.value) - 6}">${percent(chosen.value)}</text>` +
    `<circle id="dot" r="4" fill="${COLORS.left}" cx="${x(chosen.steps)}" cy="${y(chosen.value)}"/></svg><div id="tip" hidden></div>`;
  box.innerHTML = svg;

  const tip = box.querySelector("#tip"), dot = box.querySelector("#dot");
  box.onpointermove = (event) => {
    const rect = box.getBoundingClientRect(), k = rect.width / W, at = (event.clientX - rect.left) / k;
    const p = all.reduce((a, b) => (Math.abs(x(b.steps) - at) < Math.abs(x(a.steps) - at) ? b : a));
    dot.setAttribute("cx", x(p.steps)); dot.setAttribute("cy", y(p.value));
    tip.textContent = `${percent(p.value)} after ${(p.steps / 1e6).toFixed(2)}M steps`;
    tip.style.left = `${Math.min(Math.max(x(p.steps) * k, 70), rect.width - 70)}px`;
    tip.style.top = `${y(p.value) * k + (p.value > 0.7 ? 44 : 0)}px`;
    tip.hidden = false;
  };
  box.onpointerleave = () => {
    tip.hidden = true;
    dot.setAttribute("cx", x(chosen.steps)); dot.setAttribute("cy", y(chosen.value));
  };
}
