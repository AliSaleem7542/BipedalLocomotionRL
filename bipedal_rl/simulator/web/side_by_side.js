// The panel and the labels of the side-by-side comparison.
const $ = (id) => document.getElementById(id);

export class SideBySide {
  constructor(compare, policies) {
    this.measured = compare.measured;
    this.robots = compare.robots.map((id) => {
      const policy = policies.find((p) => p.id === id);
      const row = element("li"), name = element("b"), note = element("span"), live = element("span"), tests = element("span");
      name.textContent = policy.label;
      note.textContent = id === "untrained" ? "Before any learning" : policy.note;
      note.className = tests.className = "quiet";
      row.append(name, note, live, tests);
      $("compare-list").append(row);
      const tag = element("div"), state = element("span");
      tag.className = "tag";
      tag.append(Object.assign(element("b"), { textContent: policy.label }), state);
      $("tags").append(tag);
      return { id, live, tests, tag, state };
    });
    const asked = compare.robots.map((id) => policies.find((p) => p.id === id)).filter((p) => p.told_speed).map((p) => p.label);
    $("compare-asked").textContent = `${asked.join(" and ")}: asked to walk at ${compare.speed.toFixed(2)} m/s. `
      + "Each robot has its own copy of the physics, so they cannot touch.";
  }

  show({ robots, rounds, over, push_in, direction, force }) {
    const tested = this.measured[`${direction} ${force}`];
    robots.forEach((r, i) => {
      const { live, tests, tag, state } = this.robots[i], test = tested?.[r.id];
      live.textContent = rounds ? `Stayed up in ${r.stayed_up} of ${rounds} ${rounds === 1 ? "round" : "rounds"}` : "First round";
      tests.textContent = test ? `Recorded test of this push: ${test[0]} of ${test[1]}` : "";
      tag.dataset.state = r.fell ? "fell" : over ? "up" : "";
      state.textContent = r.fell ? "✕ Fell" : over ? "✓ Stayed up" : push_in > 0 ? "Ready" : "Standing";
    });
    $("compare-push").textContent = `Push ${direction}, ${force.toFixed(1)} N for 0.1 s`;
    return push_in > 0 ? `The same push hits all of them in ${Math.ceil(push_in)} s`
      : over ? "" : `Pushed ${direction} with ${force.toFixed(1)} N`;
  }

  // Every drawn picture: keep the labels above the heads.
  place(points) {
    points.forEach(([x, y], i) => {
      this.robots[i].tag.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -115%)`;
    });
  }
}

function element(name) { return document.createElement(name); }
