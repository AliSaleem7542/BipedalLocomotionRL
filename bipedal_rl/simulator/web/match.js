// The panel and the labels of the match: you against the robot.
const $ = (id) => document.getElementById(id);
const FAST = { slower: "Slower", equal: "Equal" };

export class MatchPanel {
  constructor({ levels, points }, choose) {
    $("match-title").textContent = `First to ${points} points`;
    this.levels = Object.entries(levels).map(([name, speed]) => {
      const button = document.createElement("button");
      button.setAttribute("role", "radio");
      button.dataset.level = name;
      button.textContent = `${FAST[name] ?? name}, ${speed.toFixed(2)} m/s`;
      button.onclick = () => choose(name);
      $("match-levels").append(button);
      return button;
    });
  }

  // Returns the message for the top of the page.
  show({ score, over, level, rival, waiting }, yourFall) {
    $("score-you").textContent = score[0];
    $("score-rival").textContent = score[1];
    for (const b of this.levels) b.setAttribute("aria-checked", b.dataset.level === level);
    state($("tag-you"), yourFall);
    state($("tag-rival"), rival.fall);
    if (!over && yourFall) return "Your robot fell. New start in a moment.";
    if (!over) return waiting ? "Your point! Your robot waits until the other one is as near to the ball." : "";
    return `${score[0] > score[1] ? "You win" : "The robot wins"} ${Math.max(...score)} : ${Math.min(...score)}. Press R for a new match.`;
  }

  // Every drawn picture: keep the labels above the heads.
  place(points) {
    [$("tag-you"), $("tag-rival")].forEach((tag, i) => {
      const [x, y] = points[i];
      tag.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -115%)`;
    });
  }
}

function state(tag, fall) {
  tag.dataset.state = fall ? "fell" : "";
  tag.lastElementChild.textContent = fall ? "✕ Fell" : "";
}
