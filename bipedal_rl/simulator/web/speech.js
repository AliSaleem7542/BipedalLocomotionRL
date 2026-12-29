// What the robot says. Fixed lines for things that really happen in the simulation; it
// has not learned to speak. Spoken by a voice on this computer if there is one, never
// by an online voice, else by a quack; always written in a bubble as well.
const LINES = {
  hello: ["Hello! Click the floor and I will walk there."],
  fall: ["Ouch!", "Oops!", "Whoa!"],
  up: ["I am up again!", "Back on my feet!"],
  go: ["On my way!", "Okay, going there!"],
  arrived: ["Here I am!", "I made it!"],
  chase: ["I will get that ball!"],
  kick: ["Got it!", "Kick!", "Nice shot!"],
  push: ["Hey!", "Stop pushing!"],
  point: ["Got it!", "My point!", "I was faster!"],
  missed: ["Oh no!", "Next one is mine!"],
  won: ["We won!"],
  lost: ["Good game!"],
};
const REST = { push: 4, kick: 6 };                 // s before the same kind of remark again
const BALL_KICKED = 0.15;                          // m/s

export class Speech {
  constructor(bubble, onTalking) {
    Object.assign(this, { bubble, onTalking, sound: true, last: {}, until: 0, count: {} });
    this.voices = window.speechSynthesis;
    this.voices?.getVoices();                      // starts loading them
  }

  say(kind) {
    const now = performance.now();
    if (now - (this.last[kind] ?? -1e9) < 1000 * (REST[kind] ?? 0.5)) return;
    this.last[kind] = now;
    this.count[kind] = (this.count[kind] ?? -1) + 1;
    this.tell(LINES[kind][this.count[kind] % LINES[kind].length]);
  }

  tell(text) {
    const now = performance.now();
    this.bubble.textContent = text;
    this.bubble.hidden = false;
    this.talkUntil = now + 350 + 55 * text.length;
    this.until = this.talkUntil + 900;
    if (this.sound && navigator.userActivation?.hasBeenActive) this.speak(text);
  }

  speak(text) {
    const voice = this.voices?.getVoices().find((v) => v.localService && v.lang.startsWith("en"));
    if (!voice) return this.quack(text.split(" ").length);
    this.voices.cancel();
    const words = new SpeechSynthesisUtterance(text);
    Object.assign(words, { voice, pitch: 1.7, rate: 1.1 });
    this.voices.speak(words);
  }

  quack(times) {
    this.audio ??= new AudioContext();
    const a = this.audio;
    for (let i = 0; i < Math.min(times, 4); i++) {
      const start = a.currentTime + i * 0.17, wave = a.createOscillator(), nose = a.createBiquadFilter(), loud = a.createGain();
      wave.type = "sawtooth";
      wave.frequency.setValueAtTime(330 + 40 * (i % 2), start);
      wave.frequency.exponentialRampToValueAtTime(210, start + 0.13);
      Object.assign(nose, { type: "bandpass" });
      nose.frequency.value = 1150;
      nose.Q.value = 3;
      loud.gain.setValueAtTime(0.0001, start);
      loud.gain.exponentialRampToValueAtTime(0.22, start + 0.02);
      loud.gain.exponentialRampToValueAtTime(0.0001, start + 0.14);
      wave.connect(nose).connect(loud).connect(a.destination);
      wave.start(start);
      wave.stop(start + 0.15);
    }
  }

  setSound(on) {
    this.sound = on;
    if (!on) this.voices?.cancel();
  }

  // Compares two frames that follow each other and remarks on what changed.
  watch(before, now, ball) {
    if (!before) return this.say("hello");
    if (before.policy !== now.policy || before.objects !== now.objects) return;
    if (now.fall && !before.fall) return this.say("fall");
    if (now.get_ups > before.get_ups) return this.say("up");
    if (now.episode !== before.episode || now.fall) return;
    if (now.match) {
      const [mine, other] = now.match.score, [mineBefore, otherBefore] = before.match.score;
      if (mine > mineBefore) return this.say(now.match.over ? "won" : "point");
      if (other > otherBefore) return this.say(now.match.over ? "lost" : "missed");
    }
    if (now.chasing && !before.chasing) return this.say("chase");
    if (!now.chasing && now.goal && String(now.goal) !== String(before.goal)) return this.say("go");
    if (before.goal && !now.goal && !before.chasing && now.upright > before.upright) return this.say("arrived");
    if ((now.push[0] || now.push[1]) && !(before.push[0] || before.push[1])) return this.say("push");
    const a = before.poses[ball], b = now.poses[ball], t = now.time - before.time;
    if (a && b && t > 0) {
      const speed = Math.hypot(b[0] - a[0], b[1] - a[1]) / t;
      const near = Math.hypot(b[0] - now.poses[0][0], b[1] - now.poses[0][1]) < 0.2;
      if (speed > BALL_KICKED && (this.ballSpeed ?? 0) <= BALL_KICKED && speed < 5 && near) this.say("kick");
      this.ballSpeed = speed;
    }
  }

  // Every drawn picture: keep the bubble above the head and stop when it is over.
  draw([x, y]) {
    const now = performance.now();
    this.onTalking(now < (this.talkUntil ?? 0));
    if (now > this.until) this.bubble.hidden = true;
    else this.bubble.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -130%)`;
  }
}
