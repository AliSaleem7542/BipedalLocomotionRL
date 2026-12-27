"""The guided demo: a list of chapters played against the running simulation.

It is a presenter, not an animation. A chapter sets a start and then sends the same
messages a user could send (configs/simulator.yaml), counted in control periods; the
trained policies do the rest live. The same starts are used every time.
"""


class Demo:
    def __init__(self, chapters, dt, set_scene, act):
        """`set_scene(chapter)` prepares a chapter, `act(message)` is a user's action."""
        self.chapters, self.dt = chapters, dt
        self._set_scene, self._act = set_scene, act
        self.length = sum(c["seconds"] for c in chapters)
        self.index, self.steps, self._before, self.line = -1, 0, 0.0, None
        self._lines = 0
        self._next()

    def _next(self):
        self.index += 1
        self.steps = 0
        if self.index < len(self.chapters):
            self.chapter = self.chapters[self.index]
            self._due = sorted(self.chapter["actions"], key=lambda a: a["at"])
            self._set_scene(self.chapter)

    def step(self) -> bool:
        """Do what is due before the next control period. False once the demo is over."""
        if self.steps >= round(self.chapter["seconds"] / self.dt):
            self._before += self.chapter["seconds"]
            self._next()
            if self.index >= len(self.chapters):
                return False
        while self._due and self.steps >= round(self._due[0]["at"] / self.dt):
            action = self._due.pop(0)
            if "say" in action:
                self._lines += 1
                self.line = {"id": self._lines, "text": action["say"]}
            else:
                self._act(action["do"])
        self.steps += 1
        return True

    def frame(self) -> dict:
        return {"chapter": self.index, "titles": [c["title"] for c in self.chapters],
                "note": self.chapter["note"], "line": self.line,
                "time": round(self._before + self.steps * self.dt, 2), "length": self.length}
