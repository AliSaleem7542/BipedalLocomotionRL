"""Protects the laptop during training: pauses when hot, stops if that fails."""
import time
from pathlib import Path

import numpy as np
import psutil

CPU_DIR = Path("/sys/devices/system/cpu")


def cpu_temperature() -> float:
    sensors = getattr(psutil, "sensors_temperatures", dict)()
    return max((s.current for s in sensors.get("coretemp", [])), default=np.nan)


def throttle_events() -> int:
    """Thermal throttling events since boot: the busiest core's plus the package's.

    Every logical CPU repeats the package counter, so summing would overcount.
    """
    def highest(name):
        files = CPU_DIR.glob(f"cpu*/thermal_throttle/{name}_throttle_count")
        return max((int(p.read_text()) for p in files), default=0)
    return highest("core") + highest("package")


def available_memory_mib() -> float:
    return psutil.virtual_memory().available / 2**20


def wait_until_cool(below: float, timeout=600, *, temperature=cpu_temperature, sleep=time.sleep) -> bool:
    """Sleep until the CPU is at or below `below` degrees C. False on timeout."""
    waited = 0
    while temperature() > below:
        if waited >= timeout:
            return False
        sleep(5)
        waited += 5
    return True


class ResourceGuard:
    """Call `check()` often. It pauses if needed and returns a reason to stop, or None.

    Pauses when the CPU stays above `max_temperature` for `sustained_seconds`, or
    as soon as the kernel reports thermal throttling. Stops after `max_pauses`,
    if cooling takes too long, or if memory runs low.
    """

    def __init__(self, settings: dict, log, *, temperature=cpu_temperature,
                 throttling=throttle_events, memory=available_memory_mib,
                 clock=time.monotonic, sleep=time.sleep):
        self.settings, self.log = settings, log
        self.temperature, self.throttling, self.memory = temperature, throttling, memory
        self.clock, self.sleep = clock, sleep
        self.throttled_before = throttling()
        self.hot_since = None
        self.last_check = -np.inf
        self.pauses, self.peak = 0, -np.inf

    def check(self) -> str | None:
        now = self.clock()
        if now - self.last_check < 0.5:
            return None
        self.last_check = now
        s, temperature = self.settings, self.temperature()
        self.peak = np.fmax(self.peak, temperature)
        if self.memory() < s["min_available_mib"]:
            return f"less than {s['min_available_mib']} MiB of memory available"

        if not temperature > s["max_temperature"]:
            self.hot_since = None
        elif self.hot_since is None:
            self.hot_since = now
        new_throttling = self.throttling() - self.throttled_before
        too_long = self.hot_since is not None and now - self.hot_since >= s["sustained_seconds"]
        if new_throttling > 0:
            reason = f"{new_throttling} thermal throttling events"
        elif too_long:
            reason = f"above {s['max_temperature']} C for {s['sustained_seconds']} s"
        else:
            return None

        self.pauses += 1
        self.log(f"PAUSE {self.pauses}: {reason}, CPU at {temperature:.0f} C")
        if self.pauses > s["max_pauses"]:
            return f"overheating again after {s['max_pauses']} pauses ({reason})"
        # Throttling can come from peaks too short for the sensor to show, so the
        # temperature alone cannot tell when to go on: always rest for a while.
        self.sleep(s["min_pause_seconds"])
        if not wait_until_cool(s["resume_below"], temperature=self.temperature, sleep=self.sleep):
            return "the CPU did not cool down"
        self.log(f"resuming at {self.temperature():.0f} C")
        self.hot_since, self.throttled_before = None, self.throttling()
        return None
