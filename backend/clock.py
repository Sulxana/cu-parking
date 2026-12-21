"""Simulated clock for the demo.

Time can run faster than real time (e.g. x60: one real second is one
minute) and can jump forward, so a whole booking fits into a 10-minute
defense. Every part of the app asks this clock for "now".
"""
import time
from datetime import datetime


class SimClock:
    def __init__(self, start_hour=9, start_minute=50, speed=1.0):
        today = datetime.now().replace(hour=start_hour, minute=start_minute,
                                       second=0, microsecond=0)
        self.anchor_real = time.time()
        self.anchor_sim = today.timestamp()
        self.speed = speed

    def now(self):
        return self.anchor_sim + (time.time() - self.anchor_real) * self.speed

    def set_speed(self, speed):
        current = self.now()
        self.anchor_real = time.time()
        self.anchor_sim = current
        self.speed = float(speed)

    def jump(self, minutes):
        self.anchor_sim += minutes * 60

    def reset(self, start_hour=9, start_minute=50, speed=None):
        self.__init__(start_hour, start_minute, self.speed if speed is None else speed)

    def restore(self, sim_ts, speed):
        """Continue from a saved moment (after a server restart), so time never runs backwards."""
        self.anchor_real = time.time()
        self.anchor_sim = float(sim_ts)
        self.speed = float(speed)
