"""Time warp. There is no pause: the universe always runs at 1x or faster."""


class TimeControl:
    LEVELS = (1, 5, 25, 100, 1000, 10000, 100000, 1000000)
    LEAD = 2.0  # real seconds of approach per e-fold; at this distance warp reaches 1x

    def __init__(self):
        self.requested, self.auto = 1, True

    def set(self, level):
        self.requested = min(self.LEVELS, key=lambda x: abs(x - level))

    def step(self, direction):
        i = self.LEVELS.index(self.requested) + direction
        self.requested = self.LEVELS[min(max(i, 0), len(self.LEVELS) - 1)]

    def effective(self, t, events):
        """Requested warp, eased down so that important events are reached at real time."""
        if not self.auto:
            return self.requested
        ahead = [e - t for e in events if e > t]
        return min(self.requested, max(1.0, min(ahead) / self.LEAD)) if ahead else self.requested
