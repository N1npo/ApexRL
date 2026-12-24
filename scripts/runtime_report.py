"""Opt-in exclusive stage timing. No instrumentation in the normal clients."""
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np


class Timers(ExitStack):
    def __init__(self, clock=perf_counter):
        super().__init__()
        self.clock = clock
        self.values = defaultdict(float)
        self.nested = 0.

    def wrap(self, obj, name, stage):
        original = getattr(obj, name)

        def measured(*args, **kwargs):
            before = self.nested
            start = self.clock()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = self.clock() - start
                self.values[stage] += elapsed - (self.nested - before)
                self.nested = before + elapsed

        self.enter_context(patch.object(obj, name, measured))


def stats(values):
    if not len(values):
        return None
    return dict(mean=round(float(np.mean(values)), 4), p95=round(float(np.percentile(values, 95)), 4))


def summarize(rows):
    if not rows:
        return None
    intervals = np.diff([r["shown"] for r in rows])
    late = intervals > 25
    keys = sorted(set().union(*(r.keys() for r in rows)) - {"ticks", "shown", "progress"})
    return dict(frames=len(rows), ticks=sum(r["ticks"] for r in rows), intervals=len(intervals),
                interval_median=round(float(np.median(intervals)), 4) if len(intervals) else None,
                interval=stats(intervals), late_pct=float(late.mean()*100) if len(intervals) else None,
                with_tick=stats([r["work"] for r in rows if r["ticks"]]),
                without_tick=stats([r["work"] for r in rows if not r["ticks"]]),
                stages={k: stats([r.get(k, 0.) for r in rows]) for k in keys},
                late_stages={k: stats([r.get(k, 0.) for r, bad in zip(rows[1:], late) if bad])
                             for k in keys})
