"""Boundary and rainfall forcing helpers."""

from __future__ import annotations

import math


def half_sine(peak: float,
              period: float,
              base: float = 0.0,
              start: float = 0.0):
    """Return f(t) rising from ``base`` to ``base + peak`` and back over ``period`` seconds.

    f(t) = base + peak * 0.5 * (1 - cos(2 pi (t - start) / period)) for
    start < t < start + period, else base. This is the storm-surge shape of the
    user's former ``runANUGA.py`` scripts, written in an equivalent closed form.
    """
    def f(t):
        tau = t - start
        if 0.0 < tau < period:
            return base + peak * 0.5 * (1.0 - math.cos(2.0 * math.pi * tau / period))
        return base
    return f


def surge_boundary(domain,
                   peak: float,
                   period: float,
                   base: float = 0.0,
                   start: float = 0.0):
    """``anuga.Time_boundary`` with a half-sine stage and zero momentum."""
    import anuga

    f = half_sine(peak, period, base, start)
    return anuga.Time_boundary(domain=domain, function=lambda t: [f(t), 0.0, 0.0])


def add_rainfall(domain,
                 rate_mm_h,
                 polygon: list | None = None):
    """Rainfall in mm/h (a number or a function of t) via ``anuga.Rate_operator.rainfall``."""
    import anuga

    return anuga.Rate_operator.rainfall(domain, rate=rate_mm_h, polygon=polygon)
