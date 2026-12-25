"""Human-readable units. The simulation itself is always SI."""
import math
from datetime import datetime, timedelta

from ..constants import AU, JD_J2000

J2000 = datetime(2000, 1, 1, 12)


def distance(m):
    if m is None or not math.isfinite(m):
        return "--"
    a = abs(m)
    if a < 1e4:
        return f"{m:,.0f} m"
    if a < 1e9:
        return f"{m / 1e3:,.1f} km"
    if a < 0.05 * AU:
        return f"{m / 1e9:,.3f} M km"
    return f"{m / AU:,.4f} AU"


def speed(v):
    return f"{v:,.1f} m/s" if abs(v) < 1e4 else f"{v / 1e3:,.3f} km/s"


def duration(s):
    if s is None or not math.isfinite(s):
        return "--"
    sign, s = ("-" if s < 0 else ""), abs(s)
    if s < 60:
        return f"{sign}{s:.1f} s"
    d, rem = divmod(int(s), 86400)
    h, rem = divmod(rem, 3600)
    clock = f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}"
    return f"{sign}{d:,} d {clock}" if d else sign + clock


def mass(kg):
    return f"{kg:,.1f} kg" if kg < 1e4 else f"{kg / 1e3:,.2f} t" if kg < 1e9 else f"{kg:.4e} kg"


def date(epoch_jd, t):
    try:
        when = J2000 + timedelta(days=epoch_jd - JD_J2000, seconds=t)
        return when.strftime("%Y-%m-%d %H:%M:%S TDB")
    except OverflowError:
        return f"T+{t / 86400:,.0f} d"
