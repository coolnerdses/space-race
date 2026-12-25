import math

import numpy as np
import pytest

from orbital.physics import kepler

MU = 3.986004418e14


def test_elements_round_trip_through_state_vector():
    el = kepler.Elements(a=2.4e7, e=0.3, i=0.9, raan=2.1, argp=4.0, nu=5.5, mu=MU)
    r, v = kepler.to_state(el)
    out = kepler.from_state(r, v, MU)
    for k in ("a", "e", "i", "raan", "argp", "nu"):
        assert getattr(out, k) == pytest.approx(getattr(el, k), rel=1e-11), k


def test_hyperbolic_round_trip():
    el = kepler.Elements(a=-1.5e7, e=1.8, i=2.0, raan=1.0, argp=0.5, nu=0.7, mu=MU)
    out = kepler.from_state(*kepler.to_state(el), MU)
    assert (out.a, out.e, out.nu) == pytest.approx((el.a, el.e, el.nu), rel=1e-11)
    assert math.isinf(out.apoapsis) and math.isinf(out.period)


@pytest.mark.parametrize("e,i", [(0.0, 0.0), (0.0, 1.0), (0.2, 0.0)])
def test_degenerate_orbits_still_reproduce_the_state(e, i):
    r, v = kepler.to_state(kepler.Elements(a=7e6, e=e, i=i, raan=0.0, argp=0.0, nu=1.0, mu=MU))
    r2, v2 = kepler.to_state(kepler.from_state(r, v, MU))
    assert np.allclose(r, r2, atol=1e-3) and np.allclose(v, v2, atol=1e-6)


def test_geostationary_radius_has_one_sidereal_day_period():
    el = kepler.Elements(a=42164171.0, e=0, i=0, raan=0, argp=0, nu=0, mu=MU)
    assert el.period == pytest.approx(86164.09, abs=0.1)


def test_circular_and_escape_velocity():
    assert kepler.circular_velocity(MU, 6.778e6) == pytest.approx(7668.6, abs=0.1)
    assert kepler.escape_velocity(MU, 6.378137e6) == pytest.approx(11179.9, abs=0.2)


def test_hohmann_leo_to_geo_textbook_case():
    # Curtis / Vallado style LEO (6678 km) to GEO (42164 km): 2.4257 + 1.4668 km/s
    dv1, dv2, tof = kepler.hohmann(MU, 6.678e6, 42.164e6)
    assert dv1 == pytest.approx(2425.7, abs=1)
    assert dv2 == pytest.approx(1466.8, abs=1)
    assert tof == pytest.approx(math.pi * math.sqrt(((6.678e6 + 42.164e6) / 2) ** 3 / MU))


def test_kepler_equation_solver_over_all_eccentricities():
    M = np.linspace(-3.1, 3.1, 101)
    for e in (0.0, 0.3, 0.9, 0.97):
        E = kepler.solve_kepler(M, np.full_like(M, e))
        assert np.allclose(E - e * np.sin(E), M, atol=1e-12)


def test_time_to_apsides_and_anomaly():
    el = kepler.Elements(a=8e6, e=0.1, i=0.1, raan=0, argp=0, nu=0.0, mu=MU)
    assert el.time_to_nu(math.pi) == pytest.approx(el.period / 2)
    assert el.time_to_nu(0.0) == pytest.approx(0.0, abs=1e-6)


def test_orbit_points_pass_through_current_position_and_lie_on_the_conic():
    el = kepler.Elements(a=2e7, e=0.4, i=0.5, raan=1, argp=2, nu=1.2, mu=MU)
    r, _ = kepler.to_state(el)
    pts = kepler.orbit_points(el, 201)
    assert np.min(np.linalg.norm(pts - r, axis=1)) < 1e-3
    d = np.linalg.norm(pts, axis=1)
    assert d.min() >= el.periapsis - 1e-3 and d.max() <= el.apoapsis + 1e-3
