"""Spacecraft translation, validated against analytic two-body and rocket solutions."""
import math

import numpy as np
import pytest

from orbital.constants import DAY, G0
from orbital.physics import kepler
from orbital.physics.atmosphere import density
from orbital.physics.ephemeris import Ephemeris
from orbital.physics.propagator import T1, Field, Trajectory

from conftest import lone_body

MU = 3.986004418e14


def single(**kw):
    return Field(Ephemeris(lone_body(**kw), step=3600.0))


def orbit(field, a=7e6, e=0.0, i=0.5, nu=0.0, mass=1000.0, ref=0, **kw):
    r, v = kepler.to_state(kepler.Elements(a, e, i, 1.0, 0.5, nu, field.system.gm[ref]))
    return Trajectory(field, 0.0, ref, r, v, mass, **kw)


@pytest.mark.parametrize("e", [0.0, 0.3, 0.9])
def test_two_body_orbit_matches_analytic_solution_after_100_orbits(e):
    f = single(radius=1e3)
    tr = orbit(f, a=2e7, e=e, nu=0.4)
    s0 = tr.state_at(0.0)
    period = kepler.from_state(s0.r, s0.v, MU).period
    tr.advance(100 * period)
    s = tr.state_at(100 * period)
    # Integration error shows up as along-track timing: under 5 ms after 33 days of flight.
    assert np.linalg.norm(s.r - s0.r) / np.linalg.norm(s.v) < 5e-3
    assert abs((s.v @ s.v / 2 - MU / np.linalg.norm(s.r)) / (-MU / 4e7) - 1) < 1e-9


def test_hyperbolic_flyby_turns_by_the_analytic_angle():
    f = single(radius=1e3)
    e, a = 1.5, -1e7
    lim = math.acos(-1 / e) * 0.98
    tr = orbit(f, a=a, e=e, nu=-lim)
    s0 = tr.state_at(0.0)
    tof = kepler.from_state(s0.r, s0.v, MU).time_to_nu(lim)
    tr.advance(tof)
    s1 = tr.state_at(tof)
    want = kepler.to_state(kepler.Elements(a, e, 0.5, 1.0, 0.5, lim, MU))
    assert np.linalg.norm(s1.r - want[0]) < 1.0
    assert np.linalg.norm(s1.v) == pytest.approx(np.linalg.norm(s0.v), rel=1e-11)


def test_escape_velocity_separates_bound_from_unbound():
    f = single()
    r = 7e6
    for factor, bound in ((0.999, True), (1.001, False)):
        v = kepler.escape_velocity(MU, r) * factor
        tr = Trajectory(f, 0.0, 0, np.array([r, 0, 0.0]), np.array([0, v, 0.0]), 1.0)
        tr.advance(30 * DAY)
        s = tr.state_at(30 * DAY)
        assert (s.v @ s.v / 2 - MU / np.linalg.norm(s.r) < 0) == bound


def test_j2_precesses_a_sun_synchronous_orbit_by_one_turn_per_year():
    f = single(j2=1.08262668e-3, radius=6.3781366e6)
    a, i = 7.078e6, math.radians(98.19)
    tr = orbit(f, a=a, i=i)
    tr.advance(10 * DAY)
    s = tr.state_at(10 * DAY)
    raan = kepler.from_state(s.r, s.v, MU).raan
    rate = math.degrees(raan - 1.0) / 10
    n = math.sqrt(MU / a ** 3)
    theory = math.degrees(-1.5 * n * 1.08262668e-3 * (6.3781366e6 / a) ** 2 * math.cos(i)) * DAY
    assert rate == pytest.approx(theory, rel=5e-3)
    assert rate == pytest.approx(0.9856, abs=0.01)


# --- time warp -----------------------------------------------------------
def test_result_is_bit_identical_however_time_is_sliced(solar_eph):
    """Time warp only changes how often the simulation is asked to advance."""
    f = Field(solar_eph)
    earth = solar_eph.system.index("Earth")
    end = 2 * DAY
    results = []
    for dt in (end, 3600.0, 61.7):
        tr = orbit(f, a=6.8e6, e=0.01, ref=earth, cd_area=10.0)
        t = 0.0
        while t < end:
            t = min(t + dt, end)
            tr.advance(t)
            tr.state_at(t)  # what the renderer does every frame
        results.append(np.concatenate([tr.state_at(end).r, tr.state_at(end).v]))
    assert np.array_equal(results[0], results[1])
    assert np.array_equal(results[0], results[2])


def test_reading_a_state_does_not_change_the_trajectory():
    f = single()
    a, b = orbit(f), orbit(f)
    for t in np.linspace(0, a.S[T1], 20):
        a.state_at(t)
    a.advance(9000.0), b.advance(9000.0)
    assert np.array_equal(a.state_at(9000.0).r, b.state_at(9000.0).r)


def test_switching_reference_body_does_not_disturb_the_path(solar_eph):
    """Leave Earth on a hyperbola: coordinates re-centre on the Sun, the physics must not notice."""
    f = Field(solar_eph)
    s = solar_eph.system
    earth, sun = s.index("Earth"), s.index("Sun")
    r = np.array([7e6, 0, 0.0])
    v = np.array([0, 12500.0, 0])
    end = 5 * DAY
    a = Trajectory(f, 0.0, earth, r, v, 1.0)
    p, vel = solar_eph.states(0.0)
    b = Trajectory(f, 0.0, sun, r + p[earth] - p[sun], v + vel[earth] - vel[sun], 1.0, fixed_ref=True)
    a.advance(end), b.advance(end)
    assert a.state_at(end).ref == sun
    assert np.linalg.norm(a.barycentric(end)[0] - b.barycentric(end)[0]) < 50.0  # b has coarser rounding


# --- thrust --------------------------------------------------------------
def test_constant_thrust_matches_the_rocket_equation():
    f = single(gm=1.0, radius=1.0)  # negligible gravity
    isp, thrust, m0 = 320.0, 5000.0, 2000.0
    ve = isp * G0
    mdot = thrust / ve
    burn = 200.0
    tr = Trajectory(f, 0.0, 0, np.array([1e9, 0, 0.0]), np.zeros(3), m0, thrust=np.array([thrust, 0, 0]), mdot=mdot)
    tr.advance(burn)
    s = tr.state_at(burn)
    m1 = m0 - mdot * burn
    assert s.mass == pytest.approx(m1, rel=1e-13)
    assert s.v[0] == pytest.approx(ve * math.log(m0 / m1), rel=1e-10)
    x = ve * burn - ve * (m1 / mdot) * math.log(m0 / m1)
    assert s.r[0] - 1e9 == pytest.approx(x, abs=1e-5)


# --- collisions and atmosphere --------------------------------------------
def test_vertical_drop_hits_the_surface_at_the_analytic_time():
    f = single(radius=6.4e6)
    r0 = 8e6
    tr = Trajectory(f, 0.0, 0, np.array([r0, 0, 0.0]), np.zeros(3), 1.0)
    tr.advance(1e5)
    x = 6.4e6 / r0
    t = math.sqrt(r0 ** 3 / (2 * MU)) * (math.acos(math.sqrt(x)) + math.sqrt(x * (1 - x)))
    assert tr.impact_body == 0
    assert tr.t_impact == pytest.approx(t, abs=1e-2)
    assert np.linalg.norm(tr.state_at(1e5).r) == pytest.approx(6.4e6, abs=1.0)


def test_grazing_orbit_does_not_report_an_impact():
    f = single(radius=6.4e6)
    tr = orbit(f, a=8e6, e=1 - 6.401e6 / 8e6)
    tr.advance(3e4)
    assert tr.impact_body is None


def test_fast_interplanetary_ship_cannot_step_over_a_planet(solar_eph):
    """Aim straight at Mars from a million km at 20 km/s: it must hit."""
    f = Field(solar_eph)
    m = solar_eph.system.index("Mars")
    p, v = solar_eph.states(0.0)
    d = np.array([1.0, 0.3, 0.2])
    d /= np.linalg.norm(d)
    tr = Trajectory(f, 0.0, 0, p[m] + 1e9 * d - p[0], v[m] - 2e4 * d - v[0], 1.0)
    tr.advance(10 * DAY)
    assert tr.impact_body == m


def test_density_table_matches_reference_values():
    f = single()
    earth = Field(Ephemeris(lone_body(), step=3600.0), atmospheres={"Primary": "Earth"})
    assert density(earth.env, 0, 0.0) == pytest.approx(1.225)
    assert density(earth.env, 0, 400e3) == pytest.approx(3.725e-12, rel=1e-6)
    assert density(earth.env, 0, 2e6) == 0.0
    assert density(f.env, 0, 0.0) == 0.0


def test_drag_lowers_a_circular_orbit_at_the_theoretical_rate():
    f = Field(Ephemeris(lone_body(), step=3600.0), atmospheres={"Primary": "Earth"})
    a = 6.378e6 + 300e3
    cda, m = 20.0, 1000.0
    tr = orbit(f, a=a, mass=m, cd_area=cda)
    period = 2 * math.pi * math.sqrt(a ** 3 / MU)
    tr.advance(period)
    s = tr.state_at(period)
    drop = a - kepler.from_state(s.r, s.v, MU).a
    assert drop == pytest.approx(2 * math.pi * cda / m * 2.418e-11 * a ** 2, rel=0.02)


# --- celestial mechanics -----------------------------------------------------
def test_gravity_assist_changes_heliocentric_but_not_planet_relative_speed(solar_eph):
    f = Field(solar_eph)
    s = solar_eph.system
    j, sun = s.index("Jupiter"), s.index("Sun")
    p, v = solar_eph.states(0.0)
    # Pass well behind Jupiter, far from the Galilean moons' plane effects.
    along = (v[j] - v[sun]) / np.linalg.norm(v[j] - v[sun])
    out = (p[j] - p[sun]) / np.linalg.norm(p[j] - p[sun])
    r0 = -3e10 * out - 4e9 * along
    tr = Trajectory(f, 0.0, sun, p[j] + r0 - p[sun], v[j] + 9000.0 * out - v[sun], 1.0)

    def speeds(t):
        x, vel = tr.barycentric(t)
        bp, bv = solar_eph.states(t)
        rel = np.linalg.norm(vel - bv[j])
        # remove Jupiter's potential to compare speeds "at infinity"
        return math.sqrt(rel ** 2 - 2 * s.gm[j] / np.linalg.norm(x - bp[j])), np.linalg.norm(vel - bv[sun])

    before = speeds(0.0)
    end = 77 * DAY
    tr.advance(end)
    after = speeds(end)
    assert after[0] == pytest.approx(before[0], rel=0.02)  # solar tide accounts for the remainder
    assert after[1] - before[1] > 3000.0
