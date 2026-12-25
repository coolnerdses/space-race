"""Mass properties, power and rigid-body attitude."""
import math

import numpy as np
import pytest

from orbital.constants import AU, G0
from orbital.physics import attitude as att
from orbital.spacecraft.design import Design, Part, load_designs


def test_mass_properties_follow_the_parallel_axis_theorem():
    a = Part("a", "structure", 100.0, (-5, 0, 0), (1, 1, 1))
    b = Part("b", "structure", 300.0, (3, 0, 0), (1, 1, 1))
    m, com, I = Design("d", "", (a, b)).mass_properties({})
    assert m == 400 and np.allclose(com, [1, 0, 0])
    own = 400 * (1 + 1) / 12
    assert I[0, 0] == pytest.approx(own)
    assert I[1, 1] == pytest.approx(own + 100 * 36 + 300 * 4)


def test_burning_propellant_changes_mass_and_inertia():
    d = load_designs()["Halberd"]
    full, empty = d.mass_properties(d.full_tanks()), d.mass_properties({})
    assert full[0] - empty[0] == pytest.approx(sum(d.full_tanks().values()))
    assert full[2][1, 1] > empty[2][1, 1] > 0


def test_every_preset_is_physically_consistent():
    for d in load_designs().values():
        m, com, I = d.mass_properties(d.full_tanks())
        ev = np.linalg.eigvalsh(I)
        assert ev[0] > 0 and ev[0] + ev[1] >= ev[2] * (1 - 1e-9), d.name  # triangle inequality
        assert abs(com[1]) < 0.05 and abs(com[2]) < 0.05, f"{d.name}: thrust would miss the centre of mass"
        for e in d.engines:
            assert e.isp <= 5000 and e.propellant in d.full_tanks(), d.name


def test_delta_v_is_the_rocket_equation():
    d = load_designs()["Dray"]
    full = d.full_tanks()
    main = d.engines[0].propellant
    m0 = d.mass_properties(full)[0]
    assert d.delta_v(full) == pytest.approx(d.engines[0].isp * G0 * math.log(m0 / (m0 - full[main])))


def test_solar_power_follows_the_inverse_square_law_and_limits_electric_thrust():
    d = load_designs()["Relay-G"]
    assert d.generation(2 * AU) == pytest.approx(d.generation(AU) / 4)
    near, far = d.propulsion(AU), d.propulsion(2 * AU)
    assert near.thrust == pytest.approx(sum(e.thrust for e in d.engines))
    assert far.thrust < 0.5 * near.thrust
    assert far.isp == near.isp
    assert d.propulsion(5 * AU) is None  # not even enough for housekeeping


# --- attitude ----------------------------------------------------------------
INERTIA = np.diag([2000.0, 5000.0, 6000.0])


def slew(target, wheel_t=1.0, wheel_h=1e4, rcs_t=0.0, q0=(1, 0, 0, 0)):
    return att.slew(np.array(q0, float), np.zeros(3), INERTIA, np.array(target, float), wheel_t, wheel_h, rcs_t)


def test_torque_free_tumbling_conserves_energy_and_angular_momentum():
    q, w, h = np.array([1.0, 0, 0, 0]), np.array([0.01, 0.2, 0.001]), np.zeros(3)  # unstable axis
    L0, e0 = att.rotate(q, INERTIA @ w), 0.5 * w @ INERTIA @ w
    for _ in range(20000):
        q, w, h = att.rigid_step(q, w, h, INERTIA, np.linalg.inv(INERTIA), np.zeros(3), np.zeros(3), 0.05)
    assert np.allclose(att.rotate(q, INERTIA @ w), L0, rtol=1e-6)
    assert 0.5 * w @ INERTIA @ w == pytest.approx(e0, rel=1e-6)


def test_slew_points_the_ship_along_the_target():
    d = np.array([-0.3, 0.8, 0.5])
    d /= np.linalg.norm(d)
    res = slew(att.pointing(np.array([1.0, 0, 0, 0]), d))
    assert res.settled
    assert math.acos(min(1.0, att.rotate(res.q, np.array([1.0, 0, 0])) @ d)) < math.radians(0.05)


def test_slew_is_no_faster_than_the_torque_allows():
    target = att.pointing(np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0]))  # 90 deg about Z
    res = slew(target, wheel_t=2.0)
    fastest = 2 * math.sqrt(math.pi / 2 * INERTIA[2, 2] / 2.0)
    assert fastest <= res.duration < 3 * fastest


def test_reaction_wheels_conserve_total_angular_momentum():
    res = slew(att.pointing(np.array([1.0, 0, 0, 0]), np.array([0.2, -0.5, 0.8])))
    assert np.linalg.norm(res.wheel_momentum) < 1e-6 and res.rcs_impulse == 0.0


def test_saturated_wheels_hand_over_to_thrusters_which_use_propellant():
    target = att.pointing(np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0]))
    res = slew(target, wheel_t=5.0, wheel_h=1.0, rcs_t=20.0)
    assert res.settled and res.rcs_impulse > 0
    assert np.all(np.abs(res.wheel_momentum) <= 1.0 + 1e-9)


def test_opposite_direction_slew_is_well_defined():
    res = slew(att.pointing(np.array([1.0, 0, 0, 0]), np.array([-1.0, 0, 0])))
    assert res.settled
    assert att.rotate(res.q, np.array([1.0, 0, 0]))[0] < -0.999999
