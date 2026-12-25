import numpy as np

from orbital.constants import AU
from orbital.universe.smallbodies import AsteroidField


def test_two_body_asteroids_agree_with_the_jpl_state_vectors(solar):
    """Ceres and Eros are in both data sets; the element set is only months old at the epoch."""
    field = AsteroidField(solar.epoch_jd, solar.gm[0])
    pos = field.positions(0.0)
    for name in ("Ceres", "Eros"):
        k = next(i for i, n in enumerate(field.names) if f" {name} " in f" {n} ")
        true = solar.pos0[solar.index(name)] - solar.pos0[0]
        assert np.linalg.norm(pos[k] - true) < 5e-4 * AU


def test_simulated_bodies_can_be_left_out(solar):
    assert not any("Ceres" in n for n in AsteroidField(solar.epoch_jd, solar.gm[0], exclude=["Ceres"]).names)
