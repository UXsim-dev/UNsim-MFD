"""Negative power model of del Castillo (2012), a continuously differentiable speed-density relation."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scenarios import hybrid, two_areas
from unsim_mfd import negative_power_fd, triangular_fd
from unsim_mfd.area_diff import area_speed, simulate_duo, total_travel_time, world_hybrid_to_jax

U, W_BACK, KAPPA = 10.0, 5.0, 0.2


def smooth(scenario, gamma=4.0):
    """The scenario with the negative power model in all areas."""
    W = scenario(limit_inflow=True)
    for area in W.AREAS:
        area.V = negative_power_fd(U, W_BACK, KAPPA, gamma)
    return W


def relation(gamma):
    """The JAX version as a function of an array of densities."""
    s = SimpleNamespace(lane_length=1.0, u=U, C=1e10, w=W_BACK, kappa=KAPPA, gamma=gamma)
    return lambda rho: area_speed(s, rho)


@pytest.mark.parametrize("gamma", [1.5, 4.0, 20.0])
def test_relation(gamma):
    V = negative_power_fd(U, W_BACK, KAPPA, gamma)
    rho = np.linspace(0, KAPPA, 100001)
    v = np.array([V(r) for r in rho])
    assert V(0) == U and V(KAPPA) == V(0.3) == 0
    assert (np.diff(v) <= 1e-12).all()
    a = gamma / (gamma + 1)
    assert (rho * v).max() == pytest.approx(KAPPA * (U ** -a + W_BACK ** -a) ** (-1 / a), rel=1e-6)
    assert (v[-1] - v[-2]) / (rho[-1] - rho[-2]) == pytest.approx(-W_BACK / KAPPA, rel=0.01)
    np.testing.assert_allclose(relation(gamma)(jnp.array(rho, "float32")), v, atol=1e-3)


def test_limit_is_triangular():
    V, V_limit = negative_power_fd(U, W_BACK, KAPPA, 1000.0), triangular_fd(U, W_BACK, KAPPA)
    for rho in np.linspace(0, 0.25, 101):
        assert V(rho) == pytest.approx(V_limit(rho), abs=0.01)


def test_continuously_differentiable():
    """The largest jump of the derivative between grid points vanishes with the grid size; that of the triangular relation does not."""
    def jump(gamma, n):
        rho = jnp.linspace(0.0, 0.99 * KAPPA, n)
        slope = jax.grad(lambda x: relation(gamma)(x).sum())(rho)
        assert jnp.isfinite(slope).all()
        return float(jnp.abs(jnp.diff(slope)).max())
    assert jump(4.0, 4001) < 0.15 * jump(4.0, 401)
    assert jump(0.0, 4001) > 0.9 * jump(0.0, 401)


def test_errors():
    with pytest.raises(ValueError, match="larger than 1"):
        negative_power_fd(U, W_BACK, KAPPA, 1.0)


@pytest.mark.parametrize("scenario", [hybrid, two_areas])
def test_jax_same_as_python(scenario):
    W = smooth(scenario)
    W.exec_simulation()
    assert min(W.AREAS[0].speed) < 7  # congested
    params, config, areas = world_hybrid_to_jax(smooth(scenario))
    state = simulate_duo(params, config, extension=areas)
    for i, area in enumerate(W.AREAS):
        np.testing.assert_allclose(state.ext.occupancy[i], area.occupancy, atol=0.1)
        np.testing.assert_allclose(state.ext.speed[i], area.speed, atol=0.01)


@pytest.mark.parametrize("scenario", [hybrid, two_areas])
def test_gradient(scenario):
    params, config, areas = world_hybrid_to_jax(smooth(scenario))
    rng = np.random.default_rng(0)
    x = {k: getattr(areas, k) for k in ("lane_length", "u", "w", "kappa", "gamma")}
    x = {k: v * (1 + 5e-3 * jnp.array(rng.random(v.shape), "float32")) for k, v in x.items()}

    def loss(x):
        return total_travel_time(simulate_duo(params, config, extension=areas._replace(**x)), config)

    grad = jax.jit(jax.grad(loss))(x)
    value = jax.jit(loss)
    for k in x:
        assert np.isfinite(grad[k]).all()
        d = jnp.array(rng.random(x[k].shape), "float32") * x[k]
        h = 1.5e-2  # With smaller steps, float32 rounding errors dominate the difference on some JAX versions
        fd = (float(value({**x, k: x[k] + h * d})) - float(value({**x, k: x[k] - h * d}))) / (2 * h)
        assert float(jnp.sum(grad[k] * d)) == pytest.approx(fd, rel=0.03, abs=3e-4 * float(value(x))), k
