"""JAX version of the areas against the Python version and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scenarios import entry_capacities, hybrid, shared_nodes, two_areas
from unsim_mfd import WorldHybrid, trapezoidal_fd
from unsim_mfd.area_diff import simulate_duo, total_travel_time, world_hybrid_to_jax


@pytest.mark.parametrize("scenario", [hybrid, two_areas, shared_nodes, entry_capacities])
def test_same_as_python(scenario):
    W = scenario(limit_inflow=True)
    W.exec_simulation()
    params, config, areas = world_hybrid_to_jax(scenario(limit_inflow=True))
    ttt = []
    for differentiable in (True, False):
        state = simulate_duo(params, config, differentiable=differentiable, extension=areas)
        # The Python version does not write the last column of the arrivals of the exit links
        np.testing.assert_allclose(state.cum_arrival[:, :-1], [l.cum_arrival[:-1] for l in W.LINKS], atol=0.1)
        np.testing.assert_allclose(state.cum_departure, [l.cum_departure for l in W.LINKS], atol=0.1)
        for i, area in enumerate(W.AREAS):
            np.testing.assert_allclose(state.ext.occupancy[i], area.occupancy, atol=0.1)
            np.testing.assert_allclose(state.ext.speed[i], area.speed, atol=0.01)
        ttt.append(float(total_travel_time(state, config)))
    assert ttt[0] == pytest.approx(ttt[1], rel=1e-5)
    W.analyzer.basic_analysis()
    assert W.analyzer.total_travel_time == pytest.approx(ttt[1], rel=1e-4)


def test_gradient_with_short_trips():
    """Trips that pass through the area at one point: their distance is raised to the lower bound, without which the derivatives of the completed trips are useless."""
    W = WorldHybrid(deltat=10, tmax=4000, print_mode=0, route_choice="duo_logit")
    for name, x in (("up", -1000), ("in", 0), ("out", 0), ("o", 0), ("far", 4000), ("d", 1000)):
        W.addNode(name, x=x, y=0)
    W.addLink("a", "up", "in", length=1000, free_flow_speed=20)
    W.addLink("b", "out", "d", length=1000, free_flow_speed=20)
    area = W.addArea("city", 5000, trapezoidal_fd(10, 0.6, 5, 0.2), min_trip_length=100.1)  # the CFL condition only
    area.connect(["in", "o"], ["out", "far"])
    assert min(area.pairs.values()) == pytest.approx(125, rel=0.002)
    for start, flow in ((0, 0.2), (700, 0.5), (1400, 0.3)):
        W.adddemand("up", "d", start, start + 700, flow=flow)
        W.adddemand("o", "far", start, start + 700, flow=flow)
    params, config, areas = world_hybrid_to_jax(W)

    def completed(log_u):
        """Sum over the timesteps of the trips that completed their distance"""
        state = simulate_duo(params, config, extension=areas._replace(u=areas.u * jnp.exp(log_u)))
        return state.cum_arrival[areas.topology.exit_ids, :-1].sum()

    # Slightly below V(0), as the lower bound is not raised with u
    _, slope = jax.jvp(completed, (-0.03,), (1.0,))
    assert float(slope) == pytest.approx(float(completed(-0.01) - completed(-0.05)) / 0.04, rel=0.02)


@pytest.mark.parametrize("congested_entry", [False, True])
def test_gradient_entry_capacity(congested_entry):
    """Mean derivative over a range against the difference between its ends.

    The capacities bind and stop binding in single timesteps, so the total travel time has many small kinks, and the derivative at one point differs from the slope around it by a few percent.
    """
    params, config, areas = world_hybrid_to_jax(entry_capacities(congested_entry=congested_entry))
    params = params._replace(q_star=1.003 * params.q_star)
    points = 0.02 * (jnp.arange(32) + 0.5) / 32
    for key in ("lane_length", "w", "kappa", "gamma", "entry_capacity"):
        def loss(e):
            return total_travel_time(simulate_duo(params, config, extension=areas._replace(**{key: getattr(areas, key) * (1 + e)})), config)

        slopes = jax.jit(jax.vmap(jax.grad(loss)))(points)
        assert float(slopes.mean()) == pytest.approx((float(loss(0.02)) - float(loss(0.0))) / 0.02, rel=0.02), key


@pytest.mark.parametrize("scenario", [hybrid, two_areas, shared_nodes])
def test_gradient(scenario):
    """Derivatives along random directions; the points are shifted from the kinks of the round input values."""
    params, config, areas = world_hybrid_to_jax(scenario(limit_inflow=True))
    rng = np.random.default_rng(0)
    x = {"lane_length": areas.lane_length, "u": areas.u, "C": areas.C, "w": areas.w, "trip_length": areas.trip_length, "q_star": params.q_star}
    x = {k: v * (1 + 5e-3 * jnp.array(rng.random(v.shape), "float32")) for k, v in x.items()}
    x["toll"] = jnp.array(30 * rng.random(params.toll.shape), "float32")
    atol = 2e-3 if scenario is shared_nodes else 3e-4  # rounding errors of the differences

    def loss(x):
        x = dict(x)
        p = params._replace(toll=x.pop("toll"), q_star=x.pop("q_star"))
        return total_travel_time(simulate_duo(p, config, extension=areas._replace(**x)), config)

    grad = jax.jit(jax.grad(loss))(x)
    value = jax.jit(loss)
    for k in x:
        assert np.isfinite(grad[k]).all()
        d = jnp.array(rng.random(x[k].shape), "float32") * (30.0 if k == "toll" else x[k])
        h = 1e-3
        fd = (float(value({**x, k: x[k] + h * d})) - float(value({**x, k: x[k] - h * d}))) / (2 * h)
        assert float(jnp.sum(grad[k] * d)) == pytest.approx(fd, rel=0.03, abs=atol * float(value(x))), k
