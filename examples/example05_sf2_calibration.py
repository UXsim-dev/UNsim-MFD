"""Calibration of the MFD of the bathtub of sf2 by automatic differentiation and Adam, with which the MFD of example04_sf2_bathtub.py was found.

The result can differ a little from run to run on a GPU, as rounding errors grow along the iterations.

The parameters (u, w, kappa, gamma) of the negative power model minimize the mean of two terms against the LTM version (example03_sf2_ltm.py):
    the mean of the squared relative errors of the total travel time (TTT) and the total travel distance (TTD) of the whole network, of the central streets (the bathtub) and of the freeways
    the mean over the central streets and the freeways of sum (n - n*)^2 / sum n*^2, with n and n* the mean vehicles by 5 min in the two versions
The detour of the trips in the bathtub is measured in the LTM version and not calibrated.
"""
import sys, os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
from unsim_mfd import negative_power_fd
from unsim_mfd.area_diff import simulate_duo, total_travel_time, world_hybrid_to_jax, world_to_jax

START = (12.5, 2.3, 0.14, 4.0)  # u (m/s), w (m/s), kappa (veh/m), gamma; read from the flow-density states of the streets in the LTM version
STEPS, LEARNING_RATE, HALF_LIFE = 250, 0.02, 80


def load(file):
    """The world of an example, before its simulation"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file)
    g = {"__file__": path}
    exec(open(path).read().split("W.exec_simulation()")[0], g)
    return g["W"]


def by_5_min(n):
    return n.reshape(-1, 15).mean(axis=1)


def on_links(W, names, state, config):
    """Vehicles by timestep and TTD (veh-m) of links"""
    links = [W.get_link(n) for n in names]
    ids = np.array([l.id for l in links])
    return jnp.sum((state.cum_arrival - state.cum_departure)[ids, :config.tsize], axis=0), jnp.sum(state.cum_departure[ids, -1] * np.array([l.length for l in links]))


def quantities(ttt, streets, ttd, ttd_streets, freeways, ttd_freeways, dt):
    """(TTT (veh-h) and TTD (veh-km) of the network, the streets and the freeways; vehicles by 5 min on the streets and the freeways)"""
    return jnp.array([ttt / 3600, streets.sum() * dt / 3600, freeways.sum() * dt / 3600, ttd / 1000, ttd_streets / 1000, ttd_freeways / 1000]), jnp.stack([by_5_min(streets), by_5_min(freeways)])


# Targets: the LTM version
ltm, tub = load("example03_sf2_ltm.py"), load("example04_sf2_bathtub.py")
freeways = [l.name for l in ltm.LINKS if l.name.startswith("f")]
streets = [l.name for l in ltm.LINKS if l.name not in tub.LINKS_NAME_DICT]
params, config = world_to_jax(ltm)
state = simulate_duo(params, config, differentiable=False)
(n_s, d_s), (n_f, d_f) = on_links(ltm, streets, state, config), on_links(ltm, freeways, state, config)
target, target_series = quantities(total_travel_time(state, config), n_s, jnp.sum(state.cum_departure[:, -1] * config.link_lengths), d_s, n_f, d_f, config.deltat)

# Bathtub version. The distance bins are sized for the free-flow speed at the conversion, and work up to 1.5 times of it
tub.AREAS[0].V = negative_power_fd(*START)
params, config, areas = world_hybrid_to_jax(tub)


def simulate(mfd):
    u, w, kappa, gamma = mfd
    state = simulate_duo(params, config, extension=areas._replace(u=u[None], w=w[None], kappa=kappa[None], gamma=gamma[None]))
    exits, T, dt = areas.topology.exit_ids, config.tsize, config.deltat
    # The vehicles that wait at the exits do not travel. Trips completed by t are in the column t - 1 of the arrivals of the exit links
    queue = jnp.sum(state.cum_arrival[exits, :T - 1] - state.cum_departure[exits, 1:T], axis=0)
    inside = jnp.sum(state.ext.vehicles[0].at[1:].add(-queue) * state.ext.speed[0]) * dt
    outside = jnp.sum((state.cum_departure[:, -1] * config.link_lengths).at[jnp.array(config.ext_link_ids)].set(0.0))
    n_f, d_f = on_links(tub, freeways, state, config)
    return quantities(total_travel_time(state, config), state.ext.vehicles[0], outside + inside, inside, n_f, d_f, dt)


def to_mfd(theta):
    """The variables are log(u), log(w), log(kappa) and log(gamma - 1)"""
    return jnp.concatenate([jnp.exp(theta[:3]), 1 + jnp.exp(theta[3:])])


@jax.jit
@jax.value_and_grad
def loss_and_gradient(theta):
    totals, series = simulate(to_mfd(theta))
    misfit = jnp.sum((series - target_series) ** 2, axis=1) / jnp.sum(target_series ** 2, axis=1)
    return (jnp.mean((totals / target - 1) ** 2) + jnp.mean(misfit)) / 2


theta = jnp.array([*np.log(START[:3]), np.log(START[3] - 1)], "float32")
u_max = np.log(1.3 * START[0])
m = v = jnp.zeros(4)
best, best_theta = np.inf, theta
for k in range(1, STEPS + 1):
    loss, g = loss_and_gradient(theta)
    if loss < best:
        best, best_theta = float(loss), theta
    if k % 10 == 1:
        print(f"step {k - 1:3d}: loss {float(loss):.5f}, (u, w, kappa, gamma) = {np.round(np.asarray(to_mfd(theta)), 4)}", flush=True)
    m, v = 0.9 * m + 0.1 * g, 0.9 * v + 0.1 * g ** 2
    theta = theta - LEARNING_RATE * 0.5 ** (k / HALF_LIFE) * (m / (1 - 0.9 ** k)) / (jnp.sqrt(v / (1 - 0.9 ** k)) + 1e-12)
    theta = theta.at[0].min(u_max)

mfd = to_mfd(best_theta)
totals, series = simulate(mfd)
print(f"\nBest loss {best:.5f}: u = {mfd[0]:.4f} m/s, w = {mfd[1]:.4f} m/s, kappa = {mfd[2]:.4f} veh/m, gamma = {mfd[3]:.4f}")
for name, x, y in zip(("TTT (veh-h)", "TTT on the core streets (veh-h)", "TTT on the freeways (veh-h)", "TTD (veh-km)", "TTD on the core streets (veh-km)", "TTD on the freeways (veh-km)"), target, totals):
    print(f"    {name:33s} LTM {x:8.0f}, bathtub {y:8.0f} ({100 * (y / x - 1):+.1f}%)")
for name, x, y in zip(("core streets", "freeways"), target_series, series):
    print(f"    vehicles by 5 min on the {name}: correlation {np.corrcoef(x, y)[0, 1]:.3f}")
