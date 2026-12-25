"""JAX version of the areas, connected to the extension point of ``simulate_duo`` with ``step``, ``route`` and ``advance``.

Usage
-----
>>> params, config, areas = world_hybrid_to_jax(W)
>>> state = simulate_duo(params, config, extension=areas)
>>> state.ext.occupancy, state.ext.speed  # (n_areas, tsize)
>>> total_travel_time(state, config)
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._unsim import unsim_diff
from ._unsim.unsim_diff import LinkOverride, _nonneg, _tie_min, bellman_ford_all_dests, simulate_duo, trip_completed, world_to_jax
from .area import MIN_OUTFLOW, MIN_SPEED, MIN_WIDTH

# Exit queues below this number of vehicles are rounding errors of the cumulative counts
QUEUE_TOL = 1e-2


def total_travel_time(state, config):
    """Total travel time (s), see ``unsim_diff.total_travel_time``.

    The end links of the areas do not hold the vehicles in the areas, which are taken from the state of the areas.
    """
    if not isinstance(state.ext, AreaState):
        return unsim_diff.total_travel_time(state, config)
    ids = jnp.array(config.ext_link_ids)
    others = state._replace(cum_arrival=state.cum_arrival.at[ids].set(0.0), cum_departure=state.cum_departure.at[ids].set(0.0))
    return unsim_diff.total_travel_time(others, config) + jnp.sum(state.ext.vehicles) * config.deltat


def area_speed(s, n):
    """Speed of each area of the extension s for the occupancy n: ``negative_power_fd`` if gamma > 0, else V(rho) = min{u, C/rho, w (kappa/rho - 1)}."""
    # The bounds that the extrapolated occupancy really reaches cut the derivative (_nonneg would let it pass)
    rho = jnp.maximum(n / s.lane_length, 1e-9)
    v = _tie_min(_tie_min(s.u, s.C / rho), s.w * (s.kappa / rho - 1))
    v = jnp.where(v > 0, v, 0.0)
    # u (1 + r^gamma)^(-1/gamma) with r = u rho / (w (kappa - rho)), in logarithms because the power overflows in float32
    smooth, gap = s.gamma > 0, s.kappa - rho
    gamma = jnp.where(smooth, s.gamma, 1.0)
    log_r = jnp.log(s.u * rho / (s.w * jnp.where(gap > 0, gap, 1.0)))
    return jnp.where(smooth, jnp.where(gap > 0, s.u * jnp.exp(-jax.nn.softplus(gamma * log_r) / gamma), 0.0), v)


def entry_factor(s, n):
    """Factor of the entry capacities of each area of the extension s for the occupancy n, see ``Area.entry_factor``."""
    gamma = jnp.where(s.gamma > 0, s.gamma, 2.0)  # any value for the areas without gamma, which do not use the factor
    a = gamma / (gamma + 1)
    critical = s.kappa * s.w ** a / (s.u ** a + s.w ** a) * s.lane_length
    congested = n > critical
    n = jnp.where(congested, n, critical)
    return jnp.where(congested, n * area_speed(s, n) / (critical * area_speed(s, critical)), 1.0)


@jax.tree_util.register_static
class Topology:
    """Constant arrays and sizes of the areas and the routing graph.

    The extension links are the entry links of all areas followed by the exit links of all areas.
    The routing graph has the other links followed by the entry-exit pairs.
    """

    def __init__(s, W, config):
        entries = [l for area in W.AREAS for l in area.entry_links]
        exits = [l for area in W.AREAS for l in area.exit_links]
        s.entry_ids = np.array([l.id for l in entries])
        s.exit_ids = np.array([l.id for l in exits])
        s.ext_ids = tuple(int(i) for i in np.concatenate([s.entry_ids, s.exit_ids]))
        s.entry_area = np.array([W.AREAS.index(l.area) for l in entries])
        s.exit_area = np.array([W.AREAS.index(l.area) for l in exits])
        s.queue_inside = np.array([l.node.name in l.area.queue_inside for l in exits])
        s.pair_entry = np.array([entries.index(area.entry_links[i]) for area in W.AREAS for i, _ in area.pairs])
        s.pair_exit = np.array([exits.index(area.exit_links[j]) for area in W.AREAS for _, j in area.pairs])
        s.pair_area = s.entry_area[s.pair_entry]
        s.entry_length = np.array([l.length for l in entries])

        dt = config.deltat
        s.bins_per_step = max(area.bins_per_step for area in W.AREAS)
        s.bin_width = np.array([area.V(0.0) * dt / s.bins_per_step for area in W.AREAS])
        # The margin of 10% allows changes of the trip distances and the free-flow speed after the conversion
        longest = max(max(area.pairs.values()) / h for area, h in zip(W.AREAS, s.bin_width))
        s.n_bins = int(np.ceil(1.1 * longest)) + 3 * s.bins_per_step

        s.base_ids = np.array([l.id for l in W.LINKS if l.id not in set(s.ext_ids)])
        # Exclude the dummy inside nodes of AreaEndLink, which have no role in routing
        dummy = {l.end_node.id for l in entries} | {l.start_node.id for l in exits}
        real = np.array([n for n in range(config.n_nodes) if n not in dummy], dtype=np.int32)
        to_real = np.full(config.n_nodes, -1, dtype=np.int32)
        to_real[real] = np.arange(len(real), dtype=np.int32)
        s.real_nodes = jnp.array(real)

        starts = to_real[np.concatenate([np.asarray(config.link_start_node)[s.base_ids], [entries[i].node.id for i in s.pair_entry]]).astype(np.int32)]
        ends = to_real[np.concatenate([np.asarray(config.link_end_node)[s.base_ids], [exits[j].node.id for j in s.pair_exit]]).astype(np.int32)]
        n_real = len(real)
        n_out = np.bincount(starts, minlength=n_real)
        max_out = max(int(n_out.max(initial=0)), 1)
        outlinks = np.full((n_real, max_out), -1, dtype=np.int32)
        for n in range(n_real):
            if n_out[n]:
                outlinks[n, :n_out[n]] = np.flatnonzero(starts == n)
        s.graph = config._replace(
            n_nodes=n_real, n_links=len(starts), max_out=max_out,
            dest_node_ids=jnp.array(to_real[np.asarray(config.dest_node_ids)]),
            link_start_node=jnp.array(starts), link_end_node=jnp.array(ends),
            node_outlinks=jnp.array(outlinks), node_n_outlinks=jnp.array(n_out, dtype=jnp.int32))


class AreaState(NamedTuple):
    """State of the areas at the timestep t in the scan carry."""
    bins: jnp.ndarray  # (n_bins, n_exits, n_dests) trips by the cumulative travel distance at which they complete; ring buffer
    z: jnp.ndarray  # (n_areas,) cumulative travel distance in bins
    z_next: jnp.ndarray  # (n_areas,) z at t + 1; kept so that a timestep starts at exactly the position where the previous one ended
    v: jnp.ndarray  # (n_areas,) speed in the timestep t
    active: jnp.ndarray  # (n_areas,) active trips
    completing: jnp.ndarray  # (n_areas,) trips that complete in the timestep t
    arrived: jnp.ndarray  # (n_exits,) trips completed by t + 1
    departed: jnp.ndarray  # (n_exits,) cumulative departures from the exits
    outflow: jnp.ndarray  # (n_exits,) outflow of the timestep t - 1 (veh/s)
    queue: jnp.ndarray  # (n_exits,) trips that wait at the exits
    n: jnp.ndarray  # (n_areas,) occupancy
    occupancy: jnp.ndarray  # (n_areas, tsize) history of n
    speed: jnp.ndarray  # (n_areas, tsize) history of v
    vehicles: jnp.ndarray  # (n_areas, tsize) history of the active trips plus all exit queues


def _bin_shares(a, b, trip_length, pair_area, width, bins_per_step):
    """Bin indices and fractional shares for trips entering between cumulative distances a and b."""
    spread = jnp.maximum(b - a, MIN_WIDTH)[pair_area]
    # The bin that contains z1 is already partly completed
    low = jnp.maximum(a[pair_area] + trip_length / width[pair_area], jnp.floor(b)[pair_area] + 1)
    k = jnp.floor(low).astype(jnp.int32)[:, None] + jnp.arange(bins_per_step + 3)
    # Share of the trips below each bin edge.
    # A position can be exactly on an edge in float32: jnp.clip would halve the derivative there, and the derivatives of the shares would not sum to zero.
    edge = (jnp.concatenate([k, k[:, -1:] + 1], axis=1) - low[:, None]) / spread[:, None]
    below = jnp.where((edge > 0) & (edge < 1), edge, jnp.where(edge > 0, 1.0, 0.0))
    return k, below[:, 1:] - below[:, :-1]


@functools.partial(jax.custom_jvp, nondiff_argnums=(6,))
def _register_bins(bins, entered, split, a, b, trip_length, T):
    """Add entering trips to the completion-distance bins; the custom JVP avoids saving (n_pairs, bins_per_step + 3, n_dests) on the AD tape."""
    width = jnp.array(T.bin_width, bins.dtype)
    k, share = _bin_shares(a, b, trip_length, T.pair_area, width, T.bins_per_step)
    trips = entered[T.pair_entry] * split
    return bins.at[k % T.n_bins, T.pair_exit[:, None]].add(trips[:, None, :] * share[:, :, None])


@_register_bins.defjvp
def _register_bins_jvp(T, primals, tangents):
    bins, entered, split, a, b, trip_length = primals
    dbins, dentered, dsplit, da, db, dtrip_length = tangents
    out = _register_bins(bins, entered, split, a, b, trip_length, T)
    shape, dtype = bins.shape, bins.dtype

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def delta_tangent(entered, split, a, b, trip_length, dentered, dsplit, da, db, dtrip_length):
        width = jnp.array(T.bin_width, dtype)

        def share_fn(a_, b_, tl_):
            return _bin_shares(a_, b_, tl_, T.pair_area, width, T.bins_per_step)

        (k, share), (_, dshare) = jax.jvp(share_fn, (a, b, trip_length), (da, db, dtrip_length))
        trips = entered[T.pair_entry] * split
        dtrips = dentered[T.pair_entry] * split + entered[T.pair_entry] * dsplit
        dval = dtrips[:, None, :] * share[:, :, None] + trips[:, None, :] * dshare[:, :, None]
        return jnp.zeros(shape, dtype).at[k % T.n_bins, T.pair_exit[:, None]].add(dval)

    return out, dbins + delta_tangent(entered, split, a, b, trip_length, dentered, dsplit, da, db, dtrip_length)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def _segment_softmax(logits, segment_ids, num_segments):
    """Softmax over edges sharing the same start node, without padding to max_out."""
    # Prevent XLA from fusing logits differently into segment_max and exp (at -1e13, 1 ULP is ~1e6 and exp overflows)
    logits = jax.lax.optimization_barrier(logits)
    m = jax.ops.segment_max(logits, segment_ids, num_segments=num_segments)
    w = jnp.exp(jnp.minimum(logits - m[segment_ids], 0.0))
    z = jax.ops.segment_sum(w, segment_ids, num_segments=num_segments)
    return w / z[segment_ids]


@_segment_softmax.defjvp
def _segment_softmax_jvp(segment_ids, num_segments, primals, tangents):
    p = _segment_softmax(primals[0], segment_ids, num_segments)
    dx = tangents[0]
    dot = jax.ops.segment_sum(p * dx, segment_ids, num_segments=num_segments)
    return p, p * (dx - dot[segment_ids])


class AreaExtension(NamedTuple):
    """Areas as a link extension of ``simulate_duo``, see ``Area`` and ``AreaEndLink`` for the model.

    The float fields can be differentiated.
    """
    lane_length: jnp.ndarray  # (n_areas,)
    u: jnp.ndarray  # (n_areas,) speed-density relation, see area_speed
    C: jnp.ndarray
    w: jnp.ndarray
    kappa: jnp.ndarray
    gamma: jnp.ndarray
    trip_length: jnp.ndarray  # (n_pairs,)
    limit_inflow: jnp.ndarray  # (n_areas,) bool
    entry_capacity: jnp.ndarray  # (n_entries,) veh/s; 1e10 for the entries without a capacity
    congested_entry: jnp.ndarray  # (n_areas,) bool
    topology: Topology

    def init(s, config):
        T, dtype = s.topology, config.dtype
        n_areas, n_exits = s.lane_length.shape[0], len(T.exit_ids)
        area, exit, history = jnp.zeros(n_areas, dtype), jnp.zeros(n_exits, dtype), jnp.zeros((n_areas, config.tsize), dtype)
        v = area_speed(s, area)
        return AreaState(bins=jnp.zeros((T.n_bins, n_exits, config.n_dests), dtype), z=area, z_next=v * config.deltat / jnp.array(T.bin_width, dtype), v=v, active=area, completing=area,
                         arrived=exit, departed=exit, outflow=exit, queue=exit, n=area,
                         occupancy=history, speed=history.at[:, 0].set(v), vehicles=history)

    def step(s, state, t_index, cum_arrival, cum_departure, config):
        """Sending and receiving flows and travel times; the state is not changed."""
        T, dt = s.topology, config.deltat
        demand = _nonneg(cum_arrival[T.exit_ids, t_index] - cum_departure[T.exit_ids]) / dt
        n_entries = np.bincount(T.entry_area, minlength=s.lane_length.shape[0])
        space = jnp.maximum(s.lane_length * s.kappa - state.n, 0.0) / n_entries / dt
        supply = jnp.where(s.limit_inflow, space, 1e10)[T.entry_area]
        capacity = s.entry_capacity * jnp.where(s.congested_entry, entry_factor(s, state.n), 1.0)[T.entry_area]
        supply = jnp.where(capacity < supply, capacity, supply)
        slow = jnp.array(T.entry_length, config.dtype) / jnp.maximum(state.v, MIN_SPEED)[T.entry_area]
        wait = jnp.where(state.queue > QUEUE_TOL, state.queue / jnp.maximum(state.outflow, MIN_OUTFLOW), 0.0)
        zero, unlimited = jnp.zeros_like(supply), jnp.full_like(demand, 1e10)
        return state, LinkOverride(demand=jnp.concatenate([zero, demand]), supply=jnp.concatenate([supply, unlimited]),
                                   travel_time=jnp.concatenate([slow, wait]), merge_priority=jnp.concatenate([zero, demand]))

    def route(s, link_tt, toll, config):
        """Route choice on the routing graph, where the cost of a pair is B_ij / v plus the waiting time at the exit."""
        T, G = s.topology, s.topology.graph
        entry, exit = T.entry_ids[T.pair_entry], T.exit_ids[T.pair_exit]
        cost = link_tt + toll
        pair_cost = s.trip_length / jnp.array(T.entry_length, config.dtype)[T.pair_entry] * link_tt[entry] + toll[..., entry] + cost[..., exit]
        edge_cost = jnp.concatenate([cost[..., T.base_ids], pair_cost], axis=-1)
        dists_real, next_real = bellman_ford_all_dests(edge_cost, G)
        if not config.use_logit:
            dists_real = jax.lax.stop_gradient(dists_real)

        if config.use_logit:
            cost_2d = edge_cost[:, None] if edge_cost.ndim == 1 else edge_cost.T
            cost_via = cost_2d + dists_real.T[G.link_end_node]  # (n_edges, n_dests)
            prob = _segment_softmax(-cost_via / config.logit_temperature, G.link_start_node, G.n_nodes)
            is_dest = G.link_start_node[:, None] == G.dest_node_ids[None, :]
            prob = jnp.where(is_dest, 0.0, prob)
        else:
            prob = (next_real.T[G.link_start_node] == jnp.arange(G.n_links, dtype=jnp.int32)[:, None]).astype(config.dtype)

        n_base = len(T.base_ids)
        pair_prob = prob[n_base:]
        link_prob = jnp.zeros((config.n_links, config.n_dests), config.dtype).at[T.base_ids].set(prob[:n_base]).at[entry].add(pair_prob)
        total = link_prob[entry]
        split = jnp.where(total > 1e-12, pair_prob / jnp.where(total > 1e-12, total, 1.0), 0.0)
        next_ids = jnp.full((config.n_dests, config.n_nodes), -1, dtype=jnp.int32).at[:, T.real_nodes].set(next_real)
        return next_ids, link_prob, split

    def advance(s, state, t_index, inflow_d, cum_departure, split, config):
        """Put the trips that entered in the timestep t in the bins, and compute the state at t + 1 and the trips that complete by t + 2.

        These trips are the inflow of the exit links, so that ``cum_arrival[:, t]`` of an exit link counts the trips completed by t + 1, as in ``Area``.
        """
        T, dt = s.topology, config.deltat
        n_entries, n_exits, n_areas = len(T.entry_ids), len(T.exit_ids), s.lane_length.shape[0]
        width = jnp.array(T.bin_width, config.dtype)
        a, b = state.z, state.z_next

        # Trips of each pair, spread over the distance travelled in the timestep
        entered = inflow_d[:n_entries] * dt
        bins = _register_bins(state.bins, entered, split, a, b, s.trip_length, T)

        # State at t + 1
        active = state.active + jax.ops.segment_sum(jnp.sum(entered, axis=1), T.entry_area, n_areas) - state.completing
        departed = cum_departure[n_entries:]
        queue = _nonneg(state.arrived - departed)
        n = _nonneg(active) + jax.ops.segment_sum(jnp.where(T.queue_inside, queue, 0.0), T.exit_area, n_areas)
        v = area_speed(s, 1.5 * n - 0.5 * state.n)

        # Trips that complete between z(t + 1) and z(t + 2)
        c = b + v * dt / width
        k = jnp.floor(b).astype(jnp.int32)[:, None] + jnp.arange(T.bins_per_step + 3)

        def passed(z):
            """Passed part of each bin; the derivative at an edge is that of the next bin, for the end of a timestep and the start of the next one."""
            part = z[:, None] - k
            return jnp.where((part >= 0) & (part < 1), part, jnp.where(part > 0, 1.0, 0.0))

        overlap = passed(c) - passed(b)
        rows = (k % T.n_bins)[T.exit_area], jnp.arange(n_exits)[:, None]
        read = bins[rows]  # (n_exits, bins_per_step + 3, n_dests)
        completed = jnp.sum(read * overlap[T.exit_area][:, :, None], axis=1)
        # Subtracting passed bins avoids the full-bins boolean overwrite mask that scatter-set saves in reverse-mode AD
        bins = bins.at[rows].add(-jnp.where((k + 1 <= c[:, None])[T.exit_area][:, :, None], read, 0.0))
        outflow_d = completed / dt

        new_state = AreaState(
            bins=bins, z=b, z_next=c, v=v, active=active,
            completing=jax.ops.segment_sum(jnp.sum(completed, axis=1), T.exit_area, n_areas),
            arrived=state.arrived + dt * jnp.sum(outflow_d, axis=1),
            departed=departed, outflow=(departed - state.departed) / dt, queue=queue, n=n,
            occupancy=state.occupancy.at[:, t_index + 1].set(n),
            speed=state.speed.at[:, t_index + 1].set(v),
            vehicles=state.vehicles.at[:, t_index + 1].set(active + jax.ops.segment_sum(queue, T.exit_area, n_areas)))
        return new_state, jnp.concatenate([inflow_d[:n_entries], outflow_d])


def world_hybrid_to_jax(W, dtype="float32"):
    """Convert a ``WorldHybrid`` with areas.

    Returns
    -------
    params : Params
    config : NetworkConfig
    areas : AreaExtension
        Pass it to ``simulate_duo`` as ``extension``.
    """
    params, config = world_to_jax(W, dtype=dtype)
    ends = tuple(sorted(l.id for area in W.AREAS for l in area.links))
    # The window covers the lookback of the LTM links only; the end links of the areas do not read the history
    lookback = max(max(l.offset_u, l.offset_w) for l in W.LINKS if l.id not in set(ends))
    config = config._replace(ext_link_ids=ends, window_size=min(int(np.ceil(lookback)) + 2, config.tsize))
    topology = Topology(W, config)

    def array(x):
        return jnp.array(np.array(x, dtype=dtype))

    fd = np.minimum(np.array([area.V.fd for area in W.AREAS]), 1e10).T
    areas = AreaExtension(
        lane_length=array([area.lane_length for area in W.AREAS]),
        u=array(fd[0]), C=array(fd[1]), w=array(fd[2]), kappa=array(fd[3]),
        gamma=array([getattr(area.V, "gamma", 0.0) for area in W.AREAS]),  # 0 for the relations without gamma
        trip_length=array([length for area in W.AREAS for length in area.pairs.values()]),
        limit_inflow=jnp.array([area.limit_inflow for area in W.AREAS]),
        entry_capacity=array([min(area.entry_capacity.get(l.node.name, np.inf), 1e10) for area in W.AREAS for l in area.entry_links]),
        congested_entry=jnp.array([area.congested_entry for area in W.AREAS]),
        topology=topology)
    return params, config._replace(ext_link_ids=topology.ext_ids), areas
