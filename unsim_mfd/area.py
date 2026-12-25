"""Generalized bathtub model (Jin, 2020) for an area, connected to UNsim links at its entry and exit nodes.

Notation follows Jin, W.-L. (2020), Generalized bathtub model of network trip flows, Transportation Research Part B 136, 138-157.

An area is one bathtub.
It has one link per entry node and one per exit node, and the trips between them are in bins of the cumulative travel distance at which they complete.
A trip of the pair (i, j) that enters when the cumulative travel distance is z completes at z + B_ij, so the entry is not needed after the trip is put in its bin.
The number of trips in the bins beyond z(t) + x is K(t, x) of Jin (2020).
The paper has no capacity at the exits: here the trips that completed their distance and cannot pass the exit node yet wait in the exit link.
"""

from math import ceil, hypot

import numpy as np

from ._unsim import Link

MIN_SPEED = 0.01  # m/s; lower bound in the route cost only, same value as in UNsim
MIN_OUTFLOW = 1e-3  # veh/s; lower bound in the route cost only
MIN_WIDTH = 1e-3  # bins; lower bound of the range over which the in-flow of a timestep is spread (needed at zero speed)


def triangular_fd(u, w, kappa):
    """Speed-density relation V(rho) = min{u, w (kappa/rho - 1)}, zero above the jam density kappa."""
    def V(rho):
        return u if rho <= 0 else max(min(u, w * (kappa / rho - 1)), 0.0)
    V.kappa = kappa
    V.fd = (u, float("inf"), w, kappa)  # parameters (u, C, w, kappa) for the JAX version
    return V


def trapezoidal_fd(u, C, w, kappa):
    """Speed-density relation V(rho) = min{u, C/rho, w (kappa/rho - 1)}, zero above the jam density kappa."""
    def V(rho):
        return u if rho <= 0 else max(min(u, C / rho, w * (kappa / rho - 1)), 0.0)
    V.kappa = kappa
    V.fd = (u, C, w, kappa)
    return V


def greenshields_fd(u, kappa):
    """Speed-density relation V(rho) = u (1 - rho/kappa), zero above the jam density kappa."""
    def V(rho):
        return max(u * (1 - rho / kappa), 0.0)
    V.kappa = kappa
    return V


def negative_power_fd(u, w, kappa, gamma):
    """Speed-density relation V(rho) = Q(rho)/rho of the negative power model of del Castillo (2012), zero above the jam density kappa.

    Q(rho) = ((u rho)^-gamma + (w (kappa - rho))^-gamma)^(-1/gamma)

    It is a smooth version of ``triangular_fd``, which is the limit of gamma to infinity.
    V is continuously differentiable up to the jam density, where its slope changes from -w/kappa to 0.
    V(0) = u, the wave speed at the jam density is -w, and the capacity is kappa (u^-a + w^-a)^(-1/a) with a = gamma/(gamma + 1), which is lower than that of ``triangular_fd``.

    del Castillo, J. M. (2012), Three new models for the flow-density relationship: derivation and testing for freeway and urban data, Transportmetrica 8(6), 443-465.

    Parameters
    ----------
    u, w, kappa : float
        Free-flow speed (m/s), backward wave speed (m/s) and jam density (veh/m).
    gamma : float
        Shape parameter, larger than 1. The peak is sharper for larger values.
    """
    if gamma <= 1:
        raise ValueError(f"gamma must be larger than 1, got {gamma}")

    def V(rho):
        if rho <= 0:
            return u
        if rho >= kappa:
            return 0.0
        r = u * rho / (w * (kappa - rho))
        # The two forms are equal; each avoids the overflow of the power in its range
        return u * (1 + r ** gamma) ** (-1 / gamma) if r < 1 else u / r * (1 + r ** -gamma) ** (-1 / gamma)
    V.kappa = kappa
    V.fd = (u, float("inf"), w, kappa)
    V.gamma = gamma
    return V


class Area:
    """Road network treated as a single bathtub.

    A node can be both an entry and an exit, such as an intersection inside the area.
    Vehicles that only pass, start or end at the node do not enter the area.
    Vehicles that leave the area at the node choose their next link like the others, and can enter the area again.

    Parameters
    ----------
    W : WorldHybrid
        The route choice must be DUO, which gives the exit of the trips of each destination, and the node model must be strict FIFO.
        ``deltat`` must be given.
    name : str
    lane_length : float
        Total lane length L of the network (m).
    speed_density : callable
        Speed-density relation V(rho) (m/s) of the per-lane density rho (veh/m).
        Must be non-negative and non-increasing.
    limit_inflow : bool
        If True, the in-flow is limited so that the occupancy does not exceed the jam accumulation L kappa.
        The free space is divided equally among the entries.
        Requires ``speed_density.kappa`` (jam density), which the functions of this module set.
        If False (default), the in-flow is not limited, as in Jin (2020).
    entry_capacity : dict[Node or str, float] or None
        Largest in-flow (veh/s) at each entry node, such as the total capacity of the streets that leave the intersection.
        The in-flow at the other entry nodes is not limited by it.
        If None (default), no entry has a capacity, as in Jin (2020).
    congested_entry : bool
        If True, the entry capacities decrease when the area is congested: they are multiplied by ``entry_factor``, so that queues grow at the entries.
        Requires ``entry_capacity`` and ``negative_power_fd``.
        If False (default), they are constant.
    detour : float
        Ratio of the trip distance to the distance between the coordinates.
    metric : str
        "euclidean" (default) or "manhattan".
    min_trip_length : float
        Lower bound of the trip distances computed from the coordinates (m).
    bins_per_step : int
        Number of distance bins per free-flow travel distance of one timestep.

    Attributes
    ----------
    entry_links, exit_links : list[AreaEndLink]
    links : list[AreaEndLink]
        All of them.
    pairs : dict[(int, int), float]
        Trip distance B_ij of (index in ``entry_links``, index in ``exit_links``).
    split : np.ndarray, (n_pairs, n_dests)
        Share of each exit in the trips of an entry, by destination, set at each route update.
    queue_inside : set[str]
        Names of the exits whose queues occupy the area.
    active_trips : list[float]
        lambda(t) at each timestep.
    occupancy : list[float]
        Number of vehicles that determines the speed at each timestep: lambda(t) plus the queues of the exits in ``queue_inside``.
    speed : list[float]
        Speed v used in each timestep.
    z : list[float]
        Cumulative travel distance z(t) at each timestep.
    """

    def __init__(s, W, name, lane_length, speed_density, limit_inflow=False, entry_capacity=None, congested_entry=False, detour=1.0, metric="euclidean", min_trip_length=0.0, bins_per_step=4):
        if W.ROUTE_CHOICE not in ("duo", "duo_multipoint", "duo_logit"):
            raise ValueError(f"An area requires a DUO route choice, got {W.ROUTE_CHOICE!r}")
        if W.NODE_FIFO != "strict":
            raise ValueError("An area requires node_fifo='strict'")
        if W.DELTAT is None:
            raise ValueError("An area requires deltat of the world, which gives the shortest trip distance")
        if metric not in ("manhattan", "euclidean"):
            raise ValueError(f"metric must be 'manhattan' or 'euclidean', got {metric!r}")
        if limit_inflow and not hasattr(speed_density, "kappa"):
            raise ValueError("limit_inflow=True requires the attribute speed_density.kappa (jam density)")
        if congested_entry and not (entry_capacity and hasattr(speed_density, "gamma")):
            raise ValueError("congested_entry=True requires entry_capacity and negative_power_fd")
        s.entry_capacity = {W.get_node(n).name: capacity for n, capacity in (entry_capacity or {}).items()}
        s.congested_entry = congested_entry
        s.W = W
        s.name = name
        s.lane_length = lane_length
        s.V = speed_density
        s.limit_inflow = limit_inflow
        s.detour = detour
        s.metric = metric
        s.min_trip_length = min_trip_length
        s.bins_per_step = bins_per_step
        s.links = []
        s.entry_links = []
        s.exit_links = []
        s.pairs = {}
        s.split = None
        s.queue_inside = set()
        s.active_trips = []
        s.occupancy = []
        s.speed = []
        s.z = [0.0]

    def entry_factor(s, n):
        """Factor of the entry capacities for the occupancy n if ``congested_entry``: the receiving flow of the flow-density relation over its capacity.

        It is 1 up to the critical density and Q(rho) / max Q beyond it, with Q(rho) = rho V(rho).
        It is continuously differentiable, because the slope of Q is zero at the critical density.
        """
        u, _, w, kappa = s.V.fd
        a = s.V.gamma / (s.V.gamma + 1)
        critical = kappa * w ** a / (u ** a + w ** a)
        rho = max(n / s.lane_length, critical)
        return rho * s.V(rho) / (critical * s.V(critical))

    def trip_length(s, a, b):
        """Trip distance (m) between two nodes from their coordinates."""
        dx = abs(a.x - b.x)
        dy = abs(a.y - b.y)
        d = dx + dy if s.metric == "manhattan" else hypot(dx, dy)
        return max(s.detour * d, s.min_trip_length)

    def connect(s, entries, exits, distances=None, queue_inside=()):
        """Let trips go from every entry node to every other exit node.

        Parameters
        ----------
        entries : list[Node or str]
            Nodes where trips enter the area (origins, downstream ends of off-ramps, intersections).
        exits : list[Node or str]
            Nodes where trips leave the area (destinations, upstream ends of on-ramps, intersections).
        distances : dict[(Node or str, Node or str), float] or None
            Trip distances (m) of (entry, exit) pairs.
            They are used as given, without ``detour`` and ``min_trip_length``.
            The other pairs use the coordinates.
        queue_inside : list[Node or str]
            Exits whose queues occupy the area and reduce its speed.
            The queues of the other exits do not affect the area, as trips that completed their distance are not active trips in Jin (2020).
        """
        entries = [s.W.get_node(n) for n in entries]
        exits = [s.W.get_node(n) for n in exits]
        distances = {(s.W.get_node(a).name, s.W.get_node(b).name): d for (a, b), d in (distances or {}).items()}
        unknown = set(distances) - {(a.name, b.name) for a in entries for b in exits}
        if unknown:
            raise ValueError(f"distances has pairs that are not (entry, exit) of this call: {sorted(unknown)}")
        queue_inside = {s.W.get_node(n).name for n in queue_inside}
        if not queue_inside <= {n.name for n in exits}:
            raise ValueError(f"queue_inside has nodes that are not exits of this call: {sorted(queue_inside - {n.name for n in exits})}")
        s.queue_inside |= queue_inside
        for a in entries:
            for b in exits:
                if a is b:  # trips between the other links of the node do not enter the area
                    continue
                length = distances.get((a.name, b.name), s.trip_length(a, b))
                if length <= 0:
                    raise ValueError(f"Trip distance from '{a.name}' to '{b.name}' in area '{s.name}' is not positive. Set min_trip_length or distances.")
                s._add_pair(a, b, length)

    def _add_pair(s, entry, exit, length):
        """Record the pair and create the links of its ends if they do not exist.

        The length of an end link is the shortest trip distance of its pairs, so that UNsim checks the CFL condition of all pairs.

        Discretization rule: a trip distance is at least the free-flow travel distance of one timestep plus one bin, and shorter ones are raised to it.
        The first trips of a timestep would otherwise complete in the bin that contains z at the end of the timestep, which is already partly completed.
        They would have to move to the next bin, and the total travel time would be a sawtooth function of the parameters, whose derivatives are useless.
        The margin of 0.1% is for the rounding errors of z.
        """
        length = max(length, 1.001 * (1 + 1 / s.bins_per_step) * s.V(0.0) * s.W.DELTAT)
        index = []
        for links, node, is_entry in ((s.entry_links, entry, True), (s.exit_links, exit, False)):
            nodes = [l.node for l in links]
            if node not in nodes:
                links.append(AreaEndLink(s.W, s, node, is_entry, length))
                nodes.append(node)
            i = nodes.index(node)
            links[i].length = min(links[i].length, length)
            index.append(i)
        if tuple(index) in s.pairs:
            raise ValueError(f"The pair '{entry.name}' to '{exit.name}' of area '{s.name}' already exists.")
        s.pairs[tuple(index)] = length

    def _setup(s):
        s.pair_entry, s.pair_exit = np.array(list(s.pairs)).T
        s.pair_length = np.array(list(s.pairs.values()))
        s.bin_width = s.V(0.0) * s.W.DELTAT / s.bins_per_step
        n_bins = ceil((s.V(0.0) * s.W.DELTAT * (s.W.TSIZE + 1) + s.pair_length.max()) / s.bin_width) + s.bins_per_step + 3
        s.bins = np.zeros((len(s.exit_links), len(s.W._destinations), n_bins))
        s._entered = []  # (bins, numbers of trips) of the trips that entered in each timestep, for K

    def _register(s, T):
        """Put the trips that entered in the timestep T in the bins, spread over the distance travelled in the timestep."""
        inflow = np.array([l._ca_d[:, T + 1] - l._ca_d[:, T] for l in s.entry_links])
        z0, z1 = s.z[T] / s.bin_width, s.z[T + 1] / s.bin_width
        width = max(z1 - z0, MIN_WIDTH)
        # The bin that contains z1 is already partly completed
        low = np.maximum(z0 + s.pair_length / s.bin_width, np.floor(z1) + 1)
        k = np.floor(low).astype(int)[:, None] + np.arange(s.bins_per_step + 2)
        share = np.clip((k + 1 - low[:, None]) / width, 0, 1) - np.clip((k - low[:, None]) / width, 0, 1)
        trips = inflow[s.pair_entry] * s.split
        np.add.at(s.bins.transpose(0, 2, 1), (s.pair_exit[:, None], k), trips[:, None, :] * share[:, :, None])
        s._entered.append((k.ravel(), (trips.sum(axis=1)[:, None] * share).ravel()))

    def _completed(s, z0, z1):
        """Trips (n_exits, n_dests) that complete while the cumulative travel distance grows from z0 to z1."""
        z0, z1 = z0 / s.bin_width, z1 / s.bin_width
        k = np.arange(int(z0), min(int(z1) + 1, s.bins.shape[2]))
        return s.bins[:, :, k] @ np.maximum(np.minimum(z1, k + 1) - np.maximum(z0, k), 0)

    def K(s, T, x=0.0):
        """Number of active trips with a remaining distance not smaller than x >= 0 at timestep T: the trips that entered before T in the bins beyond z(T) + x."""
        if T == 0:
            return 0.0
        k, trips = (np.concatenate(a) for a in zip(*s._entered[:T]))
        return float(trips @ np.clip(k + 1 - (s.z[T] + x) / s.bin_width, 0, 1))

    def advance(s, T):
        """Compute lambda, v at timestep T, z at T + 1 and the trips completed by T + 1 if not done yet.

        z(t+dt) = z(t) + V(rho) dt, with rho extrapolated to the middle of the timestep (second order; Jin uses rho(t), first order).
        The column T of the cumulative arrivals of the exit links gets the trips completed by T + 1.
        The sending flow of the timestep T thus includes the trips that complete within it.
        """
        if T < len(s.speed):
            return
        if T == 0:
            s._setup()
        else:
            s._register(T - 1)
        s.active_trips.append(sum(l.cum_arrival[T] for l in s.entry_links) - (sum(l.cum_arrival[T - 1] for l in s.exit_links) if T else 0.0))
        s.occupancy.append(s.active_trips[T] + sum(l.exit_queue(T) for l in s.exit_links if l.node.name in s.queue_inside))
        n = s.occupancy[T]
        if T > 0:
            n = max(1.5 * n - 0.5 * s.occupancy[T - 1], 0.0)
        s.speed.append(s.V(n / s.lane_length))
        s.z.append(s.z[T] + s.speed[T] * s.W.DELTAT)
        for l, trips in zip(s.exit_links, s._completed(s.z[T], s.z[T + 1])):
            l._ca_d[:, T] = (l._ca_d[:, T - 1] if T else 0.0) + trips
            l.cum_arrival[T] = l._ca_d[:, T].sum()

    def __repr__(s):
        return f"<Area '{s.name}'>"


class AreaEndLink(Link):
    """Entry or exit of an ``Area``.

    An entry link goes from the entry node to a node of its own, and vehicles never leave it: ``cum_arrival`` counts the trips that entered the area.
    An exit link goes from a node of its own to the exit node, and holds the trips that completed their distance and wait at the exit.
    The ``cum_arrival[T]`` of an exit link counts the trips completed by T + 1.
    """

    def __init__(s, W, area, node, is_entry, length):
        s.node = node
        s.is_entry = is_entry
        name = f"{area.name}:{'entry' if is_entry else 'exit'}:{node.name}"
        inside = W.addNode(name, x=node.x, y=node.y)
        super().__init__(W, name, *((node, inside) if is_entry else (inside, node)), length, free_flow_speed=area.V(0.0))
        s.area = area
        area.links.append(s)

    def exit_queue(s, T):
        """Number of trips that completed their distance and wait at the exit at timestep T."""
        return max(s.cum_arrival[T - 1] - s.cum_departure[T], 0.0) if T else 0.0

    def compute_demand(s, T):
        s.area.advance(T)
        if s.is_entry:
            return 0.0
        D = max(s.cum_arrival[T] - s.cum_departure[T], 0.0) / s.W.DELTAT
        s.merge_priority = D
        return D

    def compute_supply(s, T):
        """Receiving flow of an entry: unlimited, or limited by the share of the free space of the area if ``area.limit_inflow`` and by the capacity in ``area.entry_capacity``."""
        area = s.area
        if not s.is_entry:
            return s.capacity_in
        area.advance(T)
        supply = area.entry_capacity.get(s.node.name, s.capacity_in)
        if area.congested_entry:
            supply *= area.entry_factor(area.occupancy[T])
        if area.limit_inflow:
            supply = min(supply, max(area.lane_length * area.V.kappa - area.occupancy[T], 0.0) / len(area.entry_links) / s.W.DELTAT)
        return supply

    def instantaneous_travel_time(s, t_seconds, method=None, n_segments=None):
        """Entry: time (s) to travel ``length`` at the current speed. Exit: waiting time (s).

        The route cost of the pair (i, j) is B_ij / length_i times the value of the entry plus the value of the exit.
        """
        T = int(round(t_seconds / s.W.DELTAT))
        s.area.advance(T)
        if s.is_entry:
            return s.length / max(s.area.speed[T], MIN_SPEED)
        queue = s.exit_queue(T)
        if queue <= 1e-6:
            return 0.0
        return queue / max((s.cum_departure[T] - s.cum_departure[T - 1]) / s.W.DELTAT, MIN_OUTFLOW)

    def compute_N(s, t_seconds, x):
        raise NotImplementedError("The end links of an area have no kinematic wave solution. Use Area.K, Area.active_trips and Area.speed.")

    def _compute_state_point(s, t, x):
        s.compute_N(t, x)
