"""Small networks with areas, shared by the tests."""

from unsim_mfd import WorldHybrid, negative_power_fd, trapezoidal_fd, triangular_fd


def hybrid(limit_inflow=False):
    """Two origins, two destinations and a parallel freeway; the queue at the on-ramp occupies the area."""
    W = WorldHybrid(deltat=10, tmax=7200, print_mode=0, route_choice="duo_logit")
    for name, x, y in (("home", 0, 0), ("home2", 2000, 500), ("office", 10000, 0), ("office2", 7000, 700), ("on_start", 500, 800), ("off_end", 9500, 800), ("f1", 800, 1000), ("f2", 9200, 1000)):
        W.addNode(name, x=x, y=y)
    W.addLink("on_ramp", "on_start", "f1", length=400, free_flow_speed=15, capacity=0.4)
    W.addLink("freeway", "f1", "f2", length=8400, free_flow_speed=25, capacity=2.0)
    W.addLink("off_ramp", "f2", "off_end", length=400, free_flow_speed=15)
    city = W.addArea("city", 10000, trapezoidal_fd(10, 0.6, 5, 0.2), limit_inflow=limit_inflow)
    city.connect(["home", "home2", "off_end"], ["office", "office2", "on_start"], distances={("home", "office"): 11000}, queue_inside=["on_start"])
    for orig, dest, flow in (("home", "office", 0.5), ("home", "office2", 0.2), ("home2", "office", 0.2), ("home2", "office2", 0.1)):
        W.adddemand(orig, dest, 0, 3000, flow=flow)
    return W


def two_areas(limit_inflow=True):
    """Adjacent areas with a common border node; the in-flow limit of the first one makes a queue on the freeway."""
    W = WorldHybrid(deltat=10, tmax=7200, print_mode=0, route_choice="duo_logit")
    for name, x, y in (("o1", 0, 0), ("up", -3000, 0), ("off_end", 0, 100), ("border", 3000, 0), ("d1", 2500, 500), ("d2", 7000, 0)):
        W.addNode(name, x=x, y=y)
    W.addLink("freeway", "up", "off_end", length=3000, free_flow_speed=20)
    V = triangular_fd(10, 5, 0.2)
    W.addArea("A", 5000, V, limit_inflow=limit_inflow).connect(["o1", "off_end"], ["d1", "border"])
    W.addArea("B", 4000, V).connect(["border"], ["d2"])
    for orig, dest, start, flow in (("o1", "d2", 0, 0.5), ("o1", "d1", 0, 0.3), ("up", "d2", 500, 0.5), ("up", "d1", 500, 0.2)):
        W.adddemand(orig, dest, start, 3000, flow=flow)
    return W


def shared_nodes(limit_inflow=True, V=triangular_fd(10, 5, 0.2), **options):
    """Three intersections that are both entries and exits; trips from "up" to "d" only pass one of them."""
    W = WorldHybrid(deltat=10, tmax=7200, print_mode=0, route_choice="duo_logit")
    for name, x, y in (("up", -1000, 0), ("a", 0, 0), ("d", 0, 1000), ("b", 3000, 200), ("c", 5000, 0), ("far", 6000, 0), ("orig_b", 3000, 1200)):
        W.addNode(name, x=x, y=y)
    W.addLink("orig-b", "orig_b", "b", length=1000, free_flow_speed=20)
    W.addLink("up-a", "up", "a", length=1000, free_flow_speed=20)
    W.addLink("a-d", "a", "d", length=1000, free_flow_speed=20)
    W.addLink("c-far", "c", "far", length=1000, free_flow_speed=20, capacity=0.4)
    W.addArea("city", 7000, V, limit_inflow=limit_inflow, **options).connect(["a", "b", "c"], ["a", "b", "c"], queue_inside=["a", "b", "c"])
    for orig, dest, flow in (("up", "d", 0.2), ("up", "b", 0.3), ("up", "far", 0.4), ("orig_b", "far", 0.2)):
        W.adddemand(orig, dest, 0, 3000, flow=flow)
    return W


def entry_capacities(limit_inflow=True, congested_entry=True):
    """``shared_nodes`` with a capacity at the entries "a" and "b" that decreases when the area is congested."""
    return shared_nodes(limit_inflow, negative_power_fd(10, 5, 0.2, 4), entry_capacity={"a": 0.65, "b": 0.3}, congested_entry=congested_entry)


def vehicles(W):
    """Vehicles that arrived, are on the links, in the areas (with the exit queues) or wait at the origins, at the end."""
    ends = [l for area in W.AREAS for l in area.links]
    links = sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS if l not in ends)
    areas = sum(l.cum_arrival[-1] if l.is_entry else -l.cum_departure[-1] for l in ends)
    return sum(n.absorbed_count + n.demand_queue for n in W.NODES) + links + areas
