"""Areas connected with UNsim links."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scenarios import entry_capacities, shared_nodes, two_areas, vehicles
from unsim_mfd import WorldHybrid, triangular_fd

V = triangular_fd(10, 5, 0.2)


def area_and_freeway(onramp_capacity, route_choice="duo_logit", limit_inflow=False):
    """Home and office in an area with a parallel freeway."""
    W = WorldHybrid(deltat=10, tmax=7200, print_mode=0, route_choice=route_choice)
    W.addNode("home", x=0, y=0)
    W.addNode("office", x=10000, y=0)
    W.addNode("on_start", x=500, y=200)
    W.addNode("off_end", x=9500, y=200)
    W.addNode("f1", x=500, y=300)
    W.addNode("f2", x=9500, y=300)
    W.addLink("on", "on_start", "f1", length=300, free_flow_speed=15, capacity=onramp_capacity)
    W.addLink("freeway", "f1", "f2", length=9000, free_flow_speed=25, capacity=2.0)
    W.addLink("off", "f2", "off_end", length=300, free_flow_speed=15)
    city = W.addArea("city", 10000, V, limit_inflow=limit_inflow)
    city.connect(entries=["home", "off_end"], exits=["office", "on_start"])
    W.adddemand("home", "office", 0, 3000, flow=1.0)
    W.exec_simulation()
    return W, city


def blocked_exit(flow, queue_inside=()):
    """One entry and one exit, followed by a bottleneck of 0.3 veh/s."""
    W = WorldHybrid(deltat=10, tmax=3000, print_mode=0, route_choice="duo")
    W.addNode("o", x=0, y=0)
    W.addNode("ramp", x=2000, y=0)
    W.addNode("d", x=2300, y=0)
    W.addLink("on", "ramp", "d", length=300, free_flow_speed=15, capacity=0.3)
    city = W.addArea("city", 10000, V)
    city.connect(["o"], ["ramp"], queue_inside=queue_inside)
    W.adddemand("o", "d", 0, 1000, flow=flow)
    W.exec_simulation()
    return city


@pytest.mark.parametrize("route_choice", ["duo_logit", "duo", "duo_multipoint"])
@pytest.mark.parametrize("onramp_capacity", [1.5, 0.3])
def test_conservation(onramp_capacity, route_choice):
    W, city = area_and_freeway(onramp_capacity, route_choice)
    for link in W.LINKS:
        if link not in city.links:
            assert (np.array(link.cum_arrival) - np.array(link.cum_departure)).min() > -1e-6
    assert city.entry_links[0].cum_arrival[-1] == pytest.approx(3000)
    assert vehicles(W) == pytest.approx(3000)


def test_conservation_two_areas():
    W = two_areas()
    W.exec_simulation()
    assert min(min(area.speed) for area in W.AREAS) < 3
    assert max(W.AREAS[0].occupancy) <= 1000 * (1 + 1e-9)
    assert vehicles(W) == pytest.approx(0.5 * 3000 + 0.3 * 3000 + 0.7 * 2500)


def test_route_choice_reacts_to_ramp_capacity():
    """Nearly all trips use the freeway, unless the on-ramp is a bottleneck."""
    via_freeway = [area_and_freeway(c)[0].get_link("on").cum_arrival[-1] for c in (1.5, 0.3)]
    assert via_freeway[0] > 2970
    assert via_freeway[1] < 2400


def test_exit_queue_is_not_active():
    """Trips waiting at a blocked exit have completed their distance and do not slow down the area."""
    city = blocked_exit(1.0)
    entry, exit = city.links
    T = 100
    assert city.active_trips[T] == pytest.approx(200)
    assert city.occupancy[T] == pytest.approx(200)
    assert exit.exit_queue(T) == pytest.approx(800 * 0.7)
    assert entry.cum_arrival[T] - exit.cum_departure[T] == pytest.approx(200 + 800 * 0.7)
    assert exit.cum_departure[T] - exit.cum_departure[T - 1] == pytest.approx(3)


def two_blocked_exits(queue_inside):
    W = WorldHybrid(deltat=10, tmax=1000, print_mode=0, route_choice="duo")
    city = W.addArea("city", 10000, V)
    for i, capacity in ((1, 0.3), (2, 0.4)):
        W.addNode(f"o{i}", x=0, y=0)
        W.addNode(f"ramp{i}", x=2000, y=0)
        W.addNode(f"d{i}", x=2300, y=0)
        W.addLink(f"on{i}", f"ramp{i}", f"d{i}", length=300, free_flow_speed=15, capacity=capacity)
        city.connect([f"o{i}"], [f"ramp{i}"], queue_inside=[n for n in queue_inside if n == f"ramp{i}"])
        W.adddemand(f"o{i}", f"d{i}", 0, 1000, flow=0.6)
    W.exec_simulation()
    return city


@pytest.mark.parametrize("queue_inside", [[], ["ramp1"], ["ramp2"], ["ramp1", "ramp2"]])
def test_queue_inside_is_set_per_exit(queue_inside):
    city = two_blocked_exits(queue_inside)
    for T in (30, 60, 90):
        queues = {l.node.name: l.exit_queue(T) for l in city.exit_links}
        assert min(queues.values()) > 0
        assert city.occupancy[T] == pytest.approx(city.active_trips[T] + sum(queues[n] for n in queue_inside))


def test_queue_inside_reduces_speed():
    # Queues of 0.3 and 0.2 veh/s for up to 800 s plus 240 active trips: free flow without the queues
    assert two_blocked_exits([]).speed[-1] == 10
    assert min(blocked_exit(1.5, queue_inside=["ramp"]).speed) < 5


@pytest.mark.parametrize("limit_inflow", [False, True])
def test_limit_inflow(limit_inflow):
    W = WorldHybrid(deltat=10, tmax=4000, print_mode=0, route_choice="duo")
    W.addNode("o1", x=0, y=0)
    W.addNode("up", x=-3000, y=0)
    W.addNode("off_end", x=0, y=0)
    W.addNode("d", x=5000, y=0)
    freeway = W.addLink("freeway", "up", "off_end", length=3000, free_flow_speed=20)
    city = W.addArea("city", 10000, V, limit_inflow=limit_inflow)
    city.connect(["o1", "off_end"], ["d"])
    W.adddemand("o1", "d", 0, 4000, flow=1.0)
    W.adddemand("up", "d", 0, 4000, flow=0.7)
    W.exec_simulation()
    on_freeway = freeway.cum_arrival[-1] - freeway.cum_departure[-1]
    assert vehicles(W) == pytest.approx(1.7 * 4000)
    if limit_inflow:
        assert max(city.occupancy) <= 2000 * (1 + 1e-9)
        assert on_freeway > 300  # the queue spills back to the freeway
        assert W.get_node("o1").demand_queue > 100
    else:
        assert max(city.occupancy) > 2500
        assert on_freeway == pytest.approx(0.7 * 150)
        assert W.get_node("o1").demand_queue == 0


def test_limit_inflow_is_inactive_without_congestion():
    a, b = (area_and_freeway(1.5, limit_inflow=on)[1] for on in (False, True))
    np.testing.assert_allclose(a.active_trips, b.active_trips)


def test_entry_capacity():
    """The in-flow of each entry is at most its capacity, which decreases with the congestion if congested_entry."""
    waiting = {}
    for congested in (False, True):
        W = entry_capacities(congested_entry=congested)
        W.exec_simulation()
        city = W.AREAS[0]
        assert vehicles(W) == pytest.approx(1.1 * 3000)
        factor = np.array([city.entry_factor(n) for n in city.occupancy]) if congested else 1.0
        for link in city.entry_links[:2]:
            inflow = np.diff(link.cum_arrival)[:W.TSIZE] / W.DELTAT
            limit = city.entry_capacity[link.node.name] * factor
            assert (inflow <= limit + 1e-9).all()
            assert np.isclose(inflow, limit).any() == (congested or link.node.name == "b")
        before = W.get_link("up-a")
        waiting[congested] = max(np.subtract(before.cum_arrival, before.cum_departure))
    assert waiting[True] > waiting[False] + 10  # the queue grows on the link before the entry


def test_entry_factor():
    """1 up to the critical density, then the flow over the capacity, without a kink."""
    city = entry_capacities().AREAS[0]
    u, _, w, kappa = city.V.fd
    rho = np.linspace(1e-4, kappa, 20001)
    flow = np.array([r * city.V(r) for r in rho])
    factor = np.array([city.entry_factor(r * city.lane_length) for r in rho])
    k = flow.argmax()
    np.testing.assert_allclose(factor[:k], 1, atol=1e-6)
    np.testing.assert_allclose(factor[k:], flow[k:] / flow[k], atol=1e-6)
    slope = np.diff(factor)
    assert np.abs(np.diff(slope)).max() < 0.01 * np.abs(slope).max()
    assert factor[-1] == 0


def test_shared_exit_is_fifo():
    """Trips of two entries leave a blocked exit in the order in which they completed."""
    W = WorldHybrid(deltat=10, tmax=3000, print_mode=0, route_choice="duo")
    for name, x in (("o1", 0), ("o2", 0), ("ramp", 2000), ("d1", 2300), ("d2", 2300), ("m", 2300)):
        W.addNode(name, x=x, y=0)
    W.addLink("on", "ramp", "m", length=300, free_flow_speed=15, capacity=0.4)
    W.addLink("m1", "m", "d1", length=300, free_flow_speed=15)
    W.addLink("m2", "m", "d2", length=300, free_flow_speed=15)
    W.addArea("city", 10000, V).connect(["o1", "o2"], ["ramp"])
    W.adddemand("o1", "d1", 0, 500, flow=0.8)
    W.adddemand("o2", "d2", 500, 1000, flow=0.8)
    W.exec_simulation()
    first, second = (np.array(W.get_link(n).cum_arrival) for n in ("m1", "m2"))
    assert second[first < 390].max() < 5
    assert first[-1] == pytest.approx(400)


def test_shared_nodes():
    """Vehicles that only pass a node do not enter the area there, and the others can enter it again."""
    W = shared_nodes()
    W.exec_simulation()
    area = W.AREAS[0]
    assert len(area.pairs) == 6
    assert vehicles(W) == pytest.approx(3300)
    entered = {l.node.name: l.cum_arrival[-1] for l in area.entry_links}
    assert entered["a"] == pytest.approx(0.7 * 3000, rel=0.01)
    assert entered["b"] > 0.2 * 3000 + 100
    assert max(l.exit_queue(T) for l in area.exit_links for T in range(300)) > 10


def test_analyzer(tmp_path):
    """Statistics of the areas, and one tub per area in the network plots."""
    W = two_areas()
    W.exec_simulation()
    A = W.analyzer
    assert list(A.link_to_pandas()["link"]) == ["freeway"]
    areas = A.area_to_pandas().set_index("area")
    # All trips of area B go from "border" to "d2"
    assert areas.loc["B", "travel_distance"] == pytest.approx(areas.loc["B", "trips"] * 4000, rel=1e-3)
    assert areas.loc["A", "average_speed"] < areas.loc["B", "average_speed"] < areas.loc["B", "free_flow_speed"] == 10
    A.basic_analysis()
    freeway = W.get_link("freeway")
    waiting = sum(sum(n.demand_queue_history) for n in W.NODES if n.node_type() == "origin")
    on_freeway = sum(freeway.cum_arrival[t] - freeway.cum_departure[t] for t in range(W.TSIZE))
    assert A.total_travel_time == pytest.approx((areas["travel_time"].sum() / W.DELTAT + on_freeway + waiting) * W.DELTAT)
    # A tub is a filling and a frame; the jam accumulation of area A is 1000 vehicles
    for fig, vehicles in ((A.network(t=1500), A.area_vehicles(W.AREAS[0])[150]), (A.network_average(), areas.loc["A", "average_vehicles"])):
        filling, frame = fig.axes[0].patches[:2]
        assert len(fig.axes[0].patches) == 4
        assert 0.1 < vehicles / 1000 == pytest.approx(filling.get_height() / frame.get_height())
    assert A.mfd().axes[1].get_title() == "B"
    assert (tmp_path / "a.gif").samefile(A.network_anim(file_name=str(tmp_path / "a.gif"), timestep_skip=200))
    plt.close("all")


def test_average_delay():
    """Free flow through an area: 3000 m at 20 m/s and 4000 m at 10 m/s, without delay."""
    W = WorldHybrid(deltat=10, tmax=3000, print_mode=0, route_choice="duo")
    for name, x in (("up", -3000), ("in", 0), ("d", 4000)):
        W.addNode(name, x=x, y=0)
    W.addLink("freeway", "up", "in", length=3000, free_flow_speed=20)
    W.addArea("city", 10000, V).connect(["in"], ["d"])
    W.adddemand("up", "d", 0, 1000, flow=0.1)
    W.exec_simulation()
    W.analyzer.basic_analysis()
    assert W.analyzer.average_travel_time == pytest.approx(550)
    assert W.analyzer.average_delay == pytest.approx(0, abs=0.01)


def test_trip_length():
    W = WorldHybrid(deltat=10, print_mode=0)
    a = W.addNode("a", x=0, y=0)
    b = W.addNode("b", x=300, y=400)
    assert W.addArea("e", 1000, V).trip_length(a, b) == 500
    assert W.addArea("d", 1000, V, detour=1.2).trip_length(a, b) == pytest.approx(600)
    assert W.addArea("m", 1000, V, metric="manhattan").trip_length(a, b) == 700
    assert W.addArea("l", 1000, V, min_trip_length=1000).trip_length(a, b) == 1000


def test_explicit_distances():
    W = WorldHybrid(deltat=10, print_mode=0)
    a = W.addNode("a", x=0, y=0)
    W.addNode("b", x=300, y=400)
    W.addNode("c", x=600, y=800)
    city = W.addArea("city", 1000, V, detour=1.2, min_trip_length=300)
    city.connect(["a"], ["b", "c"], distances={(a, "b"): 200})
    assert list(city.pairs.values()) == [200, pytest.approx(1200)]
    assert [l.name for l in city.links] == ["city:entry:a", "city:exit:b", "city:exit:c"]


def test_shortest_trip_length():
    """Discretization rule: the free-flow travel distance of one timestep plus one bin."""
    W = WorldHybrid(deltat=10, print_mode=0)
    for n in ("a", "b"):
        W.addNode(n, x=0, y=0)
    city = W.addArea("city", 1000, V, min_trip_length=1)
    city.connect(["a"], ["b"])
    assert city.pairs[0, 0] == pytest.approx(1.25 * 10 * 10, rel=0.002)


def test_errors():
    W = WorldHybrid(deltat=10, print_mode=0)
    for n in ("a", "b", "c"):
        W.addNode(n, x=0, y=0)
    with pytest.raises(ValueError, match="min_trip_length"):
        W.addArea("zero", 1000, V).connect(["a"], ["b"])
    city = W.addArea("city", 1000, V, min_trip_length=100)
    city.connect(["a"], ["b"])
    with pytest.raises(ValueError, match="already exists"):
        city.connect(["a"], ["b"])
    city.connect(["b"], ["a", "b"])  # a node can be both; there is no pair from "b" to "b"
    assert len(city.pairs) == 2
    with pytest.raises(ValueError, match="distances"):
        city.connect(["a"], ["c"], distances={("c", "a"): 100})
    with pytest.raises(ValueError, match="queue_inside"):
        city.connect(["a"], ["c"], queue_inside=["a"])
    with pytest.raises(ValueError, match="kappa"):
        W.addArea("no_kappa", 1000, lambda rho: 10.0, limit_inflow=True)
    with pytest.raises(ValueError, match="congested_entry"):
        W.addArea("no_gamma", 1000, V, entry_capacity={"a": 1.0}, congested_entry=True)
    with pytest.raises(ValueError, match="DUO"):
        WorldHybrid(deltat=10, print_mode=0, route_choice="fix").addArea("city", 1000, V)
    with pytest.raises(ValueError, match="deltat"):
        WorldHybrid(print_mode=0).addArea("city", 1000, V)
    with pytest.raises(NotImplementedError):
        W.compile()
