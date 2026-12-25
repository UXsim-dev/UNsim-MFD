"""sf2, the two-layer standard testbed, with the central streets (columns 1--3, rows 1--5; 44 links) as a bathtub under the freeways of the Sioux Falls network. The freeways, the ramps, and the 90 outer streets are LTM links.

example03_sf2_ltm.py is the same scenario with LTM links only.
The MFD of the bathtub is calibrated to that scenario (example05_sf2_calibration.py).
The interchanges have their positions in the diagram of LeBlanc et al. (1975), which fits a grid of 5 x 8 positions.
Ramps connect each interchange with the street node below it, and all trips start and end at the street nodes.
See examples/dat/siouxfalls/README.md for the source of the data.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import csv
import numpy as np
from unsim_mfd import WorldHybrid, negative_power_fd

SPACING = 2500  # m
THROUGH = 260  # m
# Column (from the west) and row (from the south) of each interchange
POSITION = {1: (0, 7), 2: (3, 7), 3: (0, 6), 4: (1, 6), 5: (2, 6), 6: (3, 6), 7: (4, 5), 8: (3, 5), 9: (2, 5), 10: (2, 4), 11: (1, 4), 12: (0, 4),
            13: (0, 0), 14: (1, 2), 15: (2, 2), 16: (3, 4), 17: (3, 3), 18: (4, 4), 19: (3, 2), 20: (3, 0), 21: (2, 0), 22: (2, 1), 23: (1, 1), 24: (1, 0)}


def read(name):
    return list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dat", "siouxfalls", f"siouxfalls_{name}.csv"), encoding="utf-8-sig")))


W = WorldHybrid(name="sf2_bathtub", deltat=20, tmax=9000, print_mode=1, route_choice="duo_logit", logit_temperature=60,
                node_fifo="strict", fifo_segments=4, duo_travel_time="average")


def add_link(name, start, end, length, speed, lanes, priority=None):
    """The merge priority is the capacity if it is not given"""
    W.addLink(name, start, end, length=length, free_flow_speed=speed, capacity=0.5 * lanes, backward_wave_speed=5, merge_priority=priority or 0.5 * lanes)


# Street nodes "s{i}_{j}" (i: eastward, j: northward), each with an origin node, as UNsim does not support demand from nodes with incoming links
# At an interchange, the streets arrive at "s{i}_{j}" and start at "ds{i}_{j}", so that vehicles that leave the freeway cannot go back to it there
streets = [(i, j) for i in range(5) for j in range(8)]
arrive, depart = {n: "s{}_{}".format(*n) for n in streets}, {n: ("ds{}_{}" if n in POSITION.values() else "s{}_{}").format(*n) for n in streets}
for (i, j), node in arrive.items():
    W.addNode(node, x=i * SPACING, y=j * SPACING)
    W.addNode("orig_" + node, x=(i - 0.2) * SPACING, y=(j - 0.2) * SPACING)
    add_link("conn_" + node, "orig_" + node, node, 300, 15, 4, priority=2)

# Interchanges "f{n}" with their ramps, and freeways; the number of lanes follows the capacity in the data
for n, (i, j) in POSITION.items():
    W.addNode(depart[i, j], x=i * SPACING, y=j * SPACING)
    add_link("thru_" + arrive[i, j], arrive[i, j], depart[i, j], THROUGH, 12.5, 5)
    W.addNode(f"f{n}", x=(i + 0.15) * SPACING, y=(j + 0.15) * SPACING)
    add_link(f"on_{n}", arrive[i, j], f"f{n}", 1500, 10, 2)
    add_link(f"off_{n}", f"f{n}", depart[i, j], 1500, 10, 2)
for link in read("links"):
    a, b = int(link["start"]), int(link["end"])
    add_link(f"f{a}-{b}", f"f{a}", f"f{b}", SPACING * np.hypot(*np.subtract(POSITION[a], POSITION[b])), 25, {1: 2, 2: 2, 3: 3, 4: 3, 5: 4, 6: 4}[int(link["merge_priority"])])

# Central rectangle (columns 1--3, rows 1--5; 15 nodes, 44 links) as a bathtub; the remaining 90 outer streets are LTM links
# The trip distance is the Manhattan distance times the detour measured in the LTM version, without the link between the two nodes of the interchange at the exit
core = [(i, j) for i in range(1, 4) for j in range(1, 6)]
core_set = set(core)
shorter = {n: THROUGH if depart[n] != arrive[n] else 0 for n in streets}
blocks = {(a, b): abs(a[0] - b[0]) + abs(a[1] - b[1]) for a in core for b in core if a != b}
lane_length = sum(SPACING - shorter[b] for (a, b), k in blocks.items() if k == 1)
city = W.addArea("city", lane_length, negative_power_fd(u=13.10, w=2.485, kappa=0.1885, gamma=2.730), limit_inflow=True)
for a in core:
    exits = [b for b in core if b != a]
    city.connect([depart[a]], [arrive[b] for b in exits], {(depart[a], arrive[b]): 1.010 * blocks[a, b] * SPACING - shorter[b] for b in exits}, queue_inside=[arrive[b] for b in exits])
for a in streets:
    for b in streets:
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 and not (a in core_set and b in core_set):
            add_link(f"{arrive[a]}-{arrive[b]}", depart[a], arrive[b], SPACING - shorter[b], 12.5, 1)

# Demand: that of the Sioux Falls data, spread from each zone to the street nodes around its interchange (normal distribution with a standard deviation of one spacing)
xy = np.array(streets)
zone_od = np.zeros((24, 24))
for q in read("demand"):
    zone_od[int(q["orig"]) - 1, int(q["dest"]) - 1] += float(q["q"])
share = np.exp(-((xy[None] - np.array([POSITION[n] for n in range(1, 25)])[:, None]) ** 2).sum(axis=2) / 2)
share /= share.sum(axis=1, keepdims=True)
trips = share.T @ zone_od @ share
np.fill_diagonal(trips, 0)
trips *= 85000 / trips.sum()
for a, b in zip(*np.nonzero(trips)):
    for start, end, factor in ((0, 1200, 0.7), (1200, 2400, 1.3), (2400, 3600, 0.7)):
        W.adddemand("orig_" + arrive[streets[a]], depart[streets[b]], start, end, flow=trips[a, b] * factor / (1200 * 2.7))

W.exec_simulation()
W.analyzer.print_simple_stats()
print(W.analyzer.area_to_pandas().to_string())
