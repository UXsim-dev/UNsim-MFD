"""Simple hybrid of the bathtub model (local streets) and the LTM (freeway).

Travelers go from home to office through the local streets only, or use the freeway via the on-ramp and the off-ramp.
The on-ramp is a bottleneck.
The route choice determines the trip distances in the area.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from unsim_mfd import WorldHybrid, triangular_fd

W = WorldHybrid(name="hybrid", deltat=10, tmax=7200, print_mode=1, route_choice="duo_logit")

# Origin, destination, and ramp ends in the area. Coordinates in meters
W.addNode("home", x=0, y=0)
W.addNode("office", x=10000, y=0)
W.addNode("on_start", x=500, y=800)
W.addNode("off_end", x=9500, y=800)

# Freeway (LTM)
W.addNode("f1", x=800, y=1000)
W.addNode("f2", x=9200, y=1000)
W.addLink("on_ramp", "on_start", "f1", length=400, free_flow_speed=15, capacity=0.4)
W.addLink("freeway", "f1", "f2", length=8400, free_flow_speed=25, capacity=2.0)
W.addLink("off_ramp", "f2", "off_end", length=400, free_flow_speed=15)

# Local streets (bathtub)
city = W.addArea("city", lane_length=10000, speed_density=triangular_fd(u=10, w=5, kappa=0.2),
                 limit_inflow=True)                      # keep the occupancy below the jam accumulation
city.connect(entries=["home", "off_end"], exits=["office", "on_start"],
             distances={("home", "office"): 11000},      # the other distances are Euclidean
             queue_inside=["on_start"])                  # the queue at the on-ramp occupies the streets

W.adddemand("home", "office", 0, 3000, flow=0.8)

W.exec_simulation()
W.analyzer.print_simple_stats()

home = city.entry_links[0]
on_ramp = W.get_link("on_ramp")
via_freeway = on_ramp.cum_arrival[-1]
# Pairs: (index of the entry, index of the exit) in the order of connect()
print(f"    Local streets only: {home.cum_arrival[-1] - via_freeway:.0f} trips, {city.pairs[0, 0]:.0f} m in the area")
print(f"    Via the freeway:    {via_freeway:.0f} trips, {city.pairs[0, 1] + city.pairs[1, 0]:.0f} m in the area")

t = np.arange(W.TSIZE) * W.DELTAT / 60
fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
ax = axes[0, 0]
for link in W.LINKS:
    if link not in city.links:
        ax.plot([link.start_node.x, link.end_node.x], [link.start_node.y, link.end_node.y], "-", color="C0", lw=4)
for i, j in city.pairs:
    a, b = city.entry_links[i].node, city.exit_links[j].node
    ax.plot([a.x, b.x], [a.y, b.y], "--", color="C1", lw=2)
for node in W.NODES:
    if ":" not in node.name:  # the end links of the area have nodes of their own
        ax.plot(node.x, node.y, "ko")
        ax.annotate(node.name, (node.x, node.y), xytext=(0, 6), textcoords="offset points", ha="center")
ax.set_ylim(-600, 1600)
ax.set_title("Network (solid: LTM links, dashed: entry-exit pairs of the area)")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")

ax = axes[0, 1]
ax.plot(t, city.occupancy, label="with the on-ramp queue")
ax.plot(t, city.active_trips, label="active trips")
ax.set_title("Vehicles in the area")
ax.set_xlabel("t (min)")
ax.set_ylabel("vehicles")
ax.legend(loc="upper right")

ax = axes[1, 0]
ax.plot(t, city.speed)
ax.set_ylim(0, 11)
ax.set_title("Speed in the area")
ax.set_xlabel("t (min)")
ax.set_ylabel("m/s")

ax = axes[1, 1]
for link, label in ((home, "departures from home"), (on_ramp, "into the on-ramp (via the freeway)")):
    ax.plot(t, np.diff(link.cum_arrival) / W.DELTAT, label=label)
ax.set_title("Flows")
ax.set_xlabel("t (min)")
ax.set_ylabel("veh/s")
ax.legend()

os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
fig.savefig(os.path.join(os.path.dirname(__file__), "results", "example02_hybrid.png"), dpi=120)
plt.show()
