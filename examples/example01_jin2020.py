"""Reproduction of the numerical example of Jin (2020), Section 3.4 and Figure 5.

Jin, W.-L. (2020). Generalized bathtub model of network trip flows. Transportation Research Part B, 136, 138-157.

The units are miles and hours as in the paper.
The trip distances are uniform on [0, 2 B(t)] and are represented by M entry-exit pairs with fixed distances.
In the equations of the paper, the longest distance is 2 x 5 = 10 miles.
The computation of the paper uses the range X = 5 miles, which is equivalent to treating longer trips as 5-mile trips.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from unsim_mfd import WorldHybrid, trapezoidal_fd

L = 10  # lane-miles
V = trapezoidal_fd(u=30, C=750, w=10, kappa=200)


def f(t):
    """In-flux (trips/h)"""
    return max(0, min(10000 * t, 4000, 10000 * (1 - t)))


def Phi(t, x):
    """Proportion of the entering trips with distances not smaller than x"""
    B = 2 + max(0, min(7.5 * t, 3, 7.5 * (1 - t)))
    return np.maximum(0, 1 - x / (2 * B))


def simulate(X, M):
    """Simulate with the longest distance X and M distance intervals."""
    dx = X / M
    edges = np.arange(M + 1) * dx
    lengths = np.append(edges[:-1] + dx / 2, X)  # the last class has the trips not shorter than X
    dt = lengths[0] / V(0) / 1.26  # the shortest distance must be at least 1.25 times the free-flow travel distance of a timestep

    W = WorldHybrid(name="Jin2020", deltat=dt, tmax=2.1, print_mode=0, route_choice="duo")
    area = W.addArea("area", lane_length=L, speed_density=V)
    for m, length in enumerate(lengths):
        W.addNode(f"o{m}", x=0, y=0)
        W.addNode(f"d{m}", x=length, y=0)
        area.connect([f"o{m}"], [f"d{m}"])
    for i in range(int(round(1 / dt))):
        t = (i + 0.5) * dt
        P = np.append(Phi(t, edges), 0)
        for m in range(M + 1):
            W.adddemand(f"o{m}", f"d{m}", i * dt, (i + 1) * dt, flow=f(t) * (P[m] - P[m + 1]))
    W.exec_simulation()
    return W, area


fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
for row, X in enumerate((5, 10)):
    for M in (10, 20, 40):
        W, area = simulate(X, M)
        t = np.arange(W.TSIZE + 1) * W.DELTAT
        z = np.array(area.z)
        print(f"X = {X:2d} miles, dx = {X / M:.3f} miles: z = 30 miles at t = {np.interp(30, z, t):.3f} h, max number of active trips = {max(area.active_trips):.0f}")
        axes[row, 1].plot(t[z <= 30], z[z <= 30], label=f"$\\Delta x$ = {X / M:.3f} miles")
    # K(t, x) of the finest case
    t_K = np.arange(0, W.TSIZE, 5)
    x_K = np.linspace(0, X, 101)
    K = np.array([[area.K(T, x) for T in t_K] for x in x_K])
    cs = axes[row, 0].contourf(t_K * W.DELTAT, x_K, K, levels=np.arange(0, 1600, 80))
    fig.colorbar(cs, ax=axes[row, 0], label="K(t, x) (trips)")
    axes[row, 0].set_title(f"K(t, x), X = {X} miles")
    axes[row, 0].set_xlabel("t (h)")
    axes[row, 0].set_ylabel("remaining distance x (miles)")
    axes[row, 1].set_title(f"Cumulative travel distance, X = {X} miles")
    axes[row, 1].set_xlabel("t (h)")
    axes[row, 1].set_ylabel("z(t) (miles)")
    axes[row, 1].legend()

os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
fig.savefig(os.path.join(os.path.dirname(__file__), "results", "example01_jin2020.png"), dpi=120)
plt.show()
