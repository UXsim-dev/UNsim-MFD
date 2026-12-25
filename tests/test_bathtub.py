"""The bathtub of an area against the equations of Jin (2020)."""

import numpy as np
import pytest

from jin2020 import constant_distance_method, differential_method, integral_K, integral_method
from unsim_mfd import WorldHybrid, greenshields_fd, trapezoidal_fd, triangular_fd


def isolated_area(lengths, flows, lane_length, V, deltat, tmax):
    """One area, one entry-exit pair per trip length. flows[m] = [(t_start, t_end, flow), ...]"""
    W = WorldHybrid(deltat=deltat, tmax=tmax, print_mode=0, route_choice="duo")
    area = W.addArea("area", lane_length, V)
    for m, length in enumerate(lengths):
        W.addNode(f"o{m}", x=0, y=0)
        W.addNode(f"d{m}", x=length, y=0)
        area.connect([f"o{m}"], [f"d{m}"])
        for t_start, t_end, flow in flows[m]:
            W.adddemand(f"o{m}", f"d{m}", t_start, t_end, flow=flow)
    W.exec_simulation()
    return W, area


def test_speed_density_relations():
    assert triangular_fd(30, 10, 200)(100) == pytest.approx(10)
    assert trapezoidal_fd(30, 750, 10, 200)(40) == pytest.approx(18.75)
    assert greenshields_fd(30, 200)(50) == pytest.approx(22.5)
    for V, v0 in ((triangular_fd(30, 10, 200), 30), (trapezoidal_fd(30, 750, 10, 200), 30), (greenshields_fd(30, 200), 30)):
        assert V(0) == v0
        assert V(200) == 0
        assert V(300) == 0


# Numerical example of Section 3.4 (miles and hours).
L_EX = 10.0
V_EX = trapezoidal_fd(30, 750, 10, 200)


def f_ex(t):
    return max(0, min(10000 * t, 4000, 10000 * (1 - t)))


def Phi_ex(X):
    """Uniform trip distances on [0, 2 B(t)], trips longer than X have the distance X.

    X = 10 is the distribution as written in the paper (2 B(t) <= 10).
    X = 5 is the range used in the paper's computation and figures.
    """
    def Phi(t, x):
        B = 2 + np.maximum(0, np.minimum(np.minimum(7.5 * t, 3), 7.5 * (1 - t)))
        return np.where(x <= X, np.maximum(0, 1 - x / (2 * B)), 0.0)
    return Phi


@pytest.mark.parametrize("X, t30, lam_max", [(5.0, 1.68, 1343), (10.0, 1.941, 1483)])
def test_numerical_example(X, t30, lam_max):
    Phi = Phi_ex(X)
    T = 2.0

    # Reference: both methods of the paper, extrapolated to zero step size (first-order methods)
    (t_a, lam_a), (t_b, lam_b) = (differential_method(f_ex, Phi, V_EX, L_EX, X, int(X * n), 30) for n in (64, 128))
    t_ref = 2 * t_b[::2] - t_a
    (lam_c, z_c), (lam_d, z_d) = (integral_method(f_ex, Phi, V_EX, L_EX, T, J) for J in (2000, 4000))
    lam_ref = 2 * lam_d[::2] - lam_c
    z_ref = 2 * z_d[::2] - z_c
    time_ref = np.linspace(0, T, 2001)
    assert t_ref[-1] == pytest.approx(t30, abs=0.003)
    assert np.interp(30, z_ref, time_ref) == pytest.approx(t_ref[-1], abs=0.003)
    assert lam_ref.max() == pytest.approx(lam_max, rel=0.003)

    # Area with 50 trip lengths
    M = 50
    h = X / M
    dt = h / 2 / 30
    edges = np.arange(M + 1) * h
    lengths = edges[:-1] + h / 2
    n_steps = int(round(1 / dt))
    flows = [[] for _ in range(M + 1)]
    for i in range(n_steps):
        t_mid = (i + 0.5) * dt
        P = Phi(t_mid, edges)
        for m in range(M):
            flows[m].append((i * dt, (i + 1) * dt, f_ex(t_mid) * (P[m] - P[m + 1])))
        flows[M].append((i * dt, (i + 1) * dt, f_ex(t_mid) * P[M]))
    W, area = isolated_area(np.append(lengths, X), flows, L_EX, V_EX, dt, T)

    time = np.arange(W.TSIZE) * dt
    assert np.interp(30, area.z[:-1], time) == pytest.approx(t_ref[-1], abs=0.005)
    assert np.abs(np.array(area.active_trips) - np.interp(time, time_ref, lam_ref)).max() < 0.01 * lam_max
    assert np.abs(np.array(area.z[:-1]) - np.interp(time, time_ref, z_ref)).max() < 0.05
    for t in (0.5, 0.8, 1.1):
        T_i = int(round(t / dt))
        for x in (0.0, 1.0, 2.5, 4.0):
            K_ref = 2 * integral_K(f_ex, Phi, z_d, T, int(round(T_i * dt / T * 4000)), x) - integral_K(f_ex, Phi, z_c, T, int(round(T_i * dt / T * 2000)), x)
            assert area.K(T_i, x) == pytest.approx(K_ref, abs=0.015 * lam_max)


def test_constant_trip_distance():
    V = triangular_fd(10, 5, 0.2)
    B = 3000.0

    def f(t):
        return 2.25 if t < 1200 else 0.0

    (tau_a, lam_a), (tau_b, lam_b) = (constant_distance_method(f, V, 10000, B, I, 15000) for I in (600, 1200))
    tau_ref = 2 * tau_b[::2] - tau_a
    lam_ref = 2 * lam_b[::2] - lam_a
    W, area = isolated_area([B], [[(0, 1200, 2.25)]], 10000, V, 10, 2500)
    time = np.arange(W.TSIZE) * 10.0
    assert max(area.active_trips) > 10000 * 0.2 / 3  # beyond the critical density
    assert np.abs(np.array(area.active_trips) - np.interp(time, tau_ref, lam_ref)).max() < 0.02 * lam_ref.max()


def test_second_order_convergence():
    V = greenshields_fd(10, 0.2)
    flows = [[(0, 1200, 1.0)], [(0, 1200, 1.0)]]
    z_end = [isolated_area([2000, 5000], flows, 10000, V, dt, 1200)[1].z[-1] for dt in (40, 20, 10)]
    assert abs(z_end[1] - z_end[2]) < 0.35 * abs(z_end[0] - z_end[1])


def test_free_flow_travel_time():
    W, area = isolated_area([3000], [[(0, 100, 0.1)]], 1e6, triangular_fd(10, 5, 0.2), 10, 1000)
    entry, exit = area.links
    np.testing.assert_allclose(exit.cum_departure[30:], entry.cum_arrival[:-30], atol=1e-9)
    np.testing.assert_allclose(exit.cum_departure[:31], 0, atol=1e-9)


def test_remaining_distance():
    """K(t, x) against the integral K-model for constant in-flows, with a trip distance that is not a multiple of the bin width."""
    lengths, flows = np.array([3000.0, 5170.0]), np.array([0.6, 0.9])
    W, area = isolated_area(lengths, [[(0, 1000, f)] for f in flows], 10000, trapezoidal_fd(10, 0.6, 5, 0.2), 10, 1000)
    T = len(area.speed) - 1
    t = np.linspace(0, T * 10, 20001)
    z = np.interp(t, np.arange(T + 1) * 10, area.z[:T + 1])
    for x in (0.0, 1000.0, 2500.0, 4000.0):
        K = sum(f * np.mean(b + z - x >= z[-1]) * T * 10 for b, f in zip(lengths, flows))
        assert area.K(T, x) == pytest.approx(K, abs=1.5 * flows.sum() * 2.5)
    assert area.K(T) == pytest.approx(area.active_trips[T])


def test_stationary_state():
    """Theorem 3.2: f B = lambda V(lambda / L)."""
    V = greenshields_fd(10, 0.2)
    W, area = isolated_area([2000, 5000], [[(0, 20000, 0.3)], [(0, 20000, 0.5)]], 10000, V, 20, 20000)
    lam = area.active_trips[-1]
    assert lam == pytest.approx(area.active_trips[-200], rel=1e-6)
    assert lam * V(lam / 10000) == pytest.approx(0.3 * 2000 + 0.5 * 5000, rel=1e-6)


def test_conservation_of_trip_miles():
    """int f B ds - int lambda v ds = lambda(t) B(t), with lambda B = int K(t, x) dx."""
    W, area = isolated_area([2000, 5000], [[(0, 1200, 1.05)], [(0, 1200, 1.05)]], 10000, triangular_fd(10, 5, 0.2), 5, 2000)
    n = 150
    added = n * 5 * 1.05 * 7000
    lam = np.array(area.active_trips)
    processed = np.sum((lam[:n] + lam[1:n + 1]) / 2 * np.array(area.speed[:n])) * 5
    x = np.linspace(0, 5000, 5001)
    K = np.array([area.K(n, xi) for xi in x])
    remaining = np.sum((K[:-1] + K[1:]) / 2 * np.diff(x))
    assert added - processed == pytest.approx(remaining, rel=1e-3)


def test_gridlock():
    """f B > L C leads to gridlock, in which lambda keeps growing at the in-flux."""
    W, area = isolated_area([5000], [[(0, 4000, 2.0)]], 10000, triangular_fd(10, 5, 0.2), 10, 4000)
    assert area.speed[-1] == 0
    assert area.active_trips[-1] > 2000
    assert area.active_trips[-1] - area.active_trips[-11] == pytest.approx(2.0 * 100)
