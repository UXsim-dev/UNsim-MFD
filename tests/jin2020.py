"""Numerical methods of Jin (2020), written directly from the paper and independent of unsim_mfd.

All functions assume an initially empty network, K(0, x) = 0.
"""

import numpy as np


def integral_method(f, Phi, V, L, T, J):
    """Difference-integration method for lambda(t) and z(t) (Section 3.4, first method).

    v^j = V(lambda^j / L), z^{j+1} = z^j + v^j dt, lambda^{j+1} = sum_{i=0}^{j} f(i dt) Phi(i dt, z^{j+1} - z^i) dt

    Returns
    -------
    lam, z : np.ndarray, (J + 1,)
    """
    dt = T / J
    t = np.arange(J + 1) * dt
    ft = np.array([f(s) for s in t])
    lam = np.zeros(J + 1)
    z = np.zeros(J + 1)
    for j in range(J):
        z[j + 1] = z[j] + V(lam[j] / L) * dt
        lam[j + 1] = np.sum(ft[:j + 1] * Phi(t[:j + 1], z[j + 1] - z[:j + 1])) * dt
    return lam, z


def integral_K(f, Phi, z, T, j, x):
    """K(j dt, x) = sum_{m=0}^{j-1} f(m dt) Phi(m dt, x + z^j - z^m) dt for the z of ``integral_method``."""
    dt = T / (len(z) - 1)
    t = np.arange(j) * dt
    return np.sum(np.array([f(s) for s in t]) * Phi(t, x + z[j] - z[:j])) * dt


def differential_method(f, Phi, V, L, X, I, z_end):
    """Finite difference method for K(t, x) with dt^j = dx / v^j (Section 3.4, second method).

    K_i^{j+1} = K_{i+1}^j + f(t_j) Phi(t_j, i dx) dt^j

    Returns
    -------
    t : np.ndarray
        Times at which z = j dx.
    lam : np.ndarray
        Numbers of active trips K_0^j.
    """
    dx = X / I
    x = np.arange(I + 1) * dx
    K = np.zeros(I + 1)
    t = [0.0]
    lam = [0.0]
    for _ in range(int(round(z_end / dx))):
        dt = dx / V(K[0] / L)
        K = np.append(K[1:], 0.0) + f(t[-1]) * Phi(t[-1], x) * dt
        t.append(t[-1] + dt)
        lam.append(K[0])
    return np.array(t), np.array(lam)


def constant_distance_method(f, V, L, B, I, z_end):
    """Method in the z coordinate for the constant trip distance B (Section 5.2.2).

    Returns
    -------
    tau, lam : np.ndarray
        Time and number of active trips at z = j B / I.
    """
    dz = B / I
    tau = [0.0]
    F = [0.0]
    lam = [0.0]
    for j in range(int(round(z_end / dz))):
        dtau = dz / V(lam[j] / L)
        F.append(F[j] + dtau * f(tau[j]))
        tau.append(tau[j] + dtau)
        lam.append(F[j + 1] if j < I - 1 else F[j + 1] - F[j + 1 - I])
    return np.array(tau), np.array(lam)
