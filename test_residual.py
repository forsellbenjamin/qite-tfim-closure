"""Independent check of fit_term: build everything on the FULL state vector and compare."""
import numpy as np
from scipy.linalg import expm
from tfim import *

def full_embed(ops, N):
    m = np.eye(1, dtype=complex)
    for k in range(N):
        m = np.kron(PAULIS[ops.get(k, "I")], m)
    return m

N, g, dt = 8, 1.7, 0.1
E0, psi = ground_state(N, g)
psi = psi.astype(complex)
for kind in ("zz", "x"):
    for D in (3, 4):
        sites = domain_sites(kind, D, 2, N)
        hloc = term_matrix(kind, D, term_position(kind, D), g)
        a, labels, eps_fit, _ = fit_term(reduced_density(psi, N, sites), hloc, D, dt)
        # full-space target
        w = 2 if kind == "zz" else 1
        hfull = (-1.0 * full_embed({2: "Z", 3: "Z"}, N)) if kind == "zz" else (-g * full_embed({2: "X"}, N))
        tgt = expm(-dt * hfull) @ psi
        tgt /= np.linalg.norm(tgt)
        Delta = (tgt - psi) / dt
        # full-space A from labels (local site k -> global sites[k])
        A = np.zeros((2**N, 2**N), dtype=complex)
        for coef, lab in zip(a, labels):
            if abs(coef) < 1e-14: continue
            A += coef * full_embed({sites[k]: lab[k] for k in range(D) if lab[k] != "I"}, N)
        resid = Delta + 1j * (A @ psi)
        # same perpendicular projection as in fit_term
        Pperp = lambda v: v - psi * np.vdot(psi, v)
        eps_direct = np.linalg.norm(Pperp(resid))**2 / np.linalg.norm(Pperp(Delta))**2
        # also: the opposite sign of a must be worse
        eps_flip = np.linalg.norm(Pperp(Delta - 1j * (A @ psi)))**2 / np.linalg.norm(Pperp(Delta))**2
        # finite-dt unitary infidelity
        U = expm(-1j * dt * A)
        infid = 1 - abs(np.vdot(tgt, U @ psi))**2
        print(f"{kind} D={D}: eps_fit={eps_fit:.6e}  eps_direct={eps_direct:.6e}  eps_if_sign_flipped={eps_flip:.3f}  "
              f"unitary infidelity={infid:.2e}  (dt^2*eps*|Delta_perp|^2 ~ {dt**2*eps_direct*np.linalg.norm(Pperp(Delta))**2:.2e})")
