"""Core routines for the QITE / closure-deficit study of the transverse-field Ising chain.

Conventions
-----------
H = -J sum_i Z_i Z_{i+1} - g sum_i X_i   (periodic boundary conditions, J = 1).
Site i is qubit i (Qiskit little-endian): basis index = sum_i b_i 2^i.
"""
import itertools
import numpy as np
import scipy.sparse.linalg as spla
from scipy.linalg import expm, eigh, lstsq

I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
PZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {"I": I2, "X": PX, "Y": PY, "Z": PZ}


# ----------------------------------------------------------------------------
# Hamiltonian and exact ground state (matrix-free, real arithmetic)
# ----------------------------------------------------------------------------
def _zz_diag(N, J):
    idx = np.arange(2**N)
    z = [1 - 2 * ((idx >> i) & 1) for i in range(N)]
    return -J * sum(z[i] * z[(i + 1) % N] for i in range(N)).astype(float)


def apply_H(psi, N, g, J, diag):
    out = diag * psi
    tot = np.zeros_like(psi)
    for i in range(N):
        v = psi.reshape(2 ** (N - 1 - i), 2, 2**i)
        tot.reshape(2 ** (N - 1 - i), 2, 2**i)[...] += v[:, ::-1, :]
    return out - g * tot


def ground_state(N, g, J=1.0):
    """Lowest eigenpair by Lanczos. Returns (E0, psi) with psi real, normalised."""
    diag = _zz_diag(N, J)
    op = spla.LinearOperator(
        (2**N, 2**N), matvec=lambda v: apply_H(np.asarray(v).ravel(), N, g, J, diag), dtype=float
    )
    v0 = np.ones(2**N) / np.sqrt(2**N)
    w, v = spla.eigsh(op, k=1, which="SA", v0=v0, tol=1e-12)
    return float(w[0]), v[:, 0]


def energy_expectation(psi, N, g, J=1.0):
    diag = _zz_diag(N, J)
    return float(np.real(np.vdot(psi, apply_H(psi, N, g, J, diag))))


def zz_correlator(psi, N, r):
    idx = np.arange(2**N)
    z0 = 1 - 2 * (idx & 1)
    zr = 1 - 2 * ((idx >> r) & 1)
    return float(np.sum(np.abs(psi) ** 2 * z0 * zr))


# ----------------------------------------------------------------------------
# Pauli strings on a D-site domain (only odd number of Y: real states -> real generators)
# ----------------------------------------------------------------------------
_PAULI_CACHE = {}


def odd_y_strings(D):
    """Return (labels, stack) with stack[n] the 2^D x 2^D matrix of the n-th odd-Y Pauli string.

    labels[n] is a tuple of letters, labels[n][k] acts on local site k.
    Local site k is the k-th least significant bit.
    """
    if D in _PAULI_CACHE:
        return _PAULI_CACHE[D]
    items = [((), np.eye(1, dtype=complex), 0)]
    for _k in range(D):
        new = []
        for lab, mat, ny in items:
            for letter in "IXYZ":
                new.append((lab + (letter,), np.kron(PAULIS[letter], mat), ny + (letter == "Y")))
        items = new
    keep = [(lab, mat) for lab, mat, ny in items if ny % 2 == 1]
    labels = [lab for lab, _ in keep]
    stack = np.stack([m for _, m in keep])
    _PAULI_CACHE[D] = (labels, stack)
    return _PAULI_CACHE[D]


def embed_local(ops, D):
    """ops: dict {local_site: letter}. Returns the 2^D x 2^D matrix."""
    m = np.eye(1, dtype=complex)
    for k in range(D):
        m = np.kron(PAULIS[ops.get(k, "I")], m)
    return m


def term_matrix(kind, D, pos, g, J=1.0):
    """Local Hamiltonian term on a D-site domain. kind 'zz' occupies pos,pos+1; 'x' occupies pos."""
    if kind == "zz":
        return -J * embed_local({pos: "Z", pos + 1: "Z"}, D)
    return -g * embed_local({pos: "X"}, D)


def term_position(kind, D):
    """Local position that centres the term's support in a domain of D sites."""
    return (D - 2) // 2 if kind == "zz" else (D - 1) // 2


def domain_sites(kind, D, i0, N):
    """Global sites (in local order) of the D-site domain centred on the term starting at site i0."""
    p = term_position(kind, D)
    return [(i0 - p + k) % N for k in range(D)]


# ----------------------------------------------------------------------------
# Reduced density matrix of a domain
# ----------------------------------------------------------------------------
def reduced_density(psi, N, sites):
    D = len(sites)
    t = psi.reshape((2,) * N)
    ax = [N - 1 - s for s in reversed(sites)]  # most significant local bit first
    rest = [a for a in range(N) if a not in ax]
    m = np.transpose(t, ax + rest).reshape(2**D, -1)
    return m @ m.conj().T


# ----------------------------------------------------------------------------
# The closure fit: best Pauli-string generator A on the domain for one imaginary-time term
# ----------------------------------------------------------------------------
def fit_term(rho, hloc, D, dt, cond=1e-9):
    """Solve  min_a || Delta + i A |psi> ||^2  with A = sum_I a_I sigma_I (odd-Y Pauli strings).

    Delta = (|psi'> - |psi>)/dt,  |psi'> = exp(-dt h)|psi> / sqrt(c),  c = <psi|exp(-2 dt h)|psi>.
    Everything is computed from the reduced density matrix rho of the domain.

    Returns (a, labels, eps, delta2) with eps = residual / <Delta|Delta> in [0, 1].
    """
    labels, T = odd_y_strings(D)
    E = expm(-dt * hloc)
    c = float(np.real(np.trace(rho @ E @ E)))
    sc = np.sqrt(c)
    delta2 = float((2.0 - 2.0 * np.real(np.trace(rho @ E)) / sc) / dt**2)
    # z_I = <Delta|sigma_I|psi> = (Tr(rho E sigma_I)/sc - Tr(rho sigma_I)) / dt
    G = rho @ E
    tr_E_sigma = np.einsum("ab,nba->n", G, T)
    tr_sigma = np.einsum("ab,nba->n", rho, T)
    z = (tr_E_sigma / sc - tr_sigma) / dt
    # S_IJ = Tr(rho sigma_I sigma_J) = <sigma_I rho^(1/2), sigma_J rho^(1/2)>_F ; need Re S
    w, U = eigh((rho + rho.conj().T) / 2)
    sqrt_rho = (U * np.sqrt(np.clip(w, 0, None))) @ U.conj().T
    V = np.matmul(T, sqrt_rho).reshape(len(labels), -1)  # rows: vec(sigma_I sqrt_rho)
    ReS = V.real @ V.real.T + V.imag @ V.imag.T
    a, *_ = lstsq(ReS, z.imag, cond=cond)
    resid = delta2 - float(a @ z.imag)
    # The component of Delta along |psi> (a norm change) cannot be produced by a unitary
    # generated by an odd-Y A, so it is a constant offset of the residual. Remove it:
    p = float((np.real(np.trace(rho @ E)) / sc - 1.0) / dt)
    delta_perp2 = delta2 - p**2
    resid_perp = resid - p**2
    eps = max(resid_perp, 0.0) / delta_perp2 if delta_perp2 > 1e-12 else 0.0
    return a, labels, float(eps), delta_perp2


def generator_matrix(a, D):
    _, T = odd_y_strings(D)
    return np.tensordot(a, T, axes=(0, 0))


# ----------------------------------------------------------------------------
# State updates (numpy engine) and the full QITE loop
# ----------------------------------------------------------------------------
def apply_local(U, sv, sites, N):
    D = len(sites)
    t = sv.reshape((2,) * N)
    ax = [N - 1 - s for s in reversed(sites)]
    t = np.moveaxis(t, ax, list(range(D)))
    shp = t.shape
    t = (U @ t.reshape(2**D, -1)).reshape(shp)
    t = np.moveaxis(t, list(range(D)), ax)
    return t.reshape(-1)


def terms_list(N):
    """Update order: all ZZ bonds, then all X fields."""
    return [("zz", i) for i in range(N)] + [("x", i) for i in range(N)]


def make_aer_runner():
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import UnitaryGate
    from qiskit_aer import AerSimulator

    backend = AerSimulator(method="statevector")

    def run(U, sv, sites, N):
        qc = QuantumCircuit(N)
        qc.set_statevector(sv)
        qc.append(UnitaryGate(U), list(sites))
        qc.save_statevector()
        tqc = transpile(qc, backend, optimization_level=0)
        return np.asarray(backend.run(tqc).result().get_statevector(tqc))

    return run


def qite_run(N, g, D, dt, steps, engine="numpy", J=1.0, psi0=None, aer_runner=None):
    """QITE with domain size D (max(D, support) is used for each term).

    engine 'numpy' applies the unitary directly; 'aer' sends it through Qiskit Aer.
    Returns dict with energies per step, mean/max residual eps, final state.
    """
    sv = (np.ones(2**N, dtype=complex) / np.sqrt(2**N)) if psi0 is None else psi0.astype(complex)
    energies = [energy_expectation(sv.real, N, g, J)]
    eps_log = []
    for _ in range(steps):
        step_eps = []
        for kind, i0 in terms_list(N):
            w = 2 if kind == "zz" else 1
            Dd = max(D, w)
            sites = domain_sites(kind, Dd, i0, N)
            hloc = term_matrix(kind, Dd, term_position(kind, Dd), g, J)
            rho = reduced_density(sv, N, sites)
            a, _, eps, _ = fit_term(rho, hloc, Dd, dt)
            U = expm(-1j * dt * generator_matrix(a, Dd))
            if engine == "aer":
                sv = aer_runner(U, sv, sites, N)
            else:
                sv = apply_local(U, sv, sites, N)
            step_eps.append(eps)
        eps_log.append((float(np.mean(step_eps)), float(np.max(step_eps))))
        energies.append(float(np.real(np.vdot(sv, _H_dense_apply(sv, N, g, J)))))
    return {"energies": energies, "eps": eps_log, "state": sv}


def _H_dense_apply(sv, N, g, J):
    diag = _zz_diag(N, J)
    return apply_H(sv, N, g, J, diag)


def trotter_reference(N, g, dt, steps, J=1.0):
    """Exact (non-local-unitary) normalised imaginary-time step per term, same ordering."""
    sv = np.ones(2**N, dtype=complex) / np.sqrt(2**N)
    energies = [energy_expectation(sv.real, N, g, J)]
    for _ in range(steps):
        for kind, i0 in terms_list(N):
            w = 2 if kind == "zz" else 1
            sites = [(i0 + k) % N for k in range(w)]
            hloc = term_matrix(kind, w, 0, g, J)
            sv = apply_local(expm(-dt * hloc), sv, sites, N)
            sv = sv / np.linalg.norm(sv)
        energies.append(energy_expectation(sv.real, N, g, J))
    return {"energies": energies, "state": sv}
