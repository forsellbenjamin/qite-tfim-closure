"""Closure deficit eps(D; g) of the best local Pauli-string unitary, at the exact ground state."""
import json, time, numpy as np
from tfim import *

N = 20
DT = 0.1
GS = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
DS = [2, 3, 4, 5, 6]
out = {"N": N, "dt": DT, "g": GS, "D": DS, "eps": {}, "E0": {}, "xi_numeric": {}}

def deficit(psi, N, g, kind, D, dt):
    sites = domain_sites(kind, D, 0, N)   # translation invariant ground state: i0 = 0 is enough
    h = term_matrix(kind, D, term_position(kind, D), g)
    rho = reduced_density(psi, N, sites)
    return fit_term(rho, h, D, dt)[2]

t0 = time.time()
for g in GS:
    E0, psi = ground_state(N, g)
    out["E0"][str(g)] = E0
    # numerical correlation length from connected ZZ (algebraic prefactor r^-1/2 included)
    r = np.arange(3, 8)
    c = np.array([zz_correlator(psi, N, int(x)) for x in r])
    slope = np.polyfit(r, np.log(np.abs(c) * np.sqrt(r)), 1)[0]
    out["xi_numeric"][str(g)] = -1.0 / slope
    for kind in ("zz", "x"):
        row = {}
        for D in DS:
            if D < (2 if kind == "zz" else 1):
                continue
            row[str(D)] = deficit(psi, N, g, kind, D, DT)
        out["eps"][f"{g}|{kind}"] = row
    print(f"g={g} done  t={time.time()-t0:.0f}s  eps_zz={out['eps'][f'{g}|zz']}", flush=True)

# robustness checks at g = 2.0 and 1.5, D = 3, 4: dt dependence and finite size
chk = {"dt": {}, "N": {}}
E0, psi = ground_state(N, 2.0)
for dt in (0.02, 0.05, 0.1, 0.2):
    chk["dt"][str(dt)] = {kind: {str(D): deficit(psi, N, 2.0, kind, D, dt) for D in (3, 4)} for kind in ("zz", "x")}
for Nn in (12, 14, 16, 20):
    E0, psi = ground_state(Nn, 1.5)
    chk["N"][str(Nn)] = {kind: {str(D): deficit(psi, Nn, 1.5, kind, D, DT) for D in (3, 4)} for kind in ("zz", "x")}
out["checks"] = chk
json.dump(out, open("results/deficit.json", "w"), indent=1)
print("saved", time.time() - t0, "s")
