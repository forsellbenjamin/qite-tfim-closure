"""QITE imaginary-time evolution (Qiskit Aer engine) on the periodic TFIM, N = 6."""
import json, time, numpy as np
from tfim import *

N, DT, STEPS = 6, 0.1, 60
out = {"N": N, "dt": DT, "steps": STEPS, "runs": {}}
t0 = time.time()
aer = make_aer_runner()
for g in (1.5, 2.0):
    E0, psi0 = ground_state(N, g)
    ref = trotter_reference(N, g, DT, STEPS)
    rec = {"E0": E0, "trotter_ref": ref["energies"], "D": {}}
    for D in (2, 3, 4, 5):
        r_aer = qite_run(N, g, D, DT, STEPS, engine="aer", aer_runner=aer)
        r_np = qite_run(N, g, D, DT, STEPS, engine="numpy")
        overlap = abs(np.vdot(r_aer["state"], r_np["state"]))
        maxdiff = float(np.max(np.abs(r_aer["state"] - r_np["state"])))
        fid = float(abs(np.vdot(psi0, r_aer["state"])) ** 2)
        rec["D"][str(D)] = {
            "energies_aer": r_aer["energies"], "energies_numpy": r_np["energies"],
            "eps_mean_max": r_aer["eps"], "overlap_aer_numpy": float(overlap),
            "max_abs_diff_aer_numpy": maxdiff, "final_fidelity_with_ED_ground": fid,
            "E_final": r_aer["energies"][-1],
        }
        print(f"g={g} D={D}: E_final={r_aer['energies'][-1]:.8f} (E0={E0:.8f}, trotter={ref['energies'][-1]:.8f}) "
              f"fid={fid:.6f} aer-vs-numpy maxdiff={maxdiff:.1e}  t={time.time()-t0:.0f}s", flush=True)
    out["runs"][str(g)] = rec
json.dump(out, open("results/qite.json", "w"), indent=1)
print("saved", time.time() - t0, "s")
