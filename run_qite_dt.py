"""Smaller imaginary-time step (numpy engine, validated against Aer at dt = 0.1) to separate Trotter bias from D."""
import json, time, numpy as np
from tfim import *

N, g = 6, 1.5
out = {"N": N, "g": g, "runs": {}}
t0 = time.time()
E0, psi0 = ground_state(N, g)
out["E0"] = E0
for dt, steps in ((0.1, 60), (0.05, 120), (0.025, 240)):
    ref = trotter_reference(N, g, dt, steps)
    rec = {"trotter_err": ref["energies"][-1] - E0,
           "trotter_fid": float(abs(np.vdot(psi0, ref["state"])) ** 2), "D": {}}
    for D in (2, 3, 4, 5):
        r = qite_run(N, g, D, dt, steps, engine="numpy")
        rec["D"][str(D)] = {"err": r["energies"][-1] - E0,
                            "fid": float(abs(np.vdot(psi0, r["state"])) ** 2)}
        print(f"dt={dt} D={D}: err={rec['D'][str(D)]['err']:.5f} fid={rec['D'][str(D)]['fid']:.5f}  "
              f"(trotter ref err={rec['trotter_err']:.5f})  t={time.time()-t0:.0f}s", flush=True)
    out["runs"][str(dt)] = rec
json.dump(out, open("results/qite_dt.json", "w"), indent=1)
print("saved")
