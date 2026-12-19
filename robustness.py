"""Sensitivity of the fitted exponent a (ell ~ xi^a) to the D-window and fit range; writes results/robustness.json."""
import json, numpy as np
d = json.load(open("results/deficit.json")); GS = d["g"]; xi = np.array([1 / np.log(g) for g in GS])
def ells(kind, Dmin):
    out = []
    for g in GS:
        row = d["eps"][f"{g}|{kind}"]; Ds = np.array([D for D in d["D"] if D >= Dmin])
        out.append(-1 / np.polyfit(Ds, np.log([row[str(D)] for D in Ds]), 1)[0])
    return np.array(out)
res = {}
for kind in ("zz", "x"):
    for Dmin in (2, 3, 4):
        l = ells(kind, Dmin)
        for name, mask in (("xi<=2.6", xi <= 2.6), ("all", np.ones(len(xi), bool))):
            (a, b), cov = np.polyfit(np.log(xi[mask]), np.log(l[mask]), 1, cov=True)
            res[f"{kind}|Dmin={Dmin}|{name}"] = (round(float(a), 3), round(float(np.sqrt(cov[0, 0])), 3))
        lin = np.polyfit(xi, l, 1); rl = np.sqrt(np.mean((np.log(np.polyval(lin, xi)) - np.log(l)) ** 2))
        pw = np.polyfit(np.log(xi), np.log(l), 1); rp = np.sqrt(np.mean((np.polyval(pw, np.log(xi)) - np.log(l)) ** 2))
        res[f"{kind}|Dmin={Dmin}|rms_log_resid"] = {"affine": round(float(rl), 3), "power": round(float(rp), 3)}
json.dump(res, open("results/robustness.json", "w"), indent=1)
print(json.dumps(res, indent=1))
