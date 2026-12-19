"""Analysis and figures from results/deficit.json and results/qite.json."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
d = json.load(open("results/deficit.json"))
GS, DS = d["g"], d["D"]
xi = {g: 1.0 / np.log(g) for g in GS}
cmap = plt.cm.viridis
summary = {"decay": {}, "Dstar": {}}

# ---- Figure 1: eps(D) per term and g
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, kind, title in ((axs[0], "zz", r"bond term $-JZ_iZ_{i+1}$"), (axs[1], "x", r"field term $-gX_i$")):
    for j, g in enumerate(GS):
        row = d["eps"][f"{g}|{kind}"]
        Ds = sorted(int(k) for k in row)
        ax.semilogy(Ds, [row[str(D)] for D in Ds], "o-", ms=3.5, lw=1.4, color=cmap(j / (len(GS) - 1)),
                    label=rf"$g={g}$ ($\xi\approx{xi[g]:.2f}$)")
    ax.set_xlabel("domain size $D$ (sites)")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(DS)
    ax.grid(alpha=0.25, which="both", lw=0.4)
axs[0].set_ylabel(r"closure deficit $\varepsilon(D;g)$")
axs[0].legend(fontsize=6.5, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig("figs/fig_deficit.pdf")

# ---- decay lengths: ln eps = c - D / ell, fit over D = 3..6
ell = {"zz": [], "x": []}
for kind in ("zz", "x"):
    for g in GS:
        row = d["eps"][f"{g}|{kind}"]
        Ds = np.array([D for D in DS if D >= 3])
        ys = np.log([row[str(D)] for D in Ds])
        slope, icpt = np.polyfit(Ds, ys, 1)
        ell[kind].append(-1.0 / slope)
        summary["decay"][f"{g}|{kind}"] = -1.0 / slope

def loglog_fit(xs, ys):
    (a, b), cov = np.polyfit(np.log(xs), np.log(ys), 1, cov=True)
    return a, float(np.sqrt(cov[0, 0])), b

xs_all = np.array([xi[g] for g in GS])
fits = {}
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for kind, mk, col in (("zz", "o", "#1c7ed6"), ("x", "s", "#e8590c")):
    y = np.array(ell[kind])
    ax.loglog(xs_all, y, mk, color=col, ms=5, label="bond term" if kind == "zz" else "field term")
    sel = xs_all <= 2.6          # exclude near-critical points (xi not << N = 20)
    for name, mask in (("xi<=2.6", sel), ("all", np.ones_like(sel, bool))):
        a, da, b = loglog_fit(xs_all[mask], y[mask])
        fits[f"{kind}|{name}"] = {"a": a, "da": da, "prefactor": float(np.exp(b)), "n": int(mask.sum())}
    a, da, b = loglog_fit(xs_all[sel], y[sel])
    xx = np.linspace(xs_all.min() * 0.9, xs_all.max() * 1.1, 50)
    ax.loglog(xx, np.exp(b) * xx**a, "-", color=col, lw=1)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ax.xaxis.set_major_locator(FixedLocator([0.7, 1, 2, 4])); ax.xaxis.set_major_formatter(FixedFormatter(["0.7", "1", "2", "4"])); ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1])); ax.yaxis.set_major_formatter(FixedFormatter(["0.3", "0.5", "1"])); ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel(r"correlation length $\xi=1/\ln g$")
ax.set_ylabel(r"decay length $\ell$ of $\varepsilon(D)$")
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25, which="both", lw=0.4)
fig.tight_layout()
fig.savefig("figs/fig_scaling.pdf")
summary["fits"] = fits

# ---- D*(eps0)
for thr in (1e-2, 1e-3):
    for kind in ("zz", "x"):
        rowD = []
        for g in GS:
            row = d["eps"][f"{g}|{kind}"]
            ok = [int(k) for k, v in row.items() if v < thr]
            rowD.append(min(ok) if ok else None)
        summary["Dstar"][f"{thr:g}|{kind}"] = rowD

# ---- QITE figure
q = json.load(open("results/qite.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, g in zip(axs, ("1.5", "2.0")):
    rec = q["runs"][g]
    E0 = rec["E0"]
    tau = np.arange(q["steps"] + 1) * q["dt"]
    ref = np.array(rec["trotter_ref"]) - E0
    ax.semilogy(tau, ref, "k--", lw=1.4, label="exact term steps (reference)")
    for D, col in zip(("2", "3", "4", "5"), plt.cm.viridis(np.linspace(0.05, 0.85, 4))):
        e = np.array(rec["D"][D]["energies_aer"]) - E0
        ax.semilogy(tau, e, "-", color=col, lw=1.4, label=f"QITE, $D={D}$")
    ax.set_xlabel(r"imaginary time $\tau$")
    ax.set_title(rf"$N={q['N']}$, $g={g}$, $\Delta\tau={q['dt']}$", fontsize=10)
    ax.grid(alpha=0.25, which="both", lw=0.4)
axs[0].set_ylabel(r"energy error $E(\tau)-E_0$")
axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("figs/fig_qite.pdf")

# ---- QITE table numbers
tab = {}
for g in ("1.5", "2.0"):
    rec = q["runs"][g]
    tab[g] = {"E0": rec["E0"], "trotter_final_err": rec["trotter_ref"][-1] - rec["E0"],
              "D": {D: {"err": v["E_final"] - rec["E0"], "fid": v["final_fidelity_with_ED_ground"],
                        "maxdiff": v["max_abs_diff_aer_numpy"]} for D, v in rec["D"].items()}}
summary["qite"] = tab
json.dump(summary, open("results/summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
