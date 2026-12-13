"""Phase coherence check: one figure per problem, four panels each, drawn from the raw output of the register scripts.

  (a) Register: the probabilities |a_k|^2 over the basis states; the N modes carry 1/N, the padding states 0, sum 1.
  (b) Unitary: the eigenvalues exp(i phi_k t) of U(t) at one time t; every one lies on the unit circle |z| = 1.
  (c) Quantum output: the ancilla readout from SHOTS measurements against the exact Re<psi|U(t)|psi>.
  (d) Phase coherence check: extended Riemann, readout against -(T/2piN) Lambda_K(n)/sqrt(n);
      transference family, running count of modes held at phase 1 against time samples, locking onto the prediction.

Inputs (from erh_qtest1.py and transference_qtest3.py): erh_qtest1_rows.csv, erh_zeros.npz,
transference_rows.csv, transference_freqs.npz.
Outputs: pcc_extended_riemann.png, pcc_schanuel.png, pcc_padic_schanuel.png, pcc_leopoldt.png, pcc_odd_zeta.png

Usage: python plot_phase_coherence2.py
"""
import csv
from collections import OrderedDict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 17, "axes.titlesize": 20, "axes.labelsize": 18,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14})
CTRL, TEST = "#1f5fa8", "#c4452f"


def panel_register(ax, regs):
    """regs: list of (label, N, nq, colour)"""
    for lab, N, nq, col in regs:
        p = np.zeros(2 ** nq)
        p[:N] = 1.0 / N
        ax.step(np.arange(2 ** nq), p, where="mid", color=col, lw=2,
                label=rf"{lab}: $N$ = {N} of $2^{{{nq}}}$, $\Sigma|a_k|^2$ = {p.sum():.12f}")
    ax.set_xlim(0, max(2 ** nq for _, _, nq, _ in regs) - 1)
    ax.set_ylim(0, 1.25 * max(1.0 / N for _, N, _, _ in regs))
    ax.set_xlabel("basis state $k$")
    ax.set_ylabel(r"$|a_k|^2$")
    ax.set_title("(a) Normalized register")
    ax.legend(loc="upper right")


def panel_unitary(ax, sets):
    """sets: list of (label, phases phi_k t, colour)"""
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="0.6", lw=1.2)
    for lab, ph, col in sets:
        z = np.exp(1j * ph)
        dev = np.abs(np.abs(z) - 1).max()
        ax.plot(z.real, z.imag, "o", ms=6, color=col, alpha=0.75, label=rf"{lab}: max$\,||z|-1|$ = {dev:.0e}")
    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("Re $z$")
    ax.set_ylabel("Im $z$")
    ax.set_title(r"(b) Unitary: eigenvalues of $U(t)$ on $|z| = 1$")
    ax.legend(loc="lower left", fontsize=12)


def panel_output(ax, sets, shots):
    """sets: list of (label, exact, sampled, colour)"""
    lo = min(min(e.min(), s.min()) for _, e, s, _ in sets)
    hi = max(max(e.max(), s.max()) for _, e, s, _ in sets)
    pad = 0.05 * (hi - lo)
    for lab, e, s, col in sets:
        ax.plot(e, s, "o", ms=4 if len(e) > 100 else 10, color=col, alpha=0.5 if len(e) > 100 else 0.9, label=lab)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.4)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(r"exact Re$\langle\psi|U(t)|\psi\rangle$")
    ax.set_ylabel(f"ancilla, {shots} shots: $2P(0) - 1$")
    ax.set_title("(c) Quantum output on the ancilla")
    ax.legend(loc="upper left")


# ---------------- extended Riemann ----------------
rows = [r for r in csv.DictReader(open("erh_qtest1_rows.csv")) if r["register"].startswith("zeta_K")]
gam = np.load("erh_zeros.npz")["zetaK"][:256]
nq = 8
t_snap = np.log(5)
fig, axs = plt.subplots(2, 2, figsize=(20, 15))
panel_register(axs[0, 0], [(r"$\zeta_K$ zeros", 256, nq, CTRL)])
panel_unitary(axs[0, 1], [(rf"$t = \log 5$", gam * t_snap, CTRL)])
ex = np.array([float(r["exact"]) for r in rows])
sa = np.array([float(r["sampled"]) for r in rows])
panel_output(axs[1, 0], [(r"$t = \log n$, 17 values of $n$", ex, sa, CTRL)], 20000)
ax = axs[1, 1]
style = {"split": ("o", "#1f5fa8", "split, p = 1 mod 4"), "inert": ("s", "#c4452f", "inert, p = 3 mod 4"),
         "ramified": ("D", "#2e8b57", "ramified, p = 2"), "not a prime power": ("^", "#7a7a7a", "not a prime power")}
allv = []
for kind, (mk, col, lab) in style.items():
    sel = [r for r in rows if r["kind_in_Qi"] == kind]
    x = np.array([float(r["predicted"]) for r in sel])
    y = np.array([float(r["exact"]) for r in sel])
    allv += list(x) + list(y)
    ax.plot(x, y, mk, ms=13, color=col, label=lab, ls="none")
lo, hi = min(allv) - 0.02, max(allv) + 0.02
ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="readout = prediction")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel(r"prediction $-(T/2\pi N)\,\Lambda_K(n)/\sqrt{n}$")
ax.set_ylabel(r"readout Re$\langle\psi|U(\log n)|\psi\rangle$")
ax.set_title("(d) Phase coherence check")
ax.legend(loc="upper left")
fig.suptitle(r"Extended Riemann, $K = \mathbb{Q}(i)$: 8 qubits + 1 ancilla", fontsize=24)
fig.tight_layout()
fig.savefig("pcc_extended_riemann.png", dpi=130)
plt.close(fig)
print("wrote pcc_extended_riemann.png")

# ---------------- transference family ----------------
cases = OrderedDict()
for r in csv.DictReader(open("transference_rows.csv")):
    c = cases.setdefault(r["case"], dict(t=[], C=[], S=[], N=int(r["modes"]), q=int(r["qubits"]),
                                         pred=float(r["zero_modes_predicted"]), shots=int(r["shots"])))
    c["t"].append(float(r["t"]))
    c["C"].append(float(r["C"]))
    c["S"].append(float(r["C_sampled"]))
fz = np.load("transference_freqs.npz")
k = 0
while f"freq{k}" in fz:
    cases[str(fz[f"name{k}"])]["f"] = fz[f"freq{k}"]
    k += 1

for prefix, fname, title in [("Schanuel", "pcc_schanuel.png", "Schanuel"),
                             ("p adic Schanuel", "pcc_padic_schanuel.png", "p adic Schanuel"),
                             ("Leopoldt", "pcc_leopoldt.png", "Leopoldt"),
                             ("odd zeta", "pcc_odd_zeta.png", "Odd zeta values")]:
    sel = [(k_, v) for k_, v in cases.items() if k_.startswith(prefix + " ")]
    lab = {k_: ("control" if "control" in k_ else "test") for k_, _ in sel}
    col = {k_: (CTRL if "control" in k_ else TEST) for k_, _ in sel}
    fig, axs = plt.subplots(2, 2, figsize=(20, 15))
    panel_register(axs[0, 0], [(lab[k_], v["N"], v["q"], col[k_]) for k_, v in sel])
    panel_unitary(axs[0, 1], [(rf"{lab[k_]}, $t$ = {v['t'][0]:.4g}", 2 * np.pi * v["f"] * v["t"][0], col[k_])
                              for k_, v in reversed(sel)])          # control drawn last, on top
    panel_output(axs[1, 0], [(lab[k_], np.array(v["C"]), np.array(v["S"]), col[k_]) for k_, v in sel],
                 sel[0][1]["shots"])
    ax = axs[1, 1]
    ymax = 0
    for k_, v in sel:
        C = np.array(v["C"])
        run = np.cumsum(C) / np.arange(1, len(C) + 1) * v["N"]
        ax.plot(np.arange(1, len(C) + 1), run, color=col[k_], lw=2.2,
                label=f"{lab[k_]}: {v['q']}+1 qubits, predicted {v['pred']:g}")
        ax.axhline(v["pred"], color=col[k_], ls="--", lw=1.5)
        ymax = max(ymax, v["pred"], np.percentile(run[len(run) // 10:], 99))
    ax.set_xscale("log")
    ax.set_xlim(10, max(len(v["C"]) for _, v in sel))
    ax.set_ylim(-1, ymax + 2)
    ax.set_xlabel("time samples")
    ax.set_ylabel(r"modes held at phase 1, $N\,\overline{C(t)}$")
    ax.set_title("(d) Phase coherence check")
    ax.legend(loc="upper right")
    names = "; ".join(" ".join(k_.replace(prefix + " ", "").split()) for k_, _ in sel)
    fig.suptitle(f"{title}\n{names}", fontsize=21)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print("wrote", fname)
