"""Phase coherence check: the register of qtest1.py drawn as a circuit, 8 register qubits and 1 ancilla.
A diagram only: it computes no number. Writes phase_coherence_check.png (landscape, large type)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc, FancyArrowPatch

BLUE, PURPLE, INK, GREY, RED = "#2b6cb0", "#b388ff", "#111111", "#d9d9d9", "#c53030"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(-2.2, 16.2)
ax.set_ylim(-1.6, 9.4)
ax.axis("off")

X0, X1 = 0.0, 15.6
YA = 8.2                                      # ancilla
YR = [6.9 - 0.85 * i for i in range(8)]       # q0 ... q7
YC = YR[-1] - 1.0                             # classical bit

# wires and labels
ax.plot([X0, X1], [YA, YA], color=INK, lw=2.2)
ax.text(X0 - 0.25, YA, "ancilla", ha="right", va="center", fontsize=24, style="italic")
for i, y in enumerate(YR):
    ax.plot([X0, X1], [y, y], color=INK, lw=2.2)
    ax.text(X0 - 0.25, y, f"$q_{i}$", ha="right", va="center", fontsize=26)
ax.plot([X0, X1], [YC + 0.05, YC + 0.05], color="#7a8a9a", lw=2)
ax.plot([X0, X1], [YC - 0.05, YC - 0.05], color="#7a8a9a", lw=2)
ax.text(X0 - 0.25, YC, "c", ha="right", va="center", fontsize=24)


def hgate(x, y):
    ax.add_patch(Rectangle((x - 0.42, y - 0.36), 0.84, 0.72, fc=BLUE, ec=BLUE, zorder=3))
    ax.text(x, y, "H", ha="center", va="center", fontsize=24, color="white", zorder=4, weight="bold")


# 1. load the register in equal weight, H on the ancilla
for y in [YA] + YR:
    hgate(1.0, y)
# barrier
for xb in (2.4, 10.6):
    ax.add_patch(Rectangle((xb - 0.18, YR[-1] - 0.5), 0.36, YA - YR[-1] + 1.0, fc=GREY, ec="none", zorder=1))
    ax.plot([xb, xb], [YR[-1] - 0.5, YA + 0.5], color=INK, lw=1.2, ls="--", zorder=2)

# 2. controlled U(t)
ux0, ux1 = 3.6, 9.4
ax.add_patch(Rectangle((ux0, YR[-1] - 0.42), ux1 - ux0, YR[0] - YR[-1] + 0.84, fc=PURPLE, ec=PURPLE, zorder=3))
ax.text((ux0 + ux1) / 2, (YR[0] + YR[-1]) / 2, r"$U(t)=\mathrm{diag}\,(e^{\,i\varphi_k t})$",
        ha="center", va="center", fontsize=30, zorder=4)
xc = (ux0 + ux1) / 2
ax.plot([xc, xc], [YA, YR[0] + 0.42], color=PURPLE, lw=3, zorder=2)
ax.add_patch(plt.Circle((xc, YA), 0.17, color=PURPLE, zorder=4))

# 3. H on the ancilla and measure
hgate(12.0, YA)
mx = 13.6
ax.add_patch(Rectangle((mx - 0.45, YA - 0.38), 0.9, 0.76, fc=INK, ec=INK, zorder=3))
ax.add_patch(Arc((mx, YA - 0.18), 0.6, 0.6, theta1=0, theta2=180, color="white", lw=2.2, zorder=4))
ax.plot([mx, mx + 0.25], [YA - 0.18, YA + 0.2], color="white", lw=2.2, zorder=4)
ax.add_patch(FancyArrowPatch((mx, YA - 0.4), (mx, YC + 0.1), arrowstyle="-|>", mutation_scale=22,
                             color="#7a8a9a", lw=3, zorder=2))

ax.text(7.0, 9.1, "Phase coherence check: 8 qubits + 1 ancilla", ha="center", va="center", fontsize=30)
ax.text(7.0, YC - 0.95, r"Read on the ancilla:   $2P(0)-1=\mathrm{Re}\,\langle\psi|U(t)|\psi\rangle$",
        ha="center", va="center", fontsize=26, color=RED)
fig.savefig("phase_coherence_check.png", dpi=150, bbox_inches="tight")
print("wrote phase_coherence_check.png")
