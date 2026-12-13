"""GIF of the Riemann register (qtest1.py): 256 zeros as phases e^(i gamma_k t) on the unit circle, and the
Hadamard test reading C(t) = Re <psi|U(t)|psi> = (1/N) sum_k cos(gamma_k t) as t = log x runs.
Left: every mode as a point on the unit circle, with the mean phasor <psi|U(t)|psi>.
Right: C(t) traced as t advances; grey lines at t = log n for the prime powers n.
Reads the first 256 zeta zeros (mpmath, as make_gammas.py). Writes riemann_register.gif and riemann_register_data.csv.
"""
import csv
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

N = 256
mp.mp.dps = 20
try:
    g = np.load("erh_zeros.npz")["zeta_first_N"][:N]
except Exception:
    g = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, N + 1)])

t_end = np.log(32.5)
ts = np.linspace(0.3, t_end, 1600)
C = np.cos(np.outer(ts, g)).mean(axis=1)
ppow = [n for n in range(2, 33) if any(n == q ** k for q in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] for k in range(1, 6))]

with open("riemann_register_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t_log_x", "x", "C_t"])
    for t, c in zip(ts, C):
        w.writerow([t, np.exp(t), c])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1, 1.6]))
th = np.linspace(0, 2 * np.pi, 300)
a1.plot(np.cos(th), np.sin(th), color="0.8", lw=1)
dots = a1.scatter([], [], s=9, color="#2b6cb0")
arrow = a1.plot([], [], color="#c53030", lw=2.5)[0]
a1.set_xlim(-1.15, 1.15); a1.set_ylim(-1.15, 1.15); a1.set_aspect("equal")
a1.set_xticks([]); a1.set_yticks([])
a1.set_title("256 zeros as phases e^(iγt)", fontsize=11)
for n in ppow:
    a2.axvline(np.log(n), color="0.85", lw=0.8, zorder=0)
line = a2.plot([], [], color="#c53030", lw=1.4)[0]
a2.set_xlim(ts[0], t_end)
a2.set_ylim(C[ts > 0.5].min() * 1.1, max(0.12, C[ts > 0.5].max() * 1.1))
a2.set_xlabel("t = log x"); a2.set_ylabel("Re⟨ψ|U(t)|ψ⟩")
a2.set_title("Ancilla reading: dips at prime powers", fontsize=11)
fig.suptitle("Riemann register: 8 qubits + 1 ancilla", fontsize=12)
fig.tight_layout()

frames = np.linspace(0, len(ts) - 1, 150).astype(int)


def draw(i):
    t = ts[i]
    z = np.exp(1j * g * t)
    dots.set_offsets(np.c_[z.real, z.imag])
    m = z.mean()
    arrow.set_data([0, m.real], [0, m.imag])
    line.set_data(ts[:i + 1], C[:i + 1])
    return dots, arrow, line


anim = FuncAnimation(fig, draw, frames=frames, blit=False)
anim.save("riemann_register.gif", writer=PillowWriter(fps=15), dpi=90)
print("wrote riemann_register.gif and riemann_register_data.csv")
