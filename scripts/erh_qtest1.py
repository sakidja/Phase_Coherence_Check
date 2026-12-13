"""Extended Riemann hypothesis register, the qtest1.py construction applied to a Dedekind zeta function.

Field K = Q(i). Its Dedekind zeta factors as zeta_K(s) = zeta(s) L(s, chi_-4), so the zeros of zeta_K
are the zeros of zeta together with the zeros of L(s, chi_-4).

Register: 8 system qubits hold the first 2**8 = 256 zeros of zeta_K in equal weight, 1 ancilla.
Hadamard test: Re <psi| U(t) |psi>, U = diag(exp(i gamma_n t)), read on the ancilla in X at t = log n.
The explicit formula for zeta_K predicts
    Re <psi|U(log n)|psi>  ~  -(T / (2 pi N)) Lambda_K(n) / sqrt(n),
with Lambda_K(n) = sum of log N(P) over the prime ideals P and k >= 1 with N(P)^k = n. In Q(i):
    p = 2                 one prime ideal of norm 2 (ramified):  Lambda_K(2^k)  = log 2
    p = 1 mod 4           two prime ideals of norm p (split):     Lambda_K(p^k)  = 2 log p
    p = 3 mod 4           one prime ideal of norm p^2 (inert):    Lambda_K(p^2k) = 2 log p, Lambda_K(p^odd) = 0
For comparison the same test is run on the zeros of zeta alone (qtest1.py), whose prediction uses Lambda(n).

Usage: python erh_qtest1.py          writes erh_qtest1_rows.csv (every row: n, factorisation, exact, sampled, predicted)
                                     and erh_zeros.npz (the zeros used)
"""
import csv
import numpy as np
import mpmath as mp
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

NQ = 8
N = 2 ** NQ
SHOTS = 20000
rng = np.random.default_rng(1)
mp.mp.dps = 20


# ---- zeros of L(s, chi_-4) on the line: sign changes of the real function Z(t) ----
def theta_chi4(t):
    # completed L for the odd character mod 4: (4/pi)^((s+1)/2) Gamma((s+1)/2) L(s, chi_-4); root number 1
    return mp.im(mp.loggamma(mp.mpf(3) / 4 + 0.5j * t)) + 0.5 * t * mp.log(mp.mpf(4) / mp.pi)


def Z_chi4(t):
    return mp.re(mp.exp(1j * theta_chi4(t)) * mp.dirichlet(mp.mpf(0.5) + 1j * t, [0, 1, 0, -1]))


def zeros_chi4(tmax, step=0.05):
    ts = np.arange(0.5, tmax, step)
    zs = [Z_chi4(t) for t in ts]
    out = []
    for i in range(len(ts) - 1):
        if zs[i] * zs[i + 1] < 0:
            out.append(float(mp.findroot(Z_chi4, (ts[i], ts[i + 1]), solver="anderson")))
    return np.array(out)


def zeros_zeta(tmax):
    out, n = [], 1
    while True:
        g = float(mp.im(mp.zetazero(n)))
        if g > tmax:
            return np.array(out)
        out.append(g)
        n += 1


TMAX = 240.0
gz_first = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, N + 1)])   # gammas.npy[:N] of qtest1.py
gz = gz_first[gz_first < TMAX]
gl = zeros_chi4(TMAX)
gK = np.sort(np.concatenate([gz, gl]))
print(f"zeros below {TMAX}: zeta {len(gz)}, L(s, chi_-4) {len(gl)}, zeta_K {len(gK)}")
assert len(gK) >= N
np.savez("erh_zeros.npz", zeta_first_N=gz_first, chi4=gl, zetaK=gK)


def hadamard_test(gam, t):
    qc = QuantumCircuit(NQ + 1)
    anc = NQ
    qc.h(range(NQ))
    qc.h(anc)
    phases = np.concatenate([np.ones(len(gam)), np.exp(1j * gam * t)])
    qc.append(UnitaryGate(np.diag(phases)), range(NQ + 1))
    qc.h(anc)
    p0 = Statevector(qc).probabilities([anc])[0]
    return 2 * p0 - 1, 2 * rng.binomial(SHOTS, p0) / SHOTS - 1


def prime_power(n):
    for q in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]:
        m, k = n, 0
        while m % q == 0:
            m //= q
            k += 1
        if m == 1:
            return q, k
    return None, 0


def Lambda(n):
    p, k = prime_power(n)
    return np.log(p) if p else 0.0


def Lambda_K(n):
    p, k = prime_power(n)
    if not p:
        return 0.0
    if p == 2:
        return np.log(2)
    if p % 4 == 1:
        return 2 * np.log(p)
    return 2 * np.log(p) if k % 2 == 0 else 0.0


def kind(n):
    p, k = prime_power(n)
    if not p:
        return "not a prime power"
    return {2: "ramified"}.get(p, "split" if p % 4 == 1 else "inert")


rows = []
for label, gam_all, lam in [("zeta_K, K = Q(i)", gK, Lambda_K), ("zeta alone (qtest1.py)", gz_first, Lambda)]:
    gam = gam_all[:N] if len(gam_all) >= N else None
    if gam is None:
        print(f"\n{label}: only {len(gam_all)} zeros below {TMAX}, fewer than {N}; skipped")
        continue
    T = gam[-1]
    print(f"\n{label}: {NQ} system qubits + 1 ancilla, {N} zeros, T = {T:.2f}, {SHOTS} shots;"
          f" background rms expected {1/np.sqrt(2*N):.4f}")
    print("n     prime power   in Q(i)              exact    sampled   predicted")
    for n in [2, 3, 4, 5, 7, 8, 9, 11, 13, 17, 25, 27, 29, 49, 6, 10, 12]:
        p, k = prime_power(n)
        pred = -(T / (2 * np.pi * N)) * lam(n) / np.sqrt(n)
        ex, sa = hadamard_test(gam, np.log(n))
        pp = f"{p}^{k}" if p else "none"
        print(f"{n:<5d} {pp:13s} {kind(n):20s} {ex:8.4f} {sa:9.4f} {pred:10.4f}")
        rows.append(dict(register=label, n=n, prime_power=pp, kind_in_Qi=kind(n), T=T,
                         exact=ex, sampled=sa, predicted=pred))

with open("erh_qtest1_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\nwrote erh_qtest1_rows.csv and erh_zeros.npz")
