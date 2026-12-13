"""Transference register: the qtest1.py construction applied to the rank in Schanuel, p adic Schanuel,
Leopoldt and the odd zeta values.

Object. A register whose basis states |m> are integer vectors m in the box {-R, ..., R}^n, all with the same
amplitude 1/sqrt(N), N = (2R + 1)^n (the remaining basis states of the qubits carry amplitude 0).
Operation. U(t) = diag(exp(2 pi i f(m) t)): each mode m carries the frequency f(m).
Readout. Hadamard test with one ancilla: C(t) = Re <psi| U(t) |psi> = (1/N) sum_m cos(2 pi f(m) t).
A mode with f(m) = 0 keeps phase 1 for every t; every other mode dephases. The time average of C(t) is
the fraction of modes with f(m) = 0, i.e. (number of integer relations in the box) / N.

    complex Schanuel     f(m) = sum_i m_i z_i, z_i complex logarithms (real here);  relation <=> rational rank drops
    p adic Schanuel      f(m) = (sum_i m_i log_p(u_i) mod p^K) / p^K;  the additive character of Q_p
    Leopoldt             f(m) = sum_sigma c_sigma (sum_j m_j log_p sigma(eps_j) mod p^K) / p^K over the four embeddings
                         of Q(sqrt 2, sqrt 3) into Q_73;  relation <=> the p adic regulator loses rank
    odd zeta values      f(m) = sum_i m_i z_i with z = (zeta(3), zeta(5), pi^3, pi^5); control pi^2 = 6 zeta(2)

Each case has a control with one planted relation (the register must find it) beside the test tuple.
rank = n - dim(relation lattice); a relation lattice of dimension 1 spanned by m* gives 2 floor(R / |m*|_inf) + 1
zero modes in the box (m = 0 included); none gives exactly 1 (m = 0 only).

Usage: python transference_qtest4.py      writes transference_rows.csv (every case and every t sample: exact readout and
                                         the readout from SHOTS ancilla measurements) and transference_freqs.npz (the
                                         frequencies f(m) of every case, for the eigenvalues of U(t))
"""
import csv
import itertools
import numpy as np
import mpmath as mp
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

rng = np.random.default_rng(1)
SHOTS = 20000                 # ancilla measurements per time sample
FREQS = {}
SIGMA = 0.1                   # target spread of the zero mode count. The modes m and -m carry the same cosine, so
                              # the N cosines come in N / 2 equal pairs; averaged over NT random t the count has
                              # spread sqrt(N / NT), so NT = N / SIGMA^2
mp.mp.dps = 40


def register(n, R):
    ms = np.array(list(itertools.product(range(-R, R + 1), repeat=n)))
    nq = int(np.ceil(np.log2(len(ms))))
    return ms, nq


PREP = {}


def hadamard_test(freq, nq, t):
    """exact Re <psi|U(t)|psi> from the circuit; psi has equal weight on the len(freq) modes.
    Circuit: prepare psi on qubits 0..nq-1, H on the ancilla (qubit nq), controlled U(t) = diag(exp(2 pi i f t)),
    H on the ancilla, read the ancilla. The controlled diagonal is applied as its exact operator."""
    dim = 2 ** nq
    key = (nq, len(freq))
    if key not in PREP:                     # the prepared state does not depend on t: build it once per register
        amp = np.zeros(dim, dtype=complex)
        amp[:len(freq)] = 1 / np.sqrt(len(freq))
        prep = QuantumCircuit(nq + 1)
        prep.initialize(amp, range(nq))
        prep.h(nq)
        PREP[key] = Statevector(prep)
    ph = np.ones(dim, dtype=complex)
    ph[:len(freq)] = np.exp(2j * np.pi * freq * t)
    cu = Operator(np.diag(np.concatenate([np.ones(dim), ph])))      # ancilla 0: identity, ancilla 1: U(t)
    hh = QuantumCircuit(nq + 1)
    hh.h(nq)
    sv = PREP[key].evolve(cu).evolve(hh)
    p0 = sv.probabilities([nq])[0]
    return 2 * p0 - 1


def run_case(name, freq, ms, nq, tmax, predicted_zero, rows):
    NT = max(200, int(np.ceil(len(freq) / SIGMA ** 2)))
    ts = rng.uniform(0, tmax, NT)
    cs = np.array([hadamard_test(freq, nq, t) for t in ts])
    sampled = 2 * rng.binomial(SHOTS, (1 + cs) / 2) / SHOTS - 1      # SHOTS measurements of the ancilla
    k = len(FREQS) // 2
    FREQS[f"freq{k}"] = freq
    FREQS[f"name{k}"] = np.array(name)
    avg = cs.mean()
    zero_count = avg * len(freq)
    n = ms.shape[1]
    print(f"{name:52s} modes {len(freq):5d}  qubits {nq}+1  <C> = {avg:.5f}  zero modes = {zero_count:6.2f}"
          f"  predicted {predicted_zero}  (NT {NT}, spread {np.sqrt(len(freq) / NT):.2f})")
    for t, c, cs_ in zip(ts, cs, sampled):
        rows.append(dict(case=name, n=n, modes=len(freq), qubits=nq, t=t, C=c, C_sampled=cs_, shots=SHOTS, mean_C=avg,
                         zero_modes_read=zero_count, zero_modes_predicted=predicted_zero))
    return zero_count


def zcount(R, mstar):
    return 2 * (R // max(abs(x) for x in mstar)) + 1


rows = []

# ---------------- complex Schanuel: rational rank of logarithms ----------------
print("== Schanuel (complex): f(m) = sum m_i log a_i")
R = 2
ms, nq = register(3, R)
for name, a, mstar in [("control: log 2, log 3, log 6 (6 = 2 x 3)", [2, 3, 6], (1, 1, -1)),
                       ("test:    log 2, log 3, log 5", [2, 3, 5], None)]:
    z = np.array([float(mp.log(x)) for x in a])
    freq = ms @ z
    run_case("Schanuel " + name, freq, ms, nq, 2000.0, zcount(R, mstar) if mstar else 1, rows)


# ---------------- p adic logarithm mod p^K ----------------
def logp(u, p, K):
    """p adic log of u in 1 + p Z_p, as an integer mod p^K (series to enough terms)"""
    mod = p ** (K + 10)
    x = (u - 1) % mod
    # series sum (-1)^(k+1) x^k / k in Z_p, x divisible by p
    s = 0
    xn = 1
    for k in range(1, 6 * K + 20):
        xn = (xn * x) % mod
        vk = 0
        kk = k
        while kk % p == 0:
            kk //= p
            vk += 1
        term = xn // (p ** vk)          # x^k is divisible by p^k, so p^vk divides it
        term = term * pow(kk, -1, mod) % mod
        s = (s + (term if k % 2 else -term)) % mod
    return s % (p ** K)


print("\n== p adic Schanuel: f(m) = (sum m_i log_p u_i mod p^K) / p^K,  p = 5, K = 12")
p, K = 5, 12
for name, us, mstar in [("control: 6, 11, 66 (66 = 6 x 11)", [6, 11, 66], (1, 1, -1)),
                        ("test:    6, 11, 16", [6, 11, 16], None)]:
    L = np.array([logp(u, p, K) for u in us], dtype=object)
    val = np.array([int(np.dot(m, L)) % p ** K for m in ms], dtype=float)
    freq = val / p ** K
    run_case("p adic Schanuel " + name, freq, ms, nq, 1.0e9, zcount(R, mstar) if mstar else 1, rows)


# ---------------- Leopoldt: Q(sqrt2, sqrt3) in Q_73 ----------------
def sqrt_mod(a, p, K):
    r = next(x for x in range(p) if (x * x - a) % p == 0)
    mod = p
    for _ in range(K + 5):
        mod *= p
        r = (r - (r * r - a) * pow(2 * r, -1, mod)) % mod
    return r % p ** (K + 5)


print("\n== Leopoldt: p adic regulator of Q(sqrt 2, sqrt 3), p = 73, K = 8")
p, K = 73, 8
M = p ** (K + 5)
s2, s3 = sqrt_mod(2, p, K), sqrt_mod(3, p, K)
embs = [(e2 * s2 % M, e3 * s3 % M) for e2 in (1, -1) for e3 in (1, -1)]
units = {"1 + sqrt2": lambda a, b: (1 + a) % M, "2 + sqrt3": lambda a, b: (2 + b) % M,
         "5 + 2 sqrt6": lambda a, b: (5 + 2 * a * b) % M,
         "(1 + sqrt2)(2 + sqrt3)": lambda a, b: (1 + a) * (2 + b) % M}


def Lrow(f):
    return [logp(pow(f(a, b), p - 1, M), p, K) for a, b in embs]   # u^(p-1) lies in 1 + p Z_p


c = rng.integers(1, p ** K, size=4)
for name, keys, mstar in [("control: 1+sqrt2, 2+sqrt3, (1+sqrt2)(2+sqrt3)",
                           ["1 + sqrt2", "2 + sqrt3", "(1 + sqrt2)(2 + sqrt3)"], (1, 1, -1)),
                          ("test:    1+sqrt2, 2+sqrt3, 5+2sqrt6", ["1 + sqrt2", "2 + sqrt3", "5 + 2 sqrt6"], None)]:
    Lm = np.array([Lrow(units[k]) for k in keys], dtype=object)       # 3 units x 4 embeddings
    vals = []
    for m in ms:
        v = [int(np.dot(m, Lm[:, s])) % p ** K for s in range(4)]
        vals.append(sum(int(ci) * vi for ci, vi in zip(c, v)) % p ** K)
    freq = np.array(vals, dtype=float) / p ** K
    # the column relation sum_sigma log_p sigma(eps) = log_p N(eps) = 0 holds for every unit (rank <= 3 of 4)
    colsum = [sum(int(x) for x in row) % p ** K for row in Lm]
    print(f"   column sums over the 4 embeddings (log_p of the norm, must be 0): {colsum}")
    run_case("Leopoldt " + name, freq, ms, nq, 1.0e9, zcount(R, mstar) if mstar else 1, rows)

# ---------------- odd zeta values ----------------
print("\n== odd zeta values: f(m) = sum m_i z_i")
R = 2
# control: pi^2 = 6 zeta(2), the planted relation m* = (1, -6) needs |m|_inf = 6, so the box has R = 6
ms2, nq2 = register(2, 6)
freq = ms2 @ np.array([float(mp.pi ** 2), float(mp.zeta(2))])
run_case("odd zeta control: pi^2, zeta(2), R = 6 (m* = (1, -6))", freq, ms2, nq2, 2.0e6, zcount(6, (1, -6)), rows)
# test: zeta(3), zeta(5), pi^3, pi^5 in the box R = 2
ms4, nq4 = register(4, R)
freq = ms4 @ np.array([float(x) for x in [mp.zeta(3), mp.zeta(5), mp.pi ** 3, mp.pi ** 5]])
run_case("odd zeta test:    zeta(3), zeta(5), pi^3, pi^5", freq, ms4, nq4, 2.0e6, 1, rows)

with open("transference_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
np.savez("transference_freqs.npz", **FREQS)
print("\nwrote transference_rows.csv and transference_freqs.npz")
