# Phase Coherence Check

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sakidja/Phase_Coherence_Check/blob/main/phase_coherence_check_colab.ipynb)

Five problems from OpenAI's manuscripts of 12 December 2026 [1] are each read out as a single phase coherence check on a quantum register: extended Riemann, Schanuel, p adic Schanuel, Leopoldt and the odd zeta values.

None of the five statements contains a second moment. Every proof brings in an inner product and builds its bound on it, as the Step 0 audit shows [2]. An inner product under a unitary is already quantized. Once both are present, the problem sits in a normalized Hilbert space, and the bound is a phase coherence check: an inverse quantum Fourier transform read on one ancilla. This is mathematically exact, not an analogy.

The register follows `qtest1.py` of the Riemann paper [3].

## The circuit

![Phase coherence check](figures/phase_coherence_check.png)

1. **Register.** The basis states |k⟩ carry the N modes of the problem in equal weight:

   |ψ⟩ = N^(−1/2) Σ_k |k⟩,  ⟨ψ|ψ⟩ = 1

2. **Unitary.** The phases are applied by

   U(t) = diag(e^{iφ_k t}),  U†U = 1

   U(t) is where the qubits are mixed and entangled. At gate level it is a product of Z parity rotations exp(iα_S Z_S), each built from a CNOT ladder and one Rz. With 8 register qubits and 1 ancilla that comes to 511 Rz and 510 CNOT gates.

   ![Gate decomposition](figures/phase_gate_decomposition.png)

3. **Readout.** A Hadamard test on the ancilla gives

   C(t) = Re⟨ψ|U(t)|ψ⟩ = 2 P(0) − 1

## The five registers

| Problem | Modes k and phases φ_k | Qubits | Readout |
|---|---|---|---|
| Extended Riemann, K = Q(i) | 256 zeros γ_k of ζ_K = ζ · L(s, χ₋₄) | 8 + 1 | C(log n) ≈ −(T / 2πN) Λ_K(n) / √n |
| Schanuel | integer vectors m in {−2,…,2}³, φ = 2π Σ m_i log a_i | 7 + 1 | time average of C = (number of integer relations) / N |
| p adic Schanuel | the same, with log_p u_i mod p^K (p = 5, K = 12) | 7 + 1 | the same |
| Leopoldt | the p adic regulator of Q(√2, √3) in Q₇₃ (K = 8) | 7 + 1 | the same |
| Odd zeta values | integer vectors m in {−2,…,2}⁴, φ = 2π Σ m_i z_i with z = (ζ(3), ζ(5), π³, π⁵) | 10 + 1 | the same |

For extended Riemann, the inert primes p ≡ 3 mod 4 read zero, their squares dip, and the split primes p ≡ 1 mod 4 dip at twice the weight of ζ alone. The same run repeats the register on the zeros of ζ alone, as in [3].

For the four transference problems, a mode with f(m) = 0 keeps phase 1 for every t, and every other mode dephases. Each problem is run as a control with one planted relation, which the register must find, beside the test tuple. A relation lattice of dimension one spanned by m* gives 2⌊R / ‖m*‖∞⌋ + 1 zero modes; no relation gives exactly 1, namely m = 0. The modes m and −m carry the same cosine, so the count read from NT random times has spread √(N / NT); NT = N / σ² with σ = 0.1 gives spread 0.1 in every case.

## Results

Each figure has four panels: (a) the normalized register, Σ|a_k|² = 1; (b) the eigenvalues of U(t), all on |z| = 1; (c) the ancilla readout from 20000 shots against the exact Re⟨ψ|U(t)|ψ⟩; (d) the phase coherence check.

![Extended Riemann](figures/pcc_extended_riemann.png)
![Schanuel](figures/pcc_schanuel.png)
![p adic Schanuel](figures/pcc_padic_schanuel.png)
![Leopoldt](figures/pcc_leopoldt.png)
![Odd zeta values](figures/pcc_odd_zeta.png)

The Riemann register in motion: the 256 zeros as phases on the unit circle, and the ancilla readout dipping at the prime powers.

![Riemann register](figures/riemann_register.gif)

The raw data behind every figure is in `results/`.

## Running

**As a Google Colab notebook:** open `phase_coherence_check_colab.ipynb` with the badge above and run all cells. It installs Qiskit and mpmath, runs both registers, draws every figure and downloads the raw data. Runtime about 25 minutes.

**As Python scripts**, from the `scripts` folder:

```
pip install -r ../requirements.txt
python erh_qtest1.py
python transference_qtest4.py
python plot_phase_coherence2.py
python phase_coherence_circuit.py
python phase_gate_decomposition.py
python riemann_register_gif.py
```

Both are exact statevector simulations on 8 to 11 qubits.

| Script | Writes |
|---|---|
| erh_qtest1.py | erh_qtest1_rows.csv (each n: factorization, exact, sampled, predicted), erh_zeros.npz (the zeros used) |
| transference_qtest4.py | transference_rows.csv (each case and each time sample: t, exact C, C from 20000 ancilla shots, mean, zero modes read, zero modes predicted), transference_freqs.npz (the frequencies f(m) of every case) |
| plot_phase_coherence2.py | pcc_extended_riemann.png, pcc_schanuel.png, pcc_padic_schanuel.png, pcc_leopoldt.png, pcc_odd_zeta.png |
| phase_coherence_circuit.py | phase_coherence_check.png |
| phase_gate_decomposition.py | phase_gate_decomposition.png |
| riemann_register_gif.py | riemann_register.gif, riemann_register_data.csv |

## What it shows

Each of the five is an inverse problem, the same one a materials scientist solves in Rietveld refinement: the structure is recovered from reciprocal space. An inverse problem can be done without normalization, and then it is ill posed because the scale is free. The unitary fixes the scale as ⟨ψ|ψ⟩ = 1, and the window width sets the resolution, as the peak width does in refinement.

Both inputs are local information that the statements leave out and the proofs supply. Every one of these results is therefore conditional, not unconditional: yet another lossy compression blunder. The author holds his own Riemann paper [3] to the same standard: it is fundamentally conditional on the normalization and the window, and it says so.

The method itself is general: any problem written as a normalized register with a diagonal phase unitary goes through the same check.

## References

[1] OpenAI, mathematics manuscripts and Lean challenges, [github.com/openai/math](https://github.com/openai/math), commit 0a7d702ba75db81ba09de7600adeefcd637588c1 (12 December 2026).

[2] R. Sakidja, Step0_Audit, [github.com/sakidja/Step0_Audit](https://github.com/sakidja/Step0_Audit), DOI [10.5281/zenodo.24903945](https://doi.org/10.5281/zenodo.24903945).

[3] R. Sakidja, The Riemann Hypothesis as the Avoidance of an Information Entropy Collapse, DOI [10.5281/zenodo.24045182](https://doi.org/10.5281/zenodo.24045182); code at [github.com/sakidja/Riemann_Entropy](https://github.com/sakidja/Riemann_Entropy).

## Acknowledgement

AI (LLM) assistance (Claude, Anthropic) was used in preparing code and text. The framework, calculations and analysis are the author's, and the author takes full responsibility for the scientific content.
