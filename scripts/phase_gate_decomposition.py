"""The controlled U(t) written out in native gates, for 2 register qubits and 1 ancilla (the 8 + 1 register
uses the same construction: 511 Rz and 510 CNOT). A controlled diagonal unitary is a diagonal unitary on all
qubits, ancilla included: D = diag(e^(i theta_x)). It factors exactly into parity rotations
    D = e^(i alpha_0) prod over nonempty S of exp(i alpha_S Z_S),  alpha_S = 2^(-n) sum_x theta_x (-1)^(S.x),
and each exp(i alpha_S Z_S) is a CNOT ladder onto one qubit, an Rz, and the ladder undone (Gray code order
cancels most CNOTs). Checks the decomposition against the diagonal and draws it.
Writes phase_gate_decomposition.png and prints the gate counts for 2, 3 and 8 register qubits."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Operator

rng = np.random.default_rng(0)
for nreg in [2, 3, 8]:
    N = 2 ** nreg
    gam = np.sort(rng.uniform(10, 100, N))           # stand in frequencies; any real phases behave the same
    ph = np.concatenate([np.ones(N), np.exp(1j * gam * 1.6)])
    qc = QuantumCircuit(nreg + 1)
    qc.append(DiagonalGate(list(ph)), range(nreg + 1))
    tq = transpile(qc, basis_gates=["cx", "rz"], optimization_level=1)
    msg = ""
    if nreg <= 3:
        U = Operator(tq).data
        msg = f"  exact: {np.allclose(U / U[0, 0], np.diag(ph))}"
    print(f"{nreg} register qubits + 1 ancilla: {dict(tq.count_ops())}{msg}")
    if nreg == 2:
        anc = QuantumRegister(1, "ancilla"); reg = QuantumRegister(2, "q")
        out = QuantumCircuit(anc, reg)
        out.compose(tq, qubits=list(reg) + list(anc), inplace=True)
        out.global_phase = 0          # a global phase has no physical effect; not drawn
        fig = out.draw("mpl", style={"name": "clifford", "fontsize": 20, "subfontsize": 14}, fold=-1, scale=1.3)
        fig.suptitle("Controlled U(t), written out: Rz rotations and CNOTs", fontsize=22, y=1.06)
        fig.savefig("phase_gate_decomposition.png", dpi=150, bbox_inches="tight")
print("wrote phase_gate_decomposition.png")
