#!/usr/bin/env python3
"""Self-test: reproduces the published benchmarks (see README).
Самотест: воспроизводит опубликованные эталоны (см. README).

Benchmarks recorded 31.12.2026 (post-review, regulator-clean state) /
Эталоны записаны 31.12.2026 (после ревизии, чистое от регуляризатора состояние):
  pf_ltl: 40 random antisymmetric matrices vs expansion-by-row, worst rel dev < 1e-12 /
  pf_ltl: 40 случайных антисимметричных матриц vs разложение по строке, макс. отн. откл. < 1e-12;
  spin engine (critical TFIM, N=8): <Z_0> = 0.8525, <X_0X_1> = 0.5056 (exact ED) /
  спиновой движок (критический TFIM, N=8): <Z_0> = 0.8525, <X_0X_1> = 0.5056 (точная ED);
    E/N = -trace(J,1)/N = -1.229744; Hotta pf(J_seq) > 0; E_B < E_A;
  harmonic engine (zero mode projected out) / гармонический движок (нулевая мода вырезана):
    C_AA = 1.0381 (N=600, A=300), eps-independent to 1e-4 / не зависит от eps до 1e-4;
    L_B*d^2 near 1/(2*pi) = 0.15915 / у предела 1/(2*pi) = 0.15915;
    window gains 5.49x @ d=10, 9.54x @ d=50 (W=d/W=1, s=0.01) / выигрыш окна 5.49x @ d=10, 9.54x @ d=50;
    point eta_max ratio 16.2 per d-doubling (d^-4) / отношение eta_max при удвоении d = 16.2 (d^-4);
    guard: G_raw raises ValueError when the window overruns the chain /
    guard: G_raw даёт ValueError при выходе окна за цепь.
Finite-size/OBC numbers are configuration-dependent — benchmarks are pinned
to the exact configurations used here.
Числа конечного размера/OBC зависят от конфигурации — эталоны зафиксированы
на точных конфигурациях, использованных здесь.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engines"))
import pf_ltl
import engines_v8_spin as v8
import engines_v6 as v6

ok = True

# --- 1. Пфаффинов движок / Pfaffian engine ---
rng = np.random.default_rng(7)
worst = 0.0
for _ in range(40):
    n = 2 * int(rng.integers(1, 8))
    A = rng.normal(size=(n, n)); A = 0.5 * (A - A.T)
    worst = max(worst, abs(pf_ltl.pf_fast(A) - pf_ltl.pf_dense(A)) / max(1.0, abs(pf_ltl.pf_dense(A))))
print(f"[1] pf_ltl vs expansion-by-row: worst rel dev = {worst:.2e} (target < 1e-12)")
ok &= worst < 1e-12
B4 = np.zeros((4, 4)); B4[0, 1] = 2.0; B4[1, 0] = -2.0; B4[2, 3] = 1.5; B4[3, 2] = -1.5
t = abs(pf_ltl.pf_fast(B4) - 3.0) < 1e-12
print(f"[1b] block-decoupled test pf = 3: {'OK' if t else 'FAIL'}")
ok &= t
C300 = np.zeros((6, 6)); C300[0, 1] = 2.0; C300[1, 0] = -2.0  # вырожденный блок => 0 / degenerate block => 0
t = pf_ltl.pf_fast(C300) == 0.0
print(f"[1c] degenerate-row test pf = 0: {'OK' if t else 'FAIL'}")
ok &= t

# --- 2. Спиновой движок (критический TFIM) / Spin engine (critical TFIM) ---
J = v8.build_J(8)
t = abs(J[1, 2] - 0.5056) < 1e-3 and abs(J[0, 1] - 0.8525) < 1e-3
print(f"[2] spin J: <X_0X_1> = {J[1,2]:.6f} (ref 0.5056), <Z_0> = {J[0,1]:.6f} (ref 0.8525) -> {'OK' if t else 'FAIL'}")
ok &= t
t = abs(-J.trace(1)/8 - (-1.229744)) < 1e-5
print(f"[2b] E/N = -trace(J,1)/8 = {-J.trace(1)/8:.6f} (ref -1.229744) -> {'OK' if t else 'FAIL'}")
ok &= t
pfs = [v8.hotta_pf(J, 0, d) for d in range(1, 6)]
t = all(p > 0 for p in pfs)
print("[2c] Hotta channel pf(J_seq), d=1..5: " + ", ".join(f"{p:.4f}" for p in pfs) + f" -> {'OK (all > 0)' if t else 'FAIL'}")
ok &= t
r = v8.energy_budget(J, 0, 3)
t = r["E_A"] > 0 and 0 < r["E_B"] < r["E_A"]
print(f"[2d] energy budget (A=0, d=3): E_A = {r['E_A']:.6f}, E_B = {r['E_B']:.2e} (E_B < E_A) -> {'OK' if t else 'FAIL'}")
ok &= t

# --- 3. Гармонический движок (чистый регуляризатор, нулевая мода вырезана) /
# --- Harmonic engine (regulator-clean, zero mode projected out) ---
Cqq, Cpp = v6.generate_G(600, m=0.0)
t = abs(Cqq[300, 300] - 1.038098) < 1e-3
print(f"[3] C_AA (N=600, A=300, projected) = {Cqq[300,300]:.6f} (ref 1.038098) -> {'OK' if t else 'FAIL'}")
ok &= t
l10 = v6.L_B(Cqq, 300, 10) * 100
l50 = v6.L_B(Cqq, 300, 50) * 2500
t = abs(l10 - 0.15970) < 1e-3 and abs(l50 - 0.16286) < 1e-3
print(f"[3b] L_B*d^2: d=10 -> {l10:.5f} (ref 0.15970), d=50 -> {l50:.5f} (ref 0.16286) -> {'OK' if t else 'FAIL'}")
ok &= t
EB1 = v6.E_B_window(Cqq, 300, 10, 1, 0.01)
EBd = v6.E_B_window(Cqq, 300, 10, 10, 0.01)
g10 = EBd / EB1
EB1_50 = v6.E_B_window(Cqq, 300, 50, 1, 0.01)
EBd_50 = v6.E_B_window(Cqq, 300, 50, 50, 0.01)
g50 = EBd_50 / EB1_50
t = 5.0 < g10 < 6.0 and 8.5 < g50 < 10.5
print(f"[3c] window gain (W=d/W=1, s=0.01): d=10 -> {g10:.2f}x (ref 5.49), d=50 -> {g50:.2f}x (ref 9.54) -> {'OK' if t else 'FAIL'}")
ok &= t
e6, _ = v6.generate_G(200, m=0.0, eps=1e-6)
e10, _ = v6.generate_G(200, m=0.0, eps=1e-10)
t = abs(e6[100, 100] - e10[100, 100]) < 1e-3 and abs(v6.E_B_point(e6, 100, 5, 0.1) - v6.E_B_point(e10, 100, 5, 0.1)) < 1e-8
print(f"[3d] regulator independence: dC_AA = {abs(e6[100,100]-e10[100,100]):.2e}, dE_B_point = {abs(v6.E_B_point(e6,100,5,0.1)-v6.E_B_point(e10,100,5,0.1)):.2e} -> {'OK' if t else 'FAIL'}")
ok &= t
r5, r10 = v6.eta_max(Cqq, 300, 5), v6.eta_max(Cqq, 300, 10)
t = 15 < r5 / r10 < 17.5
print(f"[3e] eta_max ratio per d-doubling: {r5/r10:.2f} (d^-4 => 16) -> {'OK' if t else 'FAIL'}")
ok &= t
C200, _ = v6.generate_G(200, m=0.0)
try:
    v6.G_raw(C200, 100, 10, 100)
    t = False
except ValueError:
    t = True
print(f"[3f] guard (window overrun -> ValueError): {'OK' if t else 'FAIL'}")
ok &= t

print("SELF-TEST:", "ALL OK" if ok else "FAILURES PRESENT")
sys.exit(0 if ok else 1)
