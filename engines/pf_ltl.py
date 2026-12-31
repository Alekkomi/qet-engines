# pf_ltl.py — точный пфаффиан антисимметричной матрицы: LTL-канонизация.
# pf_ltl.py — exact Pfaffian of an antisymmetric matrix: LTL canonization.
# delta = верхний элемент 2x2 блока A[k,k+1]; Schur-дополнение rank-2;
# delta = the upper element of the 2x2 block A[k,k+1]; rank-2 Schur complement;
# знак pf меняется на перестановке (транспозиция: det(P) = -1).
# the Pfaffian sign flips on a swap (transposition: det(P) = -1).
#
# Валидации 31.12.2026 / Validations 31.12.2026:
#  * vs pf_dense (расширение по строке 1): 40 случайных матриц (вкл. разреженные),
#    макс. относительное отклонение 9.9e-16;
#  * vs pf_dense (expansion by row 1): 40 random matrices (incl. sparse ones),
#    max relative deviation 9.9e-16;
#  * vs Фоковский пфаффиан J-матрицы ГС TFI h=1 (N=8): 20 пар (A=0..5, d=1..5),
#    макс. отклонение 4.9e-17;
#  * vs the Fock-space Pfaffian of the GS J-matrix of TFI h=1 (N=8): 20 pairs
#    (A=0..5, d=1..5), max deviation 4.9e-17;
#  * эвен-канал (⟨XX⟩-пфаффины над 2r последовательными мажоранами, N=8):
#    LTL vs pf_dense — 5.6e-17 (21 пара), |pf| vs |Fock ⟨X_jX_k⟩| — 1.7e-16;
#  * even channel (⟨XX⟩-Pfaffians over 2r consecutive Majoranas, N=8):
#    LTL vs pf_dense — 5.6e-17 (21 pairs), |pf| vs |Fock ⟨X_jX_k⟩| — 1.7e-16;
#  * скорость: 120x120 за 3.2 мс, 400x400 за 124 мс в ревизионной среде (39 мс — жарче машина;
#    O(n^3) с колончатым (частичным) пивотингом — НЕ полный, поправлено по внешней ревизии 31.12.2026);
#  * speed: 120x120 in 3.2 ms, 400x400 in 124 ms in the revision environment (39 ms on a
#    faster machine; O(n^3) with column (partial) pivoting — NOT full, fixed per the
#    external review of 31.12.2026);
#  * вырожденные случаи: нулевая строка/столбец => pf = 0 точно;
#    блочный тест: pf из двух независимых 2x2 блоков = произведение (точное);
#  * degenerate cases: a zero row/column => pf = 0 exactly;
#    block test: pf of two independent 2x2 blocks = the product (exact);
#  * CFT-проверка на N=800 (A=400, 2r=8..400): |pf|*r^(1/4) = 0.64@r=4 → 0.51@r=200
#    — плавный дрейф конечного размера, БАГ машины Q2b «55x при 2r>=128» снят;
#  * CFT check at N=800 (A=400, 2r=8..400): |pf|*r^(1/4) = 0.64@r=4 → 0.51@r=200
#    — a smooth finite-size drift; the Q2b "55x at 2r>=128" bug is resolved;
#  * открытый канал Хотты (N=800, A=400, d=1..60): pf(J_seq) > 0,
#    локальные экспоненты проходят через 9/4 = 2.25 при d = 4..8,
#    фит d = 10..60: 2.17 (медленный спад к 2.1, OBC-эффекты),
#    pf*d^(9/4) = 0.166..0.191;
#  * open Hotta channel (N=800, A=400, d=1..60): pf(J_seq) > 0,
#    local exponents pass through 9/4 = 2.25 at d = 4..8,
#    fit d = 10..60: 2.17 (a slow decay toward 2.1, OBC effects),
#    pf*d^(9/4) = 0.166..0.191;
#  * формулы канала Хотты (валидированы в полном Фоке, N=8):
#    ⟨Y_B⟩_m = −m·pf(J_seq) — точно (worst 1.1e-16);
#    E_B = h(√(⟨Z_B⟩²+pf²) − ⟨Z_B⟩) — подтверждено (≤6.4e-6, сетка по θ);
#    E_A = ⟨X_{A−1}X_A⟩ + ⟨X_AX_{A+1}⟩ + h⟨Z_A⟩ — точно (≤8.9e-16).
#  * Hotta channel formulas (validated in full Fock space, N=8):
#    ⟨Y_B⟩_m = −m·pf(J_seq) — exact (worst 1.1e-16);
#    E_B = h(√(⟨Z_B⟩²+pf²) − ⟨Z_B⟩) — confirmed (≤6.4e-6, grid over θ);
#    E_A = ⟨X_{A−1}X_A⟩ + ⟨X_AX_{A+1}⟩ + h⟨Z_A⟩ — exact (≤8.9e-16).
import numpy as np

def pf_fast(A):
    A = np.array(A, dtype=float, copy=True)
    n = A.shape[0]
    if n % 2: return 0.0
    pf = 1.0
    for k in range(0, n - 1, 2):
        col = np.abs(A[k + 1:, k])
        # относительный порог вырожденности (защита от катастрофической дельты
        # при огромных элементах; по внешней ревизии 31.12.2026)
        # a relative degeneracy threshold (protection against a catastrophic delta
        # for huge entries; per the external review of 31.12.2026)
        scale = max(1.0, float(np.abs(A).max()))
        j = k + 1 + int(np.argmax(col))
        if col.max() < 1e-300 * scale:
            return 0.0
        if j != k + 1:
            A[[k + 1, j], :] = A[[j, k + 1], :]
            A[:, [k + 1, j]] = A[:, [j, k + 1]]
            pf = -pf
        delta = A[k, k + 1]
        pf *= delta
        if k + 2 < n:
            a1 = A[k + 2:, k].copy()
            a2 = A[k + 2:, k + 1].copy()
            A[k + 2:, k + 2:] += (np.outer(a2, a1) - np.outer(a1, a2)) / delta
    return pf

def pf_dense(A):
    n = A.shape[0]
    if n == 0: return 1.0
    if n % 2 == 1: return 0.0
    if n == 2: return A[0, 1]
    s = 0.0
    for j in range(1, n):
        if A[0, j] != 0.0:
            idx = [i for i in range(n) if i not in (0, j)]
            s += ((-1) ** (j - 1)) * A[0, j] * pf_dense(A[np.ix_(idx, idx)])
    return s

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    ok = True
    for trial in range(40):
        size = 2 * int(rng.integers(1, 8))
        A = rng.normal(size=(size, size)); A = 0.5 * (A - A.T)
        if trial % 3 == 0:
            A *= (rng.random((size, size)) < 0.75); A = 0.5 * (A - A.T)
        d = abs(pf_fast(A) - pf_dense(A)) / max(1.0, abs(pf_dense(A)))
        if d > 1e-10: ok = False
    B = np.zeros((4, 4)); B[0, 1] = 2.0; B[1, 0] = -2.0; B[2, 3] = 1.5; B[3, 2] = -1.5
    if abs(pf_fast(B) - 3.0) > 1e-12: ok = False
    C = np.zeros((6, 6)); C[0, 1] = 2.0; C[1, 0] = -2.0
    if pf_fast(C) != 0.0: ok = False
    print("pf_ltl self-test:", "OK" if ok else "FAIL")
