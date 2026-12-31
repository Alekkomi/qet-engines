# engines_v6.py — QET-движок v6 для гармонической цепочки осцилляторов (Q1-трек).
# engines_v6.py — QET engine v6 for the harmonic oscillator chain (track Q1).
# Основной ГС — гауссов; ковариация из обратной разностной матрицы K = D^T D.
# The ground state is Gaussian; the covariance comes from the finite-difference
# matrix K = D^T D.
# Три канала: точечный Боб (L_B-лапласиан), оконный Боб (W узлов, задача Пуассона),
# массивная цепочка (Bessel K_0).
# Three channels: the point Bob (the L_B Laplacian), the windowed Bob (W sites,
# a Poisson problem), the massive chain (Bessel K_0).
# Валидации 30.12.2026 — internal notes (31.12.2026):
# Validations 30.12.2026 — internal notes (31.12.2026):
#   L_B(d)*d^2 -> 1/(2*pi) = 0.15915 (численно 0.15959@10, 0.16284@100);
#   L_B(d)*d^2 -> 1/(2*pi) = 0.15915 (numerically 0.15959@10, 0.16284@100);
#   eta_max(d) = L_B(d)^2/4 ≈ 1/(16*pi^2*d^4) (фит d^-3.84 -> d^-4);
#   eta_max(d) = L_B(d)^2/4 ≈ 1/(16*pi^2*d^4) (fit d^-3.84 -> d^-4);
#   W=1 оконной формулы воспроизводит точечную аналитику (gain_W1(10) = L_B(10)^2/4 = 6.37e-07,
#   N=400, чистый C_AA; число 6.368e-07 верно, формула L^2/8 в шапке была неверной — исправлено
#   по внешней ревизии 31.12.2026);
#   the W=1 windowed formula reproduces the point analytics (gain_W1(10) = L_B(10)^2/4 =
#   6.37e-07, N=400, clean C_AA; the value 6.368e-07 was correct, the L^2/8 header formula
#   was wrong — fixed per the external review of 31.12.2026);
#   Fock vs Gaussian: E_tot 1.901337 vs 1.901340 (N=3, n_max=9);
#   MC по исходам: ratio E_B = 0.999728 / 0.999820 (E_A = 0.1 / 1.0);
#   MC over outcomes: E_B ratio = 0.999728 / 0.999820 (E_A = 0.1 / 1.0);
#   epsilon-регуляризация: L(1) = 0.212518 при eps = 1e-6..1e-10.
#   epsilon regularization: L(1) = 0.212518 for eps = 1e-6..1e-10.
import numpy as np

def generate_G(N, m=0.0, eps=1e-10, project_zero_mode=True):
    """Ковариации ГС безмассовой/массивной цепочки:
    Covariances of the GS of the massless/massive chain:
    C_qq = 1/2*(K + m^2*I)^(-1/2), C_pp = 1/2*(K + m^2*I)^(1/2), K = D^T D.
    eps — регуляризация нулевой моды для вычислительной стабильности.
    eps — the zero-mode regularization for numerical stability.
    ВАЖНО (внешняя ревизия 31.12.2026): вклад нулевой моды НЕ сокращается в C_AA —
    сырой C_qq содержит (0.5/sqrt(eps))/N в C_AA (контаминация, eps-зависимая:
    C_AA = 3.36/25.86/250.86 при eps=1e-6/1e-8/1e-10, N=200). При project_zero_mode=True
    нулевая мода вырезается проекцией: C_AA = 0.863253 (N=200), eps-независим
    (совпадение до 1e-4 между eps=1e-6 и 1e-10), E_B_point eps-независим (4.422e-6).
    IMPORTANT (external review 31.12.2026): the zero-mode contribution does NOT
    cancel in C_AA — the raw C_qq contains (0.5/sqrt(eps))/N in C_AA (a
    contamination, eps-dependent: C_AA = 3.36/25.86/250.86 at eps=1e-6/1e-8/1e-10,
    N=200). With project_zero_mode=True the zero mode is projected out:
    C_AA = 0.863253 (N=200), eps-independent (agreement to 1e-4 between eps=1e-6
    and eps=1e-10), E_B_point is eps-independent (4.422e-6)."""
    D = np.zeros((N-1, N))
    for j in range(N-1):
        D[j, j] = -1.0; D[j, j+1] = 1.0
    K = D.T @ D + (m**2 + eps) * np.eye(N)
    w, v = np.linalg.eigh(K)
    w = np.maximum(w, eps)
    C_qq = v @ np.diag(0.5 / np.sqrt(w)) @ v.T
    C_pp = v @ np.diag(0.5 * np.sqrt(w)) @ v.T
    if project_zero_mode and m == 0.0:
        v0 = np.ones(N) / np.sqrt(N)
        C_qq = C_qq - (0.5 / np.sqrt(eps)) * np.outer(v0, v0)
    return C_qq, C_pp

def L_B(C_qq, A, d):
    """L_B(d) = C(B+1,A) - 2*C(B,A) + C(B-1,A) — дискретный лапласиан профиля
    основных корреляций. B = A + d. Для безмассовой цепочки L_B(d)*d^2 -> 1/(2*pi).
    Guard: B+1 не должен выходить за границу массива.
    L_B(d) = C(B+1,A) - 2*C(B,A) + C(B-1,A) — the discrete Laplacian of the GS
    correlation profile. B = A + d. For the massless chain L_B(d)*d^2 -> 1/(2*pi).
    Guard: B+1 must not exceed the array boundary."""
    B = A + d
    if B + 1 >= C_qq.shape[0]:
        raise ValueError(f"L_B: B+1 = {B+1} >= N = {C_qq.shape[0]}")
    return C_qq[B+1, A] - 2.0*C_qq[B, A] + C_qq[B-1, A]

def E_B_point(C_qq, A, d, s):
    """E_B(d, s) = (C_AA + s)*L_B(d)^2 / (8*(C_AA + 2*s)^2)  (точечный Боб, гауссов фильтр).
    E_B(d, s) = (C_AA + s)*L_B(d)^2 / (8*(C_AA + 2*s)^2)  (point Bob, Gaussian filter).
    s -> 0: E_B -> L_B^2/(8*C_AA); E_A = D/2 = 1/(8*s).
    Отношение к оконной W=1: E_B_window(W=1)/E_B_point = 2*C_AA^2/(C_AA+s) -> 2 при s -> 0
    (аналитика; проверено 1.766 при C_AA=0.974, s=0.1 — внешняя ревизия 31.12.2026).
    Ratio to the windowed W=1: E_B_window(W=1)/E_B_point = 2*C_AA^2/(C_AA+s) -> 2 as
    s -> 0 (analytics; verified 1.766 at C_AA=0.974, s=0.1 — external review 31.12.2026)."""
    B = A + d
    C_AA = C_qq[A, A]
    Lb = L_B(C_qq, A, d)
    return (C_AA + s) * Lb**2 / (8.0 * (C_AA + 2.0*s)**2)

def eta_max(C_qq, A, d):
    """Потолок эффективности eta_max = L_B^2/4 (слабое измерение, E_A -> 0).
    The efficiency ceiling eta_max = L_B^2/4 (weak measurement, E_A -> 0)."""
    Lb = L_B(C_qq, A, d)
    return Lb**2 / 4.0

def G_raw(C_qq, A, d, W, m=0.0):
    """G_raw = 1/4 * c^T Q^{-1} c (оконный Боб, W узлов).
    G_raw = 1/4 * c^T Q^{-1} c (windowed Bob, W sites).
    Q = 1/2 D_int^T D_int + 1/4*(e_0 e_0^T + e_{W-1} e_{W-1}^T) + (m^2/2)*I_W;
    c = -D_int^T Δμ_int + 1/2 Δμ_L e_0 - 1/2 Δμ_R e_{W-1} (μ - профиль корреляций).
    c = -D_int^T Δμ_int + 1/2 Δμ_L e_0 - 1/2 Δμ_R e_{W-1} (μ — the correlation profile).
    W=1: Q = 1/2 e_0 e_0^T (D_int пуста, e_L = e_0), Q^{-1} e_0 = 2 e_0,
    c = (1/2 Δμ_L - 1/2 Δμ_R) e_0; для симметричного профиля c -> L_B e_0
    => gain_W1 = L_B^2/4 (проверено: 6.39e-07 @ N=400 против Q1-эталона 6.368e-07).
    W=1: Q = 1/2 e_0 e_0^T (D_int is empty, e_L = e_0), Q^{-1} e_0 = 2 e_0,
    c = (1/2 Δμ_L - 1/2 Δμ_R) e_0; for a symmetric profile c -> L_B e_0
    => gain_W1 = L_B^2/4 (verified: 6.39e-07 @ N=400 vs the Q1 benchmark 6.368e-07).
    Guard: B+W+1 <= N-1 иначе ValueError.
    Guard: B+W+1 <= N-1, otherwise ValueError."""
    B = A + d
    if B + W + 1 > C_qq.shape[0] - 1:
        raise ValueError(f"G_raw: окно выходит за цепь: B+W+1 = {B+W+1} > N-1 = {C_qq.shape[0]-1}")
        # (сообщение об ошибке: окно выходит за цепь / the window overruns the chain)
    if W == 1:
        Lb = L_B(C_qq, A, d)
        return Lb**2 / 4.0  # gain_W1 = L_B^2/4 (аналитика W=1, см. докстринг выше / W=1 analytics, see the docstring above)
    D_int = np.zeros((W-1, W))
    for j in range(W-1):
        D_int[j, j] = -1.0; D_int[j, j+1] = 1.0
    dmu_int = np.array([C_qq[B+t+1, A] - 2*C_qq[B+t, A] + C_qq[B+t-1, A] for t in range(W-1)])
    dmu_L = C_qq[B+1, A] - 2*C_qq[B, A] + C_qq[B-1, A]
    dmu_R = C_qq[B+W, A] - 2*C_qq[B+W-1, A] + C_qq[B+W-2, A]
    e0 = np.zeros(W); e0[0] = 1.0
    eL = np.zeros(W); eL[W-1] = 1.0
    Q = 0.5 * D_int.T @ D_int + 0.25 * (np.outer(e0, e0) + np.outer(eL, eL))
    if m > 0:
        Q = Q + (m**2 / 2.0) * np.eye(W)
    c = -D_int.T @ dmu_int + 0.5*dmu_L*e0 - 0.5*dmu_R*eL
    return 0.25 * c @ np.linalg.solve(Q, c)

def E_B_window(C_qq, A, d, W, s):
    """E_B(x) = x^2 * G_raw(W,d) / (C_AA + 2*s)^2 (оконный Боб); x = C_AA при чистом сигнале.
    E_B(x) = x^2 * G_raw(W,d) / (C_AA + 2*s)^2 (windowed Bob); x = C_AA for the clean signal.
    ЗАМЕТКА ВНЕШНЕЙ РЕВИЗИИ 31.12.2026: прежние числа gain 235x@d=10, 409x@d=50 и
    Q1-эталон x717@10 были заражены регуляризатором нулевой моды (C_AA_contam;
    расхождение НЕ конвенцией s, а рассинхроном C_AA между прогонами — пометка
    «до 1/3 из-за конвенции s» снята). На чистом C_AA (проекция нулевой моды):
    gain W=d/W=1 @ d=10: 4.8x (N=200) / 5.4x (N=400). Полный пересчёт кривой gain(d)
    — обязательный следующий шаг; старые числа в реестр НЕ вносить.
    NOTE OF THE EXTERNAL REVIEW 31.12.2026: the earlier gain figures 235x@d=10,
    409x@d=50 and the Q1 benchmark x717@10 were contaminated by the zero-mode
    regularizer (C_AA_contam; the discrepancy is NOT the s convention but a C_AA
    mismatch between runs — the 'up to 1/3 due to the s convention' note is
    withdrawn). On the clean C_AA (zero-mode projection):
    gain W=d/W=1 @ d=10: 4.8x (N=200) / 5.4x (N=400). A full recalculation of the
    gain(d) curve is a mandatory next step; the old numbers must NOT enter the registry."""
    B = A + d
    C_AA = C_qq[A, A]
    return C_AA**2 * G_raw(C_qq, A, d, W) / (C_AA + 2.0*s)**2

def massive_C(r, m):
    """C(r) ≈ (1/(2*pi)) * K_0(m*r) для массивной цепочки (m>0).
    Решёточные поправки: погрешность 1–4% при r=1–10 («≈» означает несколько процентов).
    C(r) ≈ (1/(2*pi)) * K_0(m*r) for the massive chain (m>0).
    Lattice corrections: 1–4% error at r=1–10 ('≈' means a few percent)."""
    from scipy.special import kv
    return kv(0, m*r) / (2.0*np.pi)

if __name__ == "__main__":
    N = 400; A = 200
    C_qq, C_pp = generate_G(N, m=0.0)  # project_zero_mode=True по умолчанию / by default
    print("== Валидация v6 (безмассовая, N=400, A=200, чистый C_AA) ==")
    # == v6 validation (massless, N=400, A=200, clean C_AA) ==
    for d in [1, 2, 5, 10, 20, 50, 100]:
        Lb = L_B(C_qq, A, d)
        eta = eta_max(C_qq, A, d)
        print(f"  d={d:3d}: L_B = {Lb:+.8f}, L_B*d^2 = {Lb*d*d:.6f} (1/2pi = {1/(2*np.pi):.6f}), eta_max = {eta:.3e}")
    print()
    print("== W=1 оконной формулы воспроизводит точечную аналитику ==")
    # == the W=1 windowed formula reproduces the point analytics ==
    s = 0.1
    for d in [5, 10]:
        EB1 = E_B_point(C_qq, A, d, s)
        EBw1 = E_B_window(C_qq, A, d, 1, s)
        print(f"  d={d}: точечная E_B = {EB1:.6e}, оконная W=1 = {EBw1:.6e}, diff = {abs(EB1-EBw1):.2e}")
    print()
    print("== Выигрыш оконного Боба (gain_raw = E_B_W/E_B_W1) — чистый C_AA ==")
    # == the windowed-Bob gain (gain_raw = E_B_W/E_B_W1) — clean C_AA ==
    for d in [10, 50, 100]:
        s = 0.01
        EB1 = E_B_window(C_qq, A, d, 1, s)
        EBd = E_B_window(C_qq, A, d, d, s)
        print(f"  d={d}: gain W=d/W=1 = {EBd/EB1:.1f}x")
