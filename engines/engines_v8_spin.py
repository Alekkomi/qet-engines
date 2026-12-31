# engines_v8_spin.py — QET-движок v8 для спиновой цепочки (критический TFI, h=1, OBC).
# engines_v8_spin.py — spin-chain QET engine v8 (critical TFI, h=1, OBC).
# Гауссов BdG для фермионизации + пфаффинов движок (LTL, pf_ltl.py).
# Gaussian/BdG fermionization + a Pfaffian engine (LTL, pf_ltl.py).
# Каналы: эвен (T_A-измерение), нечётный канал Хотты (sigma^y_A), телескоп Z_j Z_k.
# Channels: even (T_A measurement), odd Hotta channel (sigma^y_A), the Z_j Z_k telescope.
# Валидации 30–31.12.2026 (см. internal notes (31.12.2026)):
# Validations 30–31.12.2026 (see internal notes (31.12.2026)):
#   E/N = -trace(J,1)/N = -1.229744 (N=8) = точная ED (формула print исправлена по
#   внешней ревизии 31.12.2026; trace(J,1) = sum<Z> + sum<XX> = -E точно);
#   E/N = -trace(J,1)/N = -1.229744 (N=8) = exact ED (the print formula was fixed per the
#   external review of 31.12.2026; trace(J,1) = sum<Z> + sum<XX> = -E exactly);
#   J[2j+1,2j+2] = <X_j X_{j+1}> = 0.5056;
#   J[0,1] = <Z_0> = 0.8525; J-мажорана: <gamma_a gamma_b> = i*J[a,b].
#   J[0,1] = <Z_0> = 0.8525; J-Majorana: <gamma_a gamma_b> = i*J[a,b].
#   Хотта-канал (N=8): <Y_B>_m = -m*pf(J_seq) — точно (worst 1.1e-16);
#   Hotta channel (N=8): <Y_B>_m = -m*pf(J_seq) — exact (worst 1.1e-16);
#   E_B = h(sqrt(<Z_B>^2+pf^2) - <Z_B>) — подтверждено полным Фоком (<=6.4e-6);
#   E_B = h(sqrt(<Z_B>^2+pf^2) - <Z_B>) — confirmed by full Fock space (<=6.4e-6);
#   E_A = <X_{A-1}X_A> + <X_A X_{A+1}> + h<Z_A> — точно (<=8.9e-16).
#   E_A = <X_{A-1}X_A> + <X_A X_{A+1}> + h<Z_A> — exact (<=8.9e-16).
import numpy as np

def build_J(N, h=1.0):
    """J-матрица ГС (мажорановая ковариация) критического TFI h=1, OBC.
    Фермионизация: X_jX_{j+1} = (c_j^dag - c_j)(c_{j+1}+c_{j+1}^dag).
    Знак VERIF (Fock N=8): J[2j+1,2j+2] = <X_j X_{j+1}> > 0; J[2j,2j+1] = <Z_j>.
    GS J-matrix (Majorana covariance) of the critical TFI h=1, OBC.
    Fermionization: X_jX_{j+1} = (c_j^dag - c_j)(c_{j+1}+c_{j+1}^dag).
    Sign VERIFIED (Fock N=8): J[2j+1,2j+2] = <X_j X_{j+1}> > 0; J[2j,2j+1] = <Z_j>."""
    M = np.zeros((2*N, 2*N))
    for j in range(N-1):
        M[2*j+1, 2*j+2] = 2.0;  M[2*j+2, 2*j+1] = -2.0
    for j in range(N):
        M[2*j, 2*j+1] = 2*h;    M[2*j+1, 2*j] = -2*h
    w, v = np.linalg.eig(M)
    J = np.zeros((2*N, 2*N))
    for k in range(2*N):
        if w[k].imag > 1e-10:
            wk = v[:, k] / np.linalg.norm(v[:, k])
            J += -2*np.imag(np.outer(wk, wk.conj()))
    return J

def hotta_seq(A, d):
    """Мажоранная последовательность канала Хотты (sigma^y_A):
    seq = [2A] + {2A+2..2B-1} + {2B+1}, B = A+d. Длина всегда чётная.
    Majorana sequence of the Hotta channel (sigma^y_A):
    seq = [2A] + {2A+2..2B-1} + {2B+1}, B = A+d. The length is always even."""
    B = A + d
    return sorted([2*A] + list(range(2*A+2, 2*B)) + [2*B+1])

def hotta_pf(J, A, d, pf_fast=None):
    """pf(J_seq) — открытый пфаффин канала Хотты. Всегда > 0 при d>=1.
    pf(J_seq) — the open Pfaffian of the Hotta channel. Always > 0 for d>=1."""
    if pf_fast is None:
        from pf_ltl import pf_fast
    seq = hotta_seq(A, d)
    n = len(seq)
    if n % 2: return 0.0
    sub = J[np.ix_(seq, seq)]
    return pf_fast(sub)

def hotta_response(J, A, d, m, pf_fast=None):
    """<Y_B>_m = -m * pf(J_seq) — точно (валидировано в полном Фоке, N=8).
    <Y_B>_m = -m * pf(J_seq) — exact (validated in full Fock space, N=8)."""
    return -m * hotta_pf(J, A, d, pf_fast)

def energy_budget(J, A, d, h=1.0, pf_fast=None):
    """E_A (стоимость измерения sigma^y_A) и E_B (максимум извлекаемой энергии).
    E_A (cost of the sigma^y_A measurement) and E_B (maximum extractable energy).
    E_A = <X_{A-1}X_A> + <X_A X_{A+1}> + h<Z_A>  (для A=0: только правый бонд + h<Z_0>);
    E_A = <X_{A-1}X_A> + <X_A X_{A+1}> + h<Z_A>  (for A=0: right bond only + h<Z_0>);
    E_B = h*(sqrt(<Z_B>^2 + pf^2) - <Z_B>)  ~ h*pf^2/(2<Z_B>) при малом pf.
    E_B = h*(sqrt(<Z_B>^2 + pf^2) - <Z_B>)  ~ h*pf^2/(2<Z_B>) for small pf.
    Обе формулы валидированы в полном Фоке (N=8).
    Both formulas are validated in full Fock space (N=8)."""
    if pf_fast is None:
        from pf_ltl import pf_fast
    pf = hotta_pf(J, A, d, pf_fast)
    B = A + d
    Z_B = J[2*B, 2*B+1]
    Z_A = J[2*A, 2*A+1]
    EA = h*Z_A
    if A > 0:   EA += J[2*A-1, 2*A]       # <X_{A-1}X_A>
    if B-1 >= A: EA += J[2*A+1, 2*A+2]    # <X_A X_{A+1}> (правый бонд / right bond)
    EB = h*(np.sqrt(Z_B**2 + pf**2) - Z_B)
    return {"E_A": float(EA), "E_B": float(EB), "pf": float(pf), "Z_B": float(Z_B)}

def spin_conventions():
    """Словарь конвенций (верифицировано против полного Фока N=6,8, совпадение 1e-15).
    Dictionary of conventions (verified against full Fock space, N=6,8, agreement 1e-15)."""
    return {
        "Majoranas": "gamma_{2j} = -(c_j + c_j^dag), gamma_{2j+1} = i(c_j - c_j^dag)",
        "Z_j": "-i*gamma_{2j}*gamma_{2j+1}",
        "X_jX_{j+1}": "-i*gamma_{2j+1}*gamma_{2j+2}",
        "X_j": "(prod_{l<j} Z_l)(c_j + c_j^dag) — без фазы, все j (вариант с фазой только для чётных j)",
        "Y_j": "-i*(prod_{l<j} Z_l)(c_j - c_j^dag) — единая форма, все j",
        "Y_j_phase_note": "строковая форма Y_j не совпадает с тензорной sigma^y по фазе/конвенции строки; на J и отклик канала Хотты НЕ влияет (J и отклик сверены независимо — внешняя ревизия 31.12.2026); фазу фиксировать при использовании Y_j вне пфаффинового движка | the string form of Y_j does not match the tensor sigma^y in phase/row convention; this does NOT affect J or the Hotta-channel response (J and the response are cross-checked independently — external review 31.12.2026); fix the phase explicitly when using Y_j outside the Pfaffian engine",
        "string_forms": "X_j = -(-i)^j * prod_{l<2j} gamma_l * gamma_{2j}; Y_j = -(-i)^j * prod_{l<2j} gamma_l * gamma_{2j+1}",
        "X_A sigma^y_A": "i*Z_A (операторное тождество, проверено / operator identity, verified)",
        "J": "Im <gamma_a gamma_b> = J[a,b] (BdG, OBC)",
        "J[odd,even]": "<X_j X_{j+1}> (положительный бонд / positive bond); J[2j+1,2j+2]",
        "J[even,odd]": "<Z_j> при j=2j,2j+1; иначе <X(prod Z)Y> класс / otherwise the <X(prod Z)Y> class",
        "odd_channel": "<Y_B>_m = -m*pf(J_seq), E_B = h(sqrt(Z_B^2+pf^2)-Z_B), m-независим / m-independent",
        "even_channel": "<T_B>_lambda: формула B, первая+последняя пара, знак -; замок PH^d = PH_c^d / formula B, first+last pair, minus sign; the PH^d = PH_c^d lock",
        "telescope": "Z_j Z_k = -gamma_{2j}gamma_{2j+1}gamma_{2k}gamma_{2k+1}; connected ZZ = (mixed 2-pt)^2",
        "pf_fast_limit": "LTL (pf_ltl.py) — снимает баг машины Q2b (55x при 2r>=128) / resolves the Q2b bug (55x at 2r>=128)",
    }

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import json
    print(json.dumps(spin_conventions(), indent=1, ensure_ascii=False))
    J = build_J(8)
    print("E/N(8) =", -J.trace(1)/8)  # = -1.229744 = ED (исправлено: была J.trace(1)/(2*8) -> +0.6149)
    # = -1.229744 = ED (fixed: it was J.trace(1)/(2*8) -> +0.6149)
    print("J[1,2] = <X_0X_1> =", J[1,2])
    print("J[0,1] = <Z_0> =", J[0,1])
    for A in range(0,5):
        r = energy_budget(J, A, 1)
        print(f"A={A}, d=1: E_A={r['E_A']:.6f}, E_B={r['E_B']:.6f}, pf={r['pf']:.6f}, Z_B={r['Z_B']:.6f}")
