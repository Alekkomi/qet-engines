# QET Simulation Engines — Quantum Energy Teleportation (spin / harmonic chains)
# QET: движки симуляций — квантовая телепортация энергии (спиновые / гармонические цепочки)

Движки для симуляций квантовой телепортации энергии (QET) на гармонических и
спиновых цепочках плюс быстрый точный пфаффиан (LTL-канонизация). Это продолжение
симулятора Икеды из соседнего репозитория
[qet-ikeda-simulator](https://github.com/Alekkomi/qet-ikeda-simulator):
модель Хотты обобщена с двух кубитов до цепочек с точными проверками
(свободные фермионы / BdG-ковариации).

Engines for simulations of Quantum Energy Teleportation (QET) on harmonic and spin
chains, plus a fast exact Pfaffian (LTL canonization). This extends the Ikeda
simulator of the companion repository
[qet-ikeda-simulator](https://github.com/Alekkomi/qet-ikeda-simulator)
beyond the two-qubit model to chain models with exact checks (free fermions /
BdG covariances).

**QET — телепортация ЭНЕРГИИ, не материи.** Запутанность позволяет локально
извлечь энергию из вакуума без прямого обмена сигналом между Алисой и Бобом.

**QET teleports ENERGY, not matter.** Entanglement allows local energy to be
extracted from the vacuum without any direct signal exchange between Alice and Bob.

## Что здесь / What is here

- **Спиновой движок** (`engines/engines_v8_spin.py`): критическая цепочка Изинга
  в поперечном поле (h = 1, открытые границы), гауссово-BdG представление свободных
  фермионов; канал Хотты `<Y_B>_m = -m*pf(J_seq)`, энергобюджет `E_A`/`E_B`,
  словарь спиновых конвенций.
  **Spin engine** (`engines/engines_v8_spin.py`): critical transverse-field Ising
  chain (h = 1, open boundary), Gaussian/BdG free-fermion representation; Hotta
  channel `<Y_B>_m = -m*pf(J_seq)`, energy budget `E_A`/`E_B`, spin conventions
  dictionary.
- **Гармонический движок** (`engines/engines_v6.py`): точечный приёмник
  (`eta_max = L_B^2/4 ~ 1/(16*pi^2*d^4)`) и **оконный приёмник** (задача Пуассона
  на окне из W узлов); массивная цепочка через функцию Бесселя K_0. Нулевая мода
  безмассовой цепочки вырезается проекцией (`project_zero_mode=True`) — все
  абсолютные E_B числа не зависят от регуляризатора.
  **Harmonic engine** (`engines/engines_v6.py`): point receiver
  (`eta_max = L_B^2/4 ~ 1/(16*pi^2*d^4)`) and a **windowed receiver** (Poisson
  problem on a window of W sites); massive chain via the Bessel function K_0.
  The zero mode of the massless chain is projected out (`project_zero_mode=True`)
  — all absolute E_B numbers are regulator-independent.
- **Пфаффиан** (`engines/pf_ltl.py`): точный пфаффиан через LTL-канонизацию с
  колончатым пивотингом; O(n^3), ~124 мс на 400x400 (среда ревизии), совпадение
  с разложением по строке до 1e-15.
  **Pfaffian** (`engines/pf_ltl.py`): exact Pfaffian via LTL canonization with
  column pivoting; O(n^3), ~124 ms at 400x400 (revision environment), agreement
  with expansion-by-row up to 1e-15.

## Что здесь нового / What is new here

1. **Замкнутые формулы условных состояний (d >= 3)** для спинового протокола QET:
   все условные средние сводятся к 2- и 4-точечным пфаффинам
   `<O>_lambda = [<O> + s1*<Oq1> + s2*<Oq2> + s1*s2*<Oq1q2>]/D`,
   валидировано до 1e-16 против полного фоковского пространства (N = 8).
   1. **Closed-form conditional states (d >= 3)** for the spin QET protocol:
      all conditional observables reduce to 2- and 4-point Pfaffians
      `<O>_lambda = [<O> + s1*<Oq1> + s2*<Oq2> + s1*s2*<Oq1q2>]/D`,
      validated to 1e-16 against exact Fock-space calculations (N = 8).
2. **Архитектура «окно-приёмник»**: окно ширины ~ d вместо точечного приёмника:
   спад эффективности меняется с `d^-4` (точечный, фит -3.99) на `d^-3.54`
   (окно W = d), выигрыш окно/точка растёт ~ `d^0.45` (14x при d = 10, 78x при
   d = 320; N = 3000, чистое от регуляризатора состояние).
   2. **Windowed receiver architecture**: a receiving window of width ~ d
      replaces the point receiver: efficiency falloff changes from `d^-4`
      (point, fitted -3.99) to `d^-3.54` (window W = d), the window/point gain
      growing as ~ `d^0.45` (14x at d = 10, 78x at d = 320; N = 3000,
      regulator-clean state).
3. **Количественный словарь знаковой асимметрии** для сопутствующей аналоговой
   (магнитной) системы: правильный ключ — канал жив; чужой ключ или обращённая
   мода — видимость ~1000% (см. сопутствующий отчёт; здесь — только движки
   симуляций).
   3. **Quantitative sign-asymmetry dictionary** for the companion analog
      (magnetic) system: correct key — the channel is alive; wrong key or
      reversed mode — visibility ~1000% (see the companion report; this repo
      ships the simulation engines only).

**Примечание / NOTE.** Прежние числа выигрыша окна 235x/717x/1e5x были артефактом
регуляризатора нулевой моды в C_AA и сняты ревизией 31.12.2026 (см. пункт 2 выше
и self_test.py). Энергобюджет `E_B <= E_A` проверен во всех точках.

**NOTE.** Earlier window-gain figures of 235x/717x/1e5x were artifacts of the
zero-mode regularizer in C_AA and are superseded as of the 31.12.2026 review
(see item 2 above and self_test.py). The energy budget `E_B <= E_A` is verified
at all sampled points.

## Эталоны (воспроизводятся self_test.py) / Benchmarks (reproduced by self_test.py)

Проверок: 14; итог — `SELF-TEST: ALL OK`. / 14 checks; final line — `SELF-TEST: ALL OK`.

| Проверка / Check | Эталон / Reference | Ожидание / Target |
| --- | --- | --- |
| `<Z_0>`, `<X_0 X_1>` (TFIM, N = 8) | 0.8525 / 0.5056 | точная диагонализация / exact diagonalization |
| `E/N = -trace(J,1)/N` (N = 8) | -1.229744 | точная диагонализация / exact diagonalization |
| Канал Хотты / Hotta channel `pf(J_seq)`, d = 1..5 | все > 0 | полное фоковское пространство, ≤ 1.1e-16 / full Fock space, ≤ 1.1e-16 |
| Энергобюджет (A = 0, d = 3) / energy budget | `E_A` = 1.358033, `E_B` = 5.46e-4 | `E_B < E_A` |
| `C_AA` (N = 600, A = 300, проекция / projected) | 1.038098 | не зависит от eps до 1e-4 / eps-independent to 1e-4 |
| `L_B(d)*d^2` (d = 10 / 50) | 0.15970 / 0.16286 | предел `1/(2*pi)` = 0.15915 |
| Выигрыш окна / window gain (W = d/W = 1, s = 0.01) | 5.49x (d = 10), 9.54x (d = 50) | — |
| Отношение `eta_max` при удвоении d / per d-doubling | 16.2 | `d^-4` |
| Пфаффиан / Pfaffian, 40 матриц | макс. отн. откл. < 1e-14 | vs разложение по строке / vs expansion-by-row |

## Установка / Installation

    pip install numpy scipy

## Запуск / Running

Из корня репозитория / From the repository root:

    python scripts/self_test.py

## Структура репозитория / Repository layout

    qet-engines/
    ├── engines/
    │   ├── engines_v8_spin.py # спиновая QET (TFIM) / spin QET (TFIM)
    │   ├── engines_v6.py      # гармоническая QET / harmonic QET
    │   └── pf_ltl.py          # точный пфаффиан (LTL) / exact Pfaffian (LTL)
    ├── scripts/
    │   └── self_test.py       # эталонный прогон / benchmark run
    ├── LICENSE                # MIT
    └── README.md              # этот README / this README

Симулятор Икеды (два кубита, SIM + IBM, v1–v5) — в соседнем репозитории
[qet-ikeda-simulator](https://github.com/Alekkomi/qet-ikeda-simulator).

The Ikeda simulator (two qubits, SIM + IBM, v1–v5) lives in the companion
repository [qet-ikeda-simulator](https://github.com/Alekkomi/qet-ikeda-simulator).

## Ссылки / References

- M. Hotta, Phys. Rev. D 78, 045006 (2008), arXiv:0803.0348 — протокол спиновой
  QET / the spin QET protocol.
- Hotta et al., arXiv:0908.2674 — спин против осцилляторов: спад QET / spin vs
  oscillator QET decay.
- K. Ikeda, Phys. Rev. Applied 20, 024051 (2023), arXiv:2301.02666 — демонстратор
  QET на железе (открытый код) / hardware QET demo (open code); K. Ikeda,
  Phys. Rev. D 110, 096010 (2024).
- Много приёмников QET / multi-receiver QET (MISO): arXiv:2408.07997.

## License / Лицензия

MIT — see LICENSE. / MIT — см. LICENSE.

