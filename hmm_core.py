# -*- coding: utf-8 -*-
"""
hmm_core.py — ядро решения задачи 14.1 (рис. 14.18) из книги
O. Ibe "Markov Processes for Stochastic Modeling" (2nd ed., 2013).

Модель HMM задаётся параметрами lambda = (pi, A, B [, End]):
  pi   — начальные вероятности  P(X1 = Si)          (рёбра Begin -> Si),
  A    — матрица переходов между скрытыми состояниями a(i,j) = P(Xt+1=Sj | Xt=Si),
  B    — вероятности выброса     b(i,k) = P(Ot = vk | Xt = Si),
  End  — (необязательно) вероятности завершения a(i,End).

Задача 14.1:
  a) (декодирование) алгоритмом Витерби найти самый вероятный путь состояний,
     породивший наблюдение {ABBAB};
  b) (оценка) оценить вероятность P(O | lambda), что наблюдение {BAABA}
     эмитировано данной системой.

Только стандартная библиотека, сторонние зависимости не нужны.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

# Допуск при проверке сумм вероятностей (строки матриц должны суммироваться в 1).
SUM_TOL = 1e-6


class HMMError(ValueError):
    """Ошибка в задании параметров модели или наблюдательной последовательности."""


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

@dataclass
class HMM:
    """Скрытая марковская модель с конечным числом состояний и символов."""

    pi: List[float]                 # начальные вероятности, длина N
    A: List[List[float]]            # матрица переходов N x N
    B: List[List[float]]            # матрица выброса  N x M
    end: Optional[List[float]] = None   # вероятности перехода в End, длина N
    states: Optional[List[str]] = None  # имена состояний (по умолчанию S1..SN)
    symbols: Optional[List[str]] = None # имена символов   (по умолчанию o1..oM)

    # ------------------------------------------------------------------ utils
    def __post_init__(self) -> None:
        self.N = len(self.pi)
        if self.N == 0:
            raise HMMError("Модель должна содержать хотя бы одно состояние.")
        m = len(self.B[0]) if self.B else 0
        if m == 0:
            raise HMMError("Матрица выброса B не задана.")
        self.M = m
        if self.states is None:
            self.states = ["S%d" % (i + 1) for i in range(self.N)]
        if self.symbols is None:
            self.symbols = ["o%d" % (i + 1) for i in range(self.M)]

    def validate(self) -> List[str]:
        """Проверяет структуру модели. Бросает HMMError при грубых ошибках,
        возвращает список предупреждений (например, строки не суммируются в 1)."""
        n, m = self.N, self.M
        for x in self.pi:
            if not (0.0 <= x <= 1.0):
                raise HMMError("Вероятности pi должны лежать в [0, 1].")
        if len(self.A) != n or any(len(row) != n for row in self.A):
            raise HMMError("Матрица переходов A должна быть квадратной N x N.")
        if len(self.B) != n or any(len(row) != m for row in self.B):
            raise HMMError("Матрица выброса B должна быть размера N x M.")
        for row in self.A + self.B:
            for x in row:
                if not (0.0 <= x <= 1.0):
                    raise HMMError("Все вероятности должны лежать в [0, 1].")
        if self.end is not None:
            if len(self.end) != n:
                raise HMMError("Вектор End должен иметь длину N.")
            for x in self.end:
                if not (0.0 <= x <= 1.0):
                    raise HMMError("Вероятности End должны лежать в [0, 1].")

        warnings: List[str] = []
        if abs(sum(self.pi) - 1.0) > SUM_TOL:
            warnings.append("Начальные вероятности pi суммируются в %.6g, а не в 1." % sum(self.pi))
        for i in range(n):
            s = sum(self.A[i]) + (self.end[i] if self.end is not None else 0.0)
            if abs(s - 1.0) > SUM_TOL:
                warnings.append("Строка A для состояния %s: сумма %.6g (с End) не равна 1."
                                % (self.states[i], s))
            sb = sum(self.B[i])
            if abs(sb - 1.0) > SUM_TOL:
                warnings.append("Строка B для состояния %s: сумма %.6g не равна 1."
                                % (self.states[i], sb))
        return warnings

    def normalize(self) -> "HMM":
        """Делит каждую строку на её сумму (все строки становятся стохастическими)."""
        def scale(row):
            s = sum(row)
            return [x / s for x in row] if s > 0 else row
        self.pi = scale(self.pi)
        self.A = [scale(row) for row in self.A]
        self.B = [scale(row) for row in self.B]
        if self.end is not None:
            self.end = scale(self.end)
        return self

    def parse_observation(self, obs: Union[str, Sequence[str]]) -> List[int]:
        """Разбирает наблюдение в индексы символов.
        Односимвольные алфавиты: 'ABBAB'; многосимвольные: 'ab cd ab' (по разделителям)."""
        if isinstance(obs, (list, tuple)):
            tokens = list(obs)
        else:
            obs = obs.strip()
            if all(len(s) == 1 for s in self.symbols):
                tokens = list(obs.replace(" ", "").replace(",", ""))
            else:
                tokens = obs.replace(",", " ").split()
        idx = {}
        for k, s in enumerate(self.symbols):
            idx[s] = k
        out = []
        for t in tokens:
            if t not in idx:
                raise HMMError("Символ '%s' не входит в алфавит {%s}."
                               % (t, ", ".join(self.symbols)))
            out.append(idx[t])
        if not out:
            raise HMMError("Пустая наблюдательная последовательность.")
        return out

    # -------------------------------------------------------------- algorithms
    def viterbi(self, obs: Union[str, Sequence[str]]) -> dict:
        """Алгоритм Витерби: самый вероятный путь состояний для наблюдения obs.

        Возвращает dict:
          obs_idx  — индексы символов наблюдения,
          delta    — delta[t][i] (лучшая вероятность пути в состояние i к моменту t),
          psi      — psi[t][i] (предок на лучшем пути, None для t = 0),
          path     — лучший путь (индексы состояний),
          prob     — вероятность лучшего пути,
          path_end / prob_end — то же с учётом перехода в End (если end задан).
        """
        o = self.parse_observation(obs)
        n, T = self.N, len(o)
        delta: List[List[float]] = []
        psi: List[List[Optional[int]]] = []
        delta.append([self.pi[i] * self.B[i][o[0]] for i in range(n)])
        psi.append([None] * n)
        for t in range(1, T):
            d = [0.0] * n
            p = [0] * n
            for j in range(n):
                best_i, best_v = 0, delta[t - 1][0] * self.A[0][j]
                for i in range(1, n):
                    v = delta[t - 1][i] * self.A[i][j]
                    if v > best_v:
                        best_i, best_v = i, v
                d[j] = best_v * self.B[j][o[t]]
                p[j] = best_i
            delta.append(d)
            psi.append(p)

        def backtrack(last):
            path = [last]
            for t in range(T - 1, 0, -1):
                last = psi[t][last]
                path.append(last)
            path.reverse()
            return path

        last = max(range(n), key=lambda i: delta[-1][i])
        path = backtrack(last)
        res = {
            "obs_idx": o,
            "delta": delta,
            "psi": psi,
            "path": path,
            "prob": delta[-1][last],
        }
        if self.end is not None:
            last_e = max(range(n), key=lambda i: delta[-1][i] * self.end[i])
            res["path_end"] = backtrack(last_e)
            res["prob_end"] = delta[-1][last_e] * self.end[last_e]
        return res

    def forward(self, obs: Union[str, Sequence[str]]) -> dict:
        """Прямой (forward) алгоритм: вероятность наблюдения P(O | lambda).

        Возвращает dict:
          obs_idx — индексы символов,
          alpha   — alpha[t][i],
          prob    — P(O | lambda) = sum_i alpha_T(i),
          prob_end — та же вероятность с учётом перехода в End (если end задан).
        """
        o = self.parse_observation(obs)
        n, T = self.N, len(o)
        alpha = [[self.pi[i] * self.B[i][o[0]] for i in range(n)]]
        for t in range(1, T):
            prev = alpha[t - 1]
            row = []
            for j in range(n):
                s = 0.0
                for i in range(n):
                    s += prev[i] * self.A[i][j]
                row.append(s * self.B[j][o[t]])
            alpha.append(row)
        res = {"obs_idx": o, "alpha": alpha, "prob": sum(alpha[-1])}
        if self.end is not None:
            res["prob_end"] = sum(alpha[-1][i] * self.end[i] for i in range(n))
        return res

    def brute_force(self, obs: Union[str, Sequence[str]]) -> dict:
        """Полный перебор всех путей (учебная проверка прямых алгоритмов).
        Осторожно: T^n путей."""
        o = self.parse_observation(obs)
        n, T = self.N, len(o)
        total, best_p, best_path = 0.0, -1.0, None
        for path in itertools.product(range(n), repeat=T):
            p = self.pi[path[0]] * self.B[path[0]][o[0]]
            for t in range(1, T):
                p *= self.A[path[t - 1]][path[t]] * self.B[path[t]][o[t]]
            total += p
            if p > best_p:
                best_p, best_path = p, list(path)
        return {"obs_idx": o, "prob": total, "path": best_path, "path_prob": best_p}

    def sample(self, T: int, seed: Optional[int] = None) -> str:
        """Генерирует случайную последовательность из T наблюдений (для демонстрации
        задачи обучения). Результат корректно разбирается parse_observation."""
        rng = random.Random(seed)
        def pick(dist: Sequence[float]) -> int:
            r, acc = rng.random(), 0.0
            for i, p in enumerate(dist):
                acc += p
                if r <= acc:
                    return i
            return len(dist) - 1
        out = []
        s = pick(self.pi)
        for t in range(T):
            out.append(self.symbols[pick(self.B[s])])
            s = pick(self.A[s])
        if all(len(x) == 1 for x in self.symbols):
            return "".join(out)
        return " ".join(out)

    def baum_welch(self, obs: Union[str, Sequence[str]],
                   max_iter: int = 100, tol: float = 1e-9) -> dict:
        """Задача обучения (O. Ibe, §14.5.3): алгоритм Баума–Велча (EM-алгоритм).

        По одной наблюдательной последовательности obs переоценивает параметры
        lambda = (pi, A, B), монотонно увеличивая P(O | lambda). Вектор End
        не переоценивается (в §14.5.3 его нет): у обученной модели end = None.

        Прямые/обратные переменные считаются со скейлингом (коэффициенты c_t),
        поэтому алгоритм устойчив на длинных последовательностях; сходимость
        контролируется по log P(O | lambda): |ll_new - ll_old| < tol.

        Возвращает dict:
          model     — обученная модель HMM,
          history   — [{"iter", "log_prob", "prob"}] (iter 0 — до обучения),
          iterations— число выполненных итераций,
          converged — достигнут ли порог tol,
          log_prob / prob — финальные log P(O|lambda) и P(O|lambda),
          initial_log_prob — log P(O|lambda) исходной модели.
        """
        self.validate()          # отклоняет отрицательные/завышенные вероятности
        o = self.parse_observation(obs)
        n, m, T = self.N, self.M, len(o)
        pi = self.pi[:]
        A = [r[:] for r in self.A]
        B = [r[:] for r in self.B]

        def fb(pi_, A_, B_):
            """Прямой и обратный проходы со скейлингом: alpha, beta, log P(O|lambda)."""
            alpha = [[pi_[i] * B_[i][o[0]] for i in range(n)]]
            c = [sum(alpha[0]) or 1e-300]
            alpha[0] = [x / c[0] for x in alpha[0]]
            for t in range(1, T):
                prev = alpha[t - 1]
                row = []
                for j in range(n):
                    s = 0.0
                    for i in range(n):
                        s += prev[i] * A_[i][j]
                    row.append(s * B_[j][o[t]])
                ct = sum(row) or 1e-300
                alpha.append([x / ct for x in row])
                c.append(ct)
            beta = [[1.0] * n]
            for t in range(T - 2, -1, -1):
                row = []
                for i in range(n):
                    s = 0.0
                    for j in range(n):
                        s += A_[i][j] * B_[j][o[t + 1]] * beta[0][j]
                    row.append(s / c[t + 1])
                beta.insert(0, row)
            ll = sum(math.log(x) for x in c)  # P(O|lambda) = prod c_t
            return alpha, beta, ll

        def safe_exp(ll):
            return math.exp(ll) if ll > -700 else 0.0

        ll = fb(pi, A, B)[2]
        history = [{"iter": 0, "log_prob": ll, "prob": safe_exp(ll)}]
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            alpha, beta, _ = fb(pi, A, B)
            # E-step: gamma_t(i) и xi_t(i, j)
            gamma = []
            for t in range(T):
                g = [alpha[t][i] * beta[t][i] for i in range(n)]
                s = sum(g) or 1e-300
                gamma.append([x / s for x in g])
            xi = []
            for t in range(T - 1):
                mat = [[alpha[t][i] * A[i][j] * B[j][o[t + 1]] * beta[t + 1][j]
                        for j in range(n)] for i in range(n)]
                s = sum(sum(r) for r in mat) or 1e-300
                xi.append([[x / s for x in r] for r in mat])
            # M-step: переоценка pi, A, B (формулы §14.5.3)
            new_pi = gamma[0][:]
            new_A = []
            for i in range(n):
                den = sum(gamma[t][i] for t in range(T - 1))
                if den > 1e-300:
                    new_A.append([sum(xi[t][i][j] for t in range(T - 1)) / den
                                  for j in range(n)])
                else:                       # состояние ни разу не посещалось — равномерная строка
                    new_A.append([1.0 / n] * n)
            new_B = []
            for j in range(n):
                den = sum(gamma[t][j] for t in range(T))
                if den > 1e-300:
                    new_B.append([sum(gamma[t][j] for t in range(T) if o[t] == k) / den
                                  for k in range(m)])
                else:                       # состояние ни разу не посещалось — равномерная строка
                    new_B.append([1.0 / m] * m)
            pi, A, B = new_pi, new_A, new_B
            prev_ll = ll
            ll = fb(pi, A, B)[2]
            history.append({"iter": it, "log_prob": ll, "prob": safe_exp(ll)})
            if abs(ll - prev_ll) < tol:
                converged = True
                break
        model = HMM(pi=pi, A=A, B=B, end=None,
                    states=list(self.states), symbols=list(self.symbols))
        return {"model": model, "history": history, "iterations": it,
                "converged": converged, "log_prob": ll, "prob": safe_exp(ll),
                "initial_log_prob": history[0]["log_prob"]}

    # ------------------------------------------------------------------- json
    def to_dict(self) -> dict:
        d = {"pi": self.pi, "A": self.A, "B": self.B,
             "states": self.states, "symbols": self.symbols}
        if self.end is not None:
            d["end"] = self.end
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HMM":
        return cls(pi=list(d["pi"]), A=[list(r) for r in d["A"]],
                   B=[list(r) for r in d["B"]], end=d.get("end"),
                   states=d.get("states"), symbols=d.get("symbols"))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "HMM":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def ibe_14_1() -> HMM:
    """Модель из задачи 14.1, рис. 14.18 книги O. Ibe."""
    return HMM(
        pi=[0.6, 0.4],                       # Begin -> 1 (0.6), Begin -> 2 (0.4)
        A=[[0.4, 0.4],                       # 1 -> 1 (0.4), 1 -> 2 (0.4)
           [0.3, 0.3]],                      # 2 -> 1 (0.3), 2 -> 2 (0.3)
        B=[[0.5, 0.5],                       # 1 -> A (0.5), 1 -> B (0.5)
           [0.2, 0.8]],                      # 2 -> A (0.2), 2 -> B (0.8)
        end=[0.2, 0.4],                      # 1 -> End (0.2), 2 -> End (0.4)
        states=["1", "2"],
        symbols=["A", "B"],
    )


def random_hmm(n: int, m: int, seed: Optional[int] = None,
               states: Optional[List[str]] = None,
               symbols: Optional[List[str]] = None) -> HMM:
    """Модель со случайными параметрами (нормированные равномерные величины) —
    типичный начальный старт для алгоритма Баума–Велча."""
    rng = random.Random(seed)
    def row(k):
        xs = [rng.random() + 1e-6 for _ in range(k)]
        s = sum(xs)
        return [x / s for x in xs]
    return HMM(pi=row(n), A=[row(n) for _ in range(n)], B=[row(m) for _ in range(n)],
               states=states, symbols=symbols)

# ---------------------------------------------------------------------------
# Форматирование таблиц для вывода
# ---------------------------------------------------------------------------

def fmt(x: float) -> str:
    """Число вероятности для таблиц."""
    return "%.8g" % x


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    cells = [list(headers)] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    sep = "-+-".join("-" * w for w in widths)
    lines = [" | ".join(h.rjust(widths[i]) for i, h in enumerate(cells[0])), sep]
    lines += [" | ".join(c.rjust(widths[i]) for i, c in enumerate(r)) for r in cells[1:]]
    return "\n".join(lines)


def format_viterbi_table(hmm: HMM, res: dict) -> str:
    """Таблица динамики Витерби: delta и psi по всем состояниям и моментам."""
    T = len(res["obs_idx"])
    headers, rows = ["t", "набл"], []
    for i in range(hmm.N):
        headers += ["delta(%s)" % hmm.states[i], "psi(%s)" % hmm.states[i]]
    for t in range(T):
        sym = hmm.symbols[res["obs_idx"][t]]
        row = [str(t + 1), sym]
        for i in range(hmm.N):
            psi = res["psi"][t][i]
            row += [fmt(res["delta"][t][i]), hmm.states[psi] if psi is not None else "-"]
        rows.append(row)
    return _table(headers, rows)


_SUBS = "₀₁₂₃₄₅₆₇₈₉"


def _sub(n: int) -> str:
    return "".join(_SUBS[int(d)] for d in str(n))


def _num(x: float) -> str:
    """Компактная запись числа для вывода (как в примерах книги)."""
    if x == 0:
        return "0"
    if 1e-4 <= abs(x) < 1e7:
        return ("%.10f" % x).rstrip("0").rstrip(".")
    return "%.4g" % x


def format_viterbi_example(hmm: HMM, res: dict) -> str:
    """Пошаговое решение алгоритма Витерби в стиле примеров книги (§14.5.2):
    инициализация, рекурсия по каждому t, завершение, обратный ход и ответ."""
    o = res["obs_idx"]
    delta, psi = res["delta"], res["psi"]
    n, T = hmm.N, len(o)
    st = hmm.states
    out = []
    # --- инициализация
    out.append("Инициализация:")
    sym0 = hmm.symbols[o[0]]
    for i in range(n):
        out.append("  δ₁(%s) = π(%s)·b(%s,%s) = (%s)(%s) = %s"
                   % (st[i], st[i], st[i], sym0,
                      _num(hmm.pi[i]), _num(hmm.B[i][o[0]]), _num(delta[0][i])))
    out.append("  ψ₁(i) = 0 для всех состояний")
    # --- рекурсия
    for t in range(1, T):
        sym = hmm.symbols[o[t]]
        out.append("")
        out.append("Рекурсия при t = %d (наблюдение %s):" % (t + 1, sym))
        for j in range(n):
            prods = [delta[t - 1][i] * hmm.A[i][j] for i in range(n)]
            best = max(prods)
            argms = [st[i] for i in range(n)
                     if abs(prods[i] - best) <= 1e-12 * max(1.0, abs(best))]
            pairs = "; ".join("(%s)(%s)" % (_num(delta[t - 1][i]), _num(hmm.A[i][j]))
                              for i in range(n))
            vals = "; ".join(_num(p) for p in prods)
            out.append("  δ%s(%s) = max{%s}(%s) = max{%s}(%s) = %s,   ψ%s(%s) = %s"
                       % (_sub(t + 1), st[j], pairs, _num(hmm.B[j][o[t]]),
                          vals, _num(hmm.B[j][o[t]]), _num(delta[t][j]),
                          _sub(t + 1), st[j], " или ".join(argms)))
    # --- завершение
    out.append("")
    out.append("Завершение:")
    out.append("  P* = max{%s} = max{%s} = %s,   q%s* = %s"
               % ("; ".join("δ%s(%s)" % (_sub(T), st[i]) for i in range(n)),
                  "; ".join(_num(delta[T - 1][i]) for i in range(n)),
                  _num(res["prob"]), _sub(T), st[res["path"][-1]]))
    # --- обратный ход
    if T > 1:
        out.append("")
        out.append("Обратный ход:")
        for tb in range(T - 1, 0, -1):
            out.append("  q%s* = ψ%s(q%s*) = ψ%s(%s) = %s"
                       % (_sub(tb), _sub(tb + 1), _sub(tb + 1), _sub(tb + 1),
                          st[res["path"][tb]], st[res["path"][tb - 1]]))
    out.append("")
    out.append("Таким образом, наиболее вероятна последовательность состояний: {%s},  P* = %s"
               % (" → ".join(st[i] for i in res["path"]), _num(res["prob"])))
    return "\n".join(out)


def format_forward_example(hmm: HMM, res: dict) -> str:
    """Пошаговое решение прямого алгоритма в стиле примеров книги (§14.5.1,
    пример 14.1): шаг инициализации, индукционный шаг по каждому t, шаг завершения."""
    o = res["obs_idx"]
    alpha = res["alpha"]
    n, T = hmm.N, len(o)
    st = hmm.states
    out = []
    # --- шаг инициализации
    out.append("Шаг инициализации:")
    sym0 = hmm.symbols[o[0]]
    for i in range(n):
        out.append("  α₁(%s) = π(%s)·b(%s,%s) = (%s)(%s) = %s"
                   % (st[i], st[i], st[i], sym0,
                      _num(hmm.pi[i]), _num(hmm.B[i][o[0]]), _num(alpha[0][i])))
    # --- индукционный шаг
    for t in range(1, T):
        sym = hmm.symbols[o[t]]
        out.append("")
        out.append("Индукционный шаг при t = %d (наблюдение %s):" % (t + 1, sym))
        for j in range(n):
            terms = " + ".join("(%s)(%s)" % (_num(hmm.A[i][j]), _num(alpha[t - 1][i]))
                               for i in range(n))
            out.append("  α%s(%s) = {%s}(%s) = %s"
                       % (_sub(t + 1), st[j], terms, _num(hmm.B[j][o[t]]), _num(alpha[t][j])))
    # --- шаг завершения
    out.append("")
    out.append("Шаг завершения:")
    out.append("  P[O | λ] = %s = %s = %s"
               % (" + ".join("α%s(%s)" % (_sub(T), st[i]) for i in range(n)),
                  " + ".join(_num(alpha[T - 1][i]) for i in range(n)),
                  _num(res["prob"])))
    return "\n".join(out)


def format_forward_table(hmm: HMM, res: dict) -> str:
    """Таблица прямых переменных alpha."""
    headers = ["t", "набл"] + ["alpha(%s)" % hmm.states[i] for i in range(hmm.N)]
    rows = []
    for t in range(len(res["obs_idx"])):
        sym = hmm.symbols[res["obs_idx"][t]]
        rows.append([str(t + 1), sym] + [fmt(res["alpha"][t][i]) for i in range(hmm.N)])
    return _table(headers, rows)


def format_baum_welch_table(res: dict) -> str:
    """Таблица сходимости Баума–Велча: итерация, log P(O|lambda), P(O|lambda)."""
    headers = ["итер.", "log P(O|lambda)", "P(O|lambda)"]
    rows = []
    for h in res["history"]:
        prob = fmt(h["prob"]) if h["prob"] > 0 else "~0"
        rows.append([str(h["iter"]), "%.10f" % h["log_prob"], prob])
    return _table(headers, rows)

def format_model(hmm: HMM) -> str:
    """Человекочитаемое описание модели."""
    lines = ["pi  = " + ", ".join("%s=%s" % (s, fmt(v)) for s, v in zip(hmm.states, hmm.pi))]
    lines.append("A   = [")
    for i, row in enumerate(hmm.A):
        lines.append("      " + ", ".join(fmt(x) for x in row) + ",   # из " + hmm.states[i])
    lines.append("    ]")
    lines.append("B   = [")
    for i, row in enumerate(hmm.B):
        lines.append("      " + ", ".join(fmt(x) for x in row) + ",   # из " + hmm.states[i]
                     + " (символы: " + ", ".join(hmm.symbols) + ")")
    lines.append("    ]")
    if hmm.end is not None:
        lines.append("End = " + ", ".join("%s=%s" % (s, fmt(v))
                                          for s, v in zip(hmm.states, hmm.end)))
    return "\n".join(lines)
