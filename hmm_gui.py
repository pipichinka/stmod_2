# -*- coding: utf-8 -*-
"""
hmm_gui.py — графический интерфейс программы решения задачи 14.1 (O. Ibe, рис. 14.18).

Интерфейс открывается в браузере локально (используется только стандартная
библиотека Python, ничего устанавливать не нужно):

  python3 hmm_gui.py            # запустить и открыть браузер (порт 8765)
  python3 hmm_gui.py --port 9000
  python3 hmm_gui.py --no-browser

Возможности:
  * произвольное число скрытых состояний N и символов алфавита M;
  * все веса цепи Марка задаются в таблицах: начальные вероятности pi,
    матрица переходов A, вероятности завершения End, матрица выброса B;
  * проверка модели (строки суммируются в 1);
  * наглядный граф модели сразу под таблицами весов
    (если в системе установлен graphviz dot);
  * a) алгоритм Витерби для первой последовательности наблюдений;
  * b) прямой алгоритм (forward) — вероятность второй последовательности;
  * c) задача обучения — алгоритм Баума–Велча.
"""

from __future__ import annotations

import argparse
import base64
import html
import shutil
import subprocess
import sys# -*- coding: utf-8 -*-
"""
hmm_gui.py — графический интерфейс программы решения задачи 14.1 (O. Ibe, рис. 14.18).

Интерфейс открывается в браузере локально (используется только стандартная
библиотека Python, ничего устанавливать не нужно):

  python3 hmm_gui.py            # запустить и открыть браузер (порт 8765)
  python3 hmm_gui.py --port 9000
  python3 hmm_gui.py --no-browser
  python3 hmm_gui.py --no-train # скрыть пункт c) — задачу обучения (Баум–Велч)

Возможности:
  * произвольное число скрытых состояний N и символов алфавита M;
  * все веса цепи Марка задаются в таблицах: начальные вероятности pi,
    матрица переходов A, вероятности завершения End, матрица выходных символов B;
  * проверка модели (строки суммируются в 1);
  * наглядный граф модели сразу под таблицами весов
    (если в системе установлен graphviz dot);
  * a) алгоритм Витерби для первой последовательности наблюдений;
  * b) прямой алгоритм (forward) — вероятность второй последовательности;
  * c) задача обучения — алгоритм Баума–Велча.
"""

from __future__ import annotations

import argparse
import base64
import html
import shutil
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from hmm_core import (HMM, HMMError, fmt, format_baum_welch_table, format_forward_example,
                      format_model, format_viterbi_example, ibe_14_1, random_hmm)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Показывать ли пункт c) (задача обучения, Баум–Велч); выключается флагом --no-train
SHOW_TRAIN = True


# ---------------------------------------------------------------------------
# Значения формы (модель + наблюдения) — всё в виде строк/чисел, без состояния сервера
# ---------------------------------------------------------------------------

def default_values() -> dict:
    """Значения по умолчанию — модель задачи 14.1."""
    h = ibe_14_1()
    return {"n": h.N, "m": h.M, "states": list(h.states), "symbols": list(h.symbols),
            "pi": list(h.pi), "A": [r[:] for r in h.A], "end": list(h.end),
            "B": [r[:] for r in h.B],
            "obs_v": "ABBAB", "obs_p": "BAABA",
            "obs_t": "AABBAABABBABABBBAABB", "train_iters": "100", "train_tol": "1e-9",
            "train_random": False, "train_seed": "12345"}


def blank_values(n: int, m: int) -> dict:
    """Пустая модель n состояний, m символов: равномерные вероятности."""
    return {"n": n, "m": m,
            "states": ["S%d" % (i + 1) for i in range(n)],
            "symbols": [LETTERS[i % 26] for i in range(m)],
            "pi": [1.0 / n] * n,
            "A": [[1.0 / n] * n for _ in range(n)],
            "end": [0.0] * n,
            "B": [[1.0 / m] * m for _ in range(n)],
            "obs_v": "", "obs_p": "",
            "obs_t": "", "train_iters": "100", "train_tol": "1e-9",
            "train_random": False, "train_seed": "12345"}


def num(x) -> str:
    """Число -> короткая строка для поля ввода."""
    return "%.10g" % x


def to_float(s: str) -> float:
    return float(s.strip().replace(",", "."))


def values_from_form(qs) -> tuple:
    """Собирает значения из POST-формы. Возвращает (values, errors)."""
    errors = []

    def get(name, default=""):
        return qs.get(name, [default])[0].strip()

    def get_float(name):
        raw = get(name, "0")
        try:
            return to_float(raw)
        except ValueError:
            errors.append("Поле «%s»: значение «%s» не является числом." % (name, raw))
            return 0.0

    try:
        n = max(1, min(8, int(get("n_states", "2"))))
        m = max(1, min(8, int(get("n_symbols", "2"))))
    except ValueError:
        n, m = 2, 2

    v = blank_values(n, m)
    v["states"] = [get("st_%d" % i) or "S%d" % (i + 1) for i in range(n)]
    v["symbols"] = [get("sy_%d" % j) or LETTERS[j % 26] for j in range(m)]
    v["pi"] = [get_float("pi_%d" % i) for i in range(n)]
    v["A"] = [[get_float("a_%d_%d" % (i, j)) for j in range(n)] for i in range(n)]
    v["end"] = [get_float("end_%d" % i) for i in range(n)]
    v["B"] = [[get_float("b_%d_%d" % (i, j)) for j in range(m)] for i in range(n)]
    v["obs_v"] = get("obs_v")
    v["obs_p"] = get("obs_p")
    v["obs_t"] = get("obs_t")
    v["train_iters"] = get("train_iters", "100") or "100"
    v["train_tol"] = get("train_tol", "1e-9") or "1e-9"
    v["train_random"] = qs.get("train_random") == ["on"]
    v["train_seed"] = get("train_seed", "12345") or "12345"
    return v, errors


def values_to_hmm(v: dict) -> HMM:
    return HMM(pi=v["pi"], A=v["A"], B=v["B"], end=v["end"],
               states=v["states"], symbols=v["symbols"])


def values_from_hmm(h: HMM, v: dict) -> dict:
    """Переносит параметры модели обратно в значения формы (после нормализации)."""
    v = dict(v)
    v["pi"] = list(h.pi); v["A"] = [r[:] for r in h.A]; v["B"] = [r[:] for r in h.B]
    if h.end is not None:
        v["end"] = list(h.end)
    return v


def rebuild_values(v: dict, n: int, m: int) -> dict:
    """Меняет размеры модели, сохраняя уже введённые значения на пересечении."""
    nv = blank_values(n, m)
    for i in range(n):
        nv["states"][i] = v["states"][i] if i < len(v["states"]) else nv["states"][i]
        nv["pi"][i] = v["pi"][i] if i < len(v["pi"]) else nv["pi"][i]
        nv["end"][i] = v["end"][i] if i < len(v["end"]) else nv["end"][i]
        for j in range(n):
            if i < len(v["A"]) and j < len(v["A"][i]):
                nv["A"][i][j] = v["A"][i][j]
        for j in range(m):
            if i < len(v["B"]) and j < len(v["B"][i]):
                nv["B"][i][j] = v["B"][i][j]
    for j in range(m):
        nv["symbols"][j] = v["symbols"][j] if j < len(v["symbols"]) else nv["symbols"][j]
    nv["obs_v"], nv["obs_p"] = v["obs_v"], v["obs_p"]
    for k in ("obs_t", "train_iters", "train_tol", "train_random", "train_seed"):
        nv[k] = v[k]
    return nv


# ---------------------------------------------------------------------------
# Граф модели через graphviz (необязательно)
# ---------------------------------------------------------------------------

def graph_png_b64(v: dict):
    """Рисует граф модели утилитой dot. Возвращает base64 PNG или None."""
    dot_path = shutil.which("dot")
    if not dot_path:
        return None
    lines = ["digraph HMM {", "  rankdir=LR;",
             '  node [fontname="DejaVu Sans", fontsize=12];',
             '  edge [fontname="DejaVu Sans", fontsize=11];',
             '  Begin [shape=box, style="rounded"];',
             '  End [shape=box, style="rounded"];']
    for i in range(v["n"]):
        lines.append('  S%d [shape=circle, label="%s"];' % (i, html.escape(v["states"][i], quote=True)))
    for j in range(v["m"]):
        lines.append('  O%d [shape=box, style="rounded", color=gray60, label="%s"];'
                     % (j, html.escape(v["symbols"][j], quote=True)))
    for i in range(v["n"]):
        if v["pi"][i] > 0:
            lines.append('  Begin -> S%d [label="%s"];' % (i, num(v["pi"][i])))
        for j in range(v["n"]):
            if v["A"][i][j] > 0:
                lines.append('  S%d -> S%d [label="%s"];' % (i, j, num(v["A"][i][j])))
        if v["end"][i] > 0:
            lines.append('  S%d -> End [label="%s"];' % (i, num(v["end"][i])))
        for j in range(v["m"]):
            if v["B"][i][j] > 0:
                lines.append('  S%d -> O%d [label="%s"];' % (i, j, num(v["B"][i][j])))
    lines.append("  { rank=same; " + "; ".join("S%d" % i for i in range(v["n"])) + "; }")
    lines.append("}")
    try:
        proc = subprocess.run([dot_path, "-Tpng", "-Gdpi=110"],
                              input="\n".join(lines).encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        if proc.returncode == 0 and proc.stdout:
            return base64.b64encode(proc.stdout).decode("ascii")
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

CSS = """
:root { --acc:#2456a6; --bg:#f4f6fa; --card:#ffffff; --line:#d7dde8; --txt:#1c2330; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", system-ui, Arial, sans-serif; background:var(--bg);
       color:var(--txt); margin:0; padding:24px; }
.wrap { max-width:1150px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 2px; color:var(--acc); }
.sub { color:#5a6577; font-size:13px; margin-bottom:18px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
        padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 3px rgba(20,40,80,.06); }
.card h2 { font-size:15px; margin:0 0 12px; color:var(--acc); }
table.grid { border-collapse:collapse; }
table.grid td, table.grid th { border:1px solid var(--line); padding:3px; font-size:13px; }
table.grid th { background:#eef2f9; font-weight:600; padding:4px 8px; }
input.cell { width:74px; border:none; text-align:right; font:inherit; font-size:13px;
             padding:3px 5px; background:#fffdf6; }
input.cell:focus { outline:2px solid var(--acc); background:#fff; }
input.name { width:100%; border:none; font:inherit; font-size:13px; padding:3px 5px;
             background:transparent; text-align:center; }
input.name:focus { outline:2px solid var(--acc); background:#fff; }
input.obs { width:260px; font:inherit; font-size:14px; padding:6px 8px;
            border:1px solid var(--line); border-radius:6px; }
button { font:inherit; font-size:14px; padding:7px 16px; border-radius:7px;
         border:1px solid var(--acc); background:var(--acc); color:#fff; cursor:pointer; }
button:hover { filter:brightness(1.1); }
button.sec { background:#fff; color:var(--acc); }
button.big { font-size:16px; padding:10px 26px; }
.row { display:flex; gap:22px; flex-wrap:wrap; align-items:flex-start; }
pre.tbl { font-family:"Cascadia Mono",Consolas,monospace; font-size:13px; background:#f0f4fb;
          border:1px solid var(--line); border-radius:8px; padding:10px 14px; overflow-x:auto; }
.result { border-left:4px solid #2e7d32; background:#f1f8f1; padding:10px 14px;
          border-radius:0 8px 8px 0; margin:10px 0; font-size:15px; }
.result b { font-family:Consolas,monospace; }
.warn { border-left:4px solid #b8860b; background:#fdf6e3; padding:8px 14px;
        border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
.err { border-left:4px solid #b3261e; background:#fdeeed; padding:8px 14px;
       border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
.ok { border-left:4px solid #2e7d32; background:#f1f8f1; padding:8px 14px;
      border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
label { font-size:14px; }
textarea { width:100%; height:90px; font-family:Consolas,monospace; font-size:12px;
           border:1px solid var(--line); border-radius:6px; padding:8px; }
.small { font-size:12px; color:#5a6577; }
img.graph { max-width:100%; border:1px solid var(--line); border-radius:8px; background:#fff; }
select { font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; }
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def render_page(v: dict, messages: list, results_html: str, graph_b64) -> str:
    n, m = v["n"], v["m"]
    parts = []
    parts.append("<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>")
    parts.append("<title>HMM — задача 14.1 (O. Ibe)</title><style>%s</style></head><body><div class='wrap'>" % CSS)
    parts.append("<form method='post' action='/'>")

    # ---- размеры модели
    parts.append("<div class='card'><h2>Размеры модели</h2><div class='row'>")
    parts.append("<label>Скрытых состояний N: <select name='n_states'>" +
                 "".join("<option value='%d'%s>%d</option>" % (k, " selected" if k == n else "", k)
                         for k in range(1, 9)) + "</select></label>")
    parts.append("<label>Символов в алфавите M: <select name='n_symbols'>" +
                 "".join("<option value='%d'%s>%d</option>" % (k, " selected" if k == m else "", k)
                         for k in range(1, 9)) + "</select></label>")
    parts.append("<button class='sec' name='action' value='rebuild'>Перестроить таблицы</button>")
    parts.append("<button class='sec' name='action' value='load_example'>Загрузить пример 14.1</button>")
    parts.append("</div></div>")

    # ---- начальные вероятности
    parts.append("<div class='card'><h2>Начальные вероятности &pi; (рёбра Begin &rarr; состояние)</h2>")
    parts.append("<table class='grid'><tr>")
    for i in range(n):
        parts.append("<th><input class='name' name='st_%d' value='%s' title='имя состояния'></th>" % (i, esc(v["states"][i])))
    parts.append("</tr><tr>")
    for i in range(n):
        parts.append("<td><input class='cell' style='width:100%%' name='pi_%d' value='%s'></td>" % (i, num(v["pi"][i])))
    parts.append("</tr></table></div>")

    # ---- матрица переходов + End
    parts.append("<div class='card'><h2>Матрица переходов A (строка — «из состояния», столбец — «в состояние»)</h2>")
    parts.append("<table class='grid'><tr><th>из \\ в</th>")
    for j in range(n):
        parts.append("<th>%s</th>" % esc(v["states"][j]))
    parts.append("<th>&rarr; End</th></tr>")
    for i in range(n):
        parts.append("<tr><th>%s</th>" % esc(v["states"][i]))
        for j in range(n):
            parts.append("<td><input class='cell' name='a_%d_%d' value='%s'></td>" % (i, j, num(v["A"][i][j])))
        parts.append("<td><input class='cell' name='end_%d' value='%s'></td></tr>" % (i, num(v["end"][i])))
    parts.append("</table></div>")

    # ---- матрица выходных символов
    parts.append("<div class='card'><h2>Матрица выходных символов B (состояние &rarr; наблюдаемый символ)</h2>")
    parts.append("<table class='grid'><tr><th>состояние \\ символ</th>")
    for j in range(m):
        parts.append("<th><input class='name' name='sy_%d' value='%s' title='имя символа'></th>" % (j, esc(v["symbols"][j])))
    parts.append("</tr>")
    for i in range(n):
        parts.append("<tr><th>%s</th>" % esc(v["states"][i]))
        for j in range(m):
            parts.append("<td><input class='cell' name='b_%d_%d' value='%s'></td>" % (i, j, num(v["B"][i][j])))
        parts.append("</tr>")
    parts.append("</table></div>")

    # ---- граф модели (сразу после весов)
    if graph_b64:
        parts.append("<div class='card'><h2>Граф модели</h2>"
                     "<img class='graph' src='data:image/png;base64,%s' alt='граф HMM'></div>" % graph_b64)
    else:
        parts.append("<div class='card small'>Для наглядного графа модели установите graphviz "
                     "(в Ubuntu: <code>sudo apt install graphviz</code>, в Windows — установщик с graphviz.org).</div>")

    # ---- действия + наблюдения
    parts.append("<div class='card'><h2>Проверка и наблюдения</h2><div class='row'>")
    parts.append("<button class='sec' name='action' value='check'>Проверить модель</button>")
    parts.append("</div><div class='row' style='margin-top:12px'>")
    parts.append("<label>a) наблюдение для Витерби:<br><input class='obs' name='obs_v' value='%s'></label>" % esc(v["obs_v"]))
    parts.append("<label>b) наблюдение для вероятности:<br><input class='obs' name='obs_p' value='%s'></label>" % esc(v["obs_p"]))
    parts.append("<div style='margin-top:14px'><button class='big' name='action' value='solve'>Решить</button></div>")
    parts.append("</div></div>")

    if SHOW_TRAIN:  # пункт c) включён (по умолчанию)
        parts.append("<div class='card'><h2>c) Задача обучения: алгоритм Баума&ndash;Велча</h2>")
        parts.append("<div class='row'>")
        parts.append("<label>Обучающая последовательность наблюдений:<br><input class='obs' style='width:420px' name='obs_t' value='%s'></label>" % esc(v["obs_t"]))
        parts.append("<label>Макс. итераций:<br><input class='obs' style='width:90px' name='train_iters' value='%s'></label>" % esc(v["train_iters"]))
        parts.append("<label>Порог сходимости (по log P):<br><input class='obs' style='width:110px' name='train_tol' value='%s'></label>" % esc(v["train_tol"]))
        parts.append("<label>Зерно ГСЧ (для случайного старта):<br><input class='obs' style='width:110px' name='train_seed' value='%s'></label>" % esc(v["train_seed"]))
        parts.append("<label style='margin-top:22px'><input type='checkbox' name='train_random' %s> случайное начальное приближение</label>"
                     % ("checked" if v["train_random"] else ""))
        parts.append("<div style='margin-top:14px'><button class='big' name='action' value='train'>Обучить</button></div>")
        parts.append("</div></div>")

    parts.append("</form>")

    # ---- сообщения и результаты
    for kind, text in messages:
        parts.append("<div class='%s'>%s</div>" % (kind, text))
    parts.append(results_html)

    parts.append("</div></body></html>")
    return "".join(parts)


def solve_html(v: dict) -> tuple:
    """Выполняет проверку модели и оба пункта задачи. Возвращает (messages, results_html)."""
    messages, out = [], []
    try:
        hmm = values_to_hmm(v)
        warnings = hmm.validate()
        for w in warnings:
            messages.append(("warn", "Предупреждение: " + esc(w)))
        if not warnings:
            messages.append(("ok", "Модель корректна: все строки матриц суммируются в 1."))

        # ---------------- пункт a)
        out.append("<div class='card'><h2>a) Алгоритм Витерби: наблюдение {%s}</h2>" % esc(v["obs_v"]))
        res_v = hmm.viterbi(v["obs_v"])
        out.append("<pre class='tbl'>%s</pre>" % esc(format_viterbi_example(hmm, res_v)))
        path_str = " &rarr; ".join(esc(hmm.states[i]) for i in res_v["path"])
        out.append("<div class='result'>Самый вероятный путь состояний: <b>{%s}</b><br>"
                   "Вероятность этого пути: <b>%s</b></div>" % (path_str, fmt(res_v["prob"])))
        if "path_end" in res_v:
            same = "совпадает" if res_v["path_end"] == res_v["path"] else \
                " &rarr; ".join(esc(hmm.states[i]) for i in res_v["path_end"])
            out.append("<div class='small'>С учётом обязательного перехода в End: путь %s, вероятность %s.</div>"
                       % (same, fmt(res_v["prob_end"])))
        out.append("</div>")

        # ---------------- пункт b)
        out.append("<div class='card'><h2>b) Вероятность наблюдения {%s} (прямой алгоритм)</h2>" % esc(v["obs_p"]))
        res_f = hmm.forward(v["obs_p"])
        out.append("<pre class='tbl'>%s</pre>" % esc(format_forward_example(hmm, res_f)))
        out.append("<div class='result'>P(O | &lambda;) = <b>%s</b></div>" % fmt(res_f["prob"]))
        out.append("</div>")
    except HMMError as e:
        messages.append(("err", "Ошибка: " + esc(str(e))))
    return messages, "".join(out)



def train_html(v: dict) -> tuple:
    """Пункт c): обучение модели алгоритмом Баума–Велча.
    Возвращает (messages, results_html, updated_values) — обученные параметры
    подставляются обратно в форму."""
    messages, out = [], []
    try:
        hmm = values_to_hmm(v)
        hmm.validate()
        try:
            max_iter = max(1, min(10000, int(float(v["train_iters"]))))
        except ValueError:
            return [("err", "Поле «Макс. итераций»: значение «%s» не является числом." % esc(v["train_iters"]))], "", v
        try:
            tol = float(v["train_tol"].replace(",", "."))
        except ValueError:
            return [("err", "Поле «Порог сходимости»: значение «%s» не является числом." % esc(v["train_tol"]))], "", v
        try:
            seed = int(v["train_seed"])
        except ValueError:
            seed = 12345
        if v["train_random"]:
            init = random_hmm(hmm.N, hmm.M, seed=seed, states=hmm.states, symbols=hmm.symbols)
            init_note = "случайная модель (зерно ГСЧ %d)" % seed
        else:
            init = hmm
            init_note = "модель из таблиц выше"
        res = init.baum_welch(v["obs_t"], max_iter=max_iter, tol=tol)
        m = res["model"]
        out.append("<div class='card'><h2>c) Обучение Баума&ndash;Велча: наблюдение {%s}</h2>" % esc(v["obs_t"]))
        out.append("<div class='small'>Начальное приближение: %s. Переоцениваются &pi;, A, B (&sect;14.5.3); End не переоценивается.</div>" % init_note)
        out.append("<pre class='tbl'>%s</pre>" % esc(format_baum_welch_table(res)))
        out.append("<div class='result'>log P(O | &lambda;): <b>%.10f</b> &rarr; <b>%.10f</b><br>"
                   "P(O | &lambda;) после обучения: <b>%s</b><br>"
                   "Итераций: <b>%d</b> (сходимость по порогу: %s)</div>"
                   % (res["initial_log_prob"], res["log_prob"], fmt(res["prob"]),
                      res["iterations"], "да" if res["converged"] else "нет, достигнут лимит"))
        out.append("<pre class='tbl'>%s</pre>" % esc(format_model(m)))
        out.append("</div>")
        messages.append(("ok", "Обучение завершено: log P(O|&lambda;) улучшен с %.6f до %.6f. "
                         "Новые параметры подставлены в таблицы." % (res["initial_log_prob"], res["log_prob"])))
        nv = values_from_hmm(m, v)
        nv["end"] = [0.0] * m.N   # Baum-Welch End не переоценивает
        return messages, "".join(out), nv
    except HMMError as e:
        messages.append(("err", "Ошибка: " + esc(str(e))))
    return messages, "", v


# ---------------------------------------------------------------------------
# HTTP-сервер
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # тише в консоли
        pass

    def _send(self, body: bytes, ctype="text/html; charset=utf-8", extra=None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, val in (extra or {}).items():
            self.send_header(k, val)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        v = default_values()
        page = render_page(v, [], "", graph_png_b64(v))
        self._send(page.encode("utf-8"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        qs = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        action = qs.get("action", ["solve"])[0]
        v, errors = values_from_form(qs)
        messages = [("err", esc(e)) for e in errors]
        results = ""

        try:
            if action == "rebuild":
                v = rebuild_values(v, v["n"], v["m"])
                messages.append(("ok", "Таблицы перестроены: N = %d, M = %d." % (v["n"], v["m"])))
            elif action == "load_example":
                v = default_values()
                messages.append(("ok", "Загружена модель из задачи 14.1 (рис. 14.18)."))
            elif action == "check":
                hmm = values_to_hmm(v)
                warns = hmm.validate()
                if warns:
                    messages += [("warn", "Предупреждение: " + esc(w)) for w in warns]
                else:
                    messages.append(("ok", "Модель корректна: все строки матриц суммируются в 1."))
            elif action == "train":
                if not SHOW_TRAIN:
                    messages.append(("err", "Пункт c) (задача обучения) отключён: запустите GUI без --no-train."))
                else:
                    msgs, results, v = train_html(v)
                    messages += msgs
            else:  # solve
                msgs, results = solve_html(v)
                messages += msgs
        except HMMError as e:
            messages.append(("err", "Ошибка: " + esc(str(e))))

        page = render_page(v, messages, results, graph_png_b64(v))
        self._send(page.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Графический интерфейс решения задачи 14.1 (O. Ibe).")
    ap.add_argument("--port", type=int, default=8765, help="порт локального сервера (по умолчанию 8765)")
    ap.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    ap.add_argument("--no-train", action="store_true",
                    help="скрыть пункт c) — задачу обучения (алгоритм Баума–Велча)")
    args = ap.parse_args(argv)

    global SHOW_TRAIN
    if args.no_train:
        SHOW_TRAIN = False

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = "http://127.0.0.1:%d/" % args.port
    print("GUI запущен: %s  (остановка — Ctrl+C)" % url)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from hmm_core import (HMM, HMMError, fmt, format_baum_welch_table, format_forward_example,
                      format_model, format_viterbi_example, ibe_14_1, random_hmm)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------------------
# Значения формы (модель + наблюдения) — всё в виде строк/чисел, без состояния сервера
# ---------------------------------------------------------------------------

def default_values() -> dict:
    """Значения по умолчанию — модель задачи 14.1."""
    h = ibe_14_1()
    return {"n": h.N, "m": h.M, "states": list(h.states), "symbols": list(h.symbols),
            "pi": list(h.pi), "A": [r[:] for r in h.A], "end": list(h.end),
            "B": [r[:] for r in h.B],
            "obs_v": "ABBAB", "obs_p": "BAABA",
            "obs_t": "AABBAABABBABABBBAABB", "train_iters": "100", "train_tol": "1e-9",
            "train_random": False, "train_seed": "12345"}


def blank_values(n: int, m: int) -> dict:
    """Пустая модель n состояний, m символов: равномерные вероятности."""
    return {"n": n, "m": m,
            "states": ["S%d" % (i + 1) for i in range(n)],
            "symbols": [LETTERS[i % 26] for i in range(m)],
            "pi": [1.0 / n] * n,
            "A": [[1.0 / n] * n for _ in range(n)],
            "end": [0.0] * n,
            "B": [[1.0 / m] * m for _ in range(n)],
            "obs_v": "", "obs_p": "",
            "obs_t": "", "train_iters": "100", "train_tol": "1e-9",
            "train_random": False, "train_seed": "12345"}


def num(x) -> str:
    """Число -> короткая строка для поля ввода."""
    return "%.10g" % x


def to_float(s: str) -> float:
    return float(s.strip().replace(",", "."))


def values_from_form(qs) -> tuple:
    """Собирает значения из POST-формы. Возвращает (values, errors)."""
    errors = []

    def get(name, default=""):
        return qs.get(name, [default])[0].strip()

    def get_float(name):
        raw = get(name, "0")
        try:
            return to_float(raw)
        except ValueError:
            errors.append("Поле «%s»: значение «%s» не является числом." % (name, raw))
            return 0.0

    try:
        n = max(1, min(8, int(get("n_states", "2"))))
        m = max(1, min(8, int(get("n_symbols", "2"))))
    except ValueError:
        n, m = 2, 2

    v = blank_values(n, m)
    v["states"] = [get("st_%d" % i) or "S%d" % (i + 1) for i in range(n)]
    v["symbols"] = [get("sy_%d" % j) or LETTERS[j % 26] for j in range(m)]
    v["pi"] = [get_float("pi_%d" % i) for i in range(n)]
    v["A"] = [[get_float("a_%d_%d" % (i, j)) for j in range(n)] for i in range(n)]
    v["end"] = [get_float("end_%d" % i) for i in range(n)]
    v["B"] = [[get_float("b_%d_%d" % (i, j)) for j in range(m)] for i in range(n)]
    v["obs_v"] = get("obs_v")
    v["obs_p"] = get("obs_p")
    v["obs_t"] = get("obs_t")
    v["train_iters"] = get("train_iters", "100") or "100"
    v["train_tol"] = get("train_tol", "1e-9") or "1e-9"
    v["train_random"] = qs.get("train_random") == ["on"]
    v["train_seed"] = get("train_seed", "12345") or "12345"
    return v, errors


def values_to_hmm(v: dict) -> HMM:
    return HMM(pi=v["pi"], A=v["A"], B=v["B"], end=v["end"],
               states=v["states"], symbols=v["symbols"])


def values_from_hmm(h: HMM, v: dict) -> dict:
    """Переносит параметры модели обратно в значения формы (после нормализации)."""
    v = dict(v)
    v["pi"] = list(h.pi); v["A"] = [r[:] for r in h.A]; v["B"] = [r[:] for r in h.B]
    if h.end is not None:
        v["end"] = list(h.end)
    return v


def rebuild_values(v: dict, n: int, m: int) -> dict:
    """Меняет размеры модели, сохраняя уже введённые значения на пересечении."""
    nv = blank_values(n, m)
    for i in range(n):
        nv["states"][i] = v["states"][i] if i < len(v["states"]) else nv["states"][i]
        nv["pi"][i] = v["pi"][i] if i < len(v["pi"]) else nv["pi"][i]
        nv["end"][i] = v["end"][i] if i < len(v["end"]) else nv["end"][i]
        for j in range(n):
            if i < len(v["A"]) and j < len(v["A"][i]):
                nv["A"][i][j] = v["A"][i][j]
        for j in range(m):
            if i < len(v["B"]) and j < len(v["B"][i]):
                nv["B"][i][j] = v["B"][i][j]
    for j in range(m):
        nv["symbols"][j] = v["symbols"][j] if j < len(v["symbols"]) else nv["symbols"][j]
    nv["obs_v"], nv["obs_p"] = v["obs_v"], v["obs_p"]
    for k in ("obs_t", "train_iters", "train_tol", "train_random", "train_seed"):
        nv[k] = v[k]
    return nv


# ---------------------------------------------------------------------------
# Граф модели через graphviz (необязательно)
# ---------------------------------------------------------------------------

def graph_png_b64(v: dict):
    """Рисует граф модели утилитой dot. Возвращает base64 PNG или None."""
    dot_path = shutil.which("dot")
    if not dot_path:
        return None
    lines = ["digraph HMM {", "  rankdir=LR;",
             '  node [fontname="DejaVu Sans", fontsize=12];',
             '  edge [fontname="DejaVu Sans", fontsize=11];',
             '  Begin [shape=box, style="rounded"];',
             '  End [shape=box, style="rounded"];']
    for i in range(v["n"]):
        lines.append('  S%d [shape=circle, label="%s"];' % (i, html.escape(v["states"][i], quote=True)))
    for j in range(v["m"]):
        lines.append('  O%d [shape=box, style="rounded", color=gray60, label="%s"];'
                     % (j, html.escape(v["symbols"][j], quote=True)))
    for i in range(v["n"]):
        if v["pi"][i] > 0:
            lines.append('  Begin -> S%d [label="%s"];' % (i, num(v["pi"][i])))
        for j in range(v["n"]):
            if v["A"][i][j] > 0:
                lines.append('  S%d -> S%d [label="%s"];' % (i, j, num(v["A"][i][j])))
        if v["end"][i] > 0:
            lines.append('  S%d -> End [label="%s"];' % (i, num(v["end"][i])))
        for j in range(v["m"]):
            if v["B"][i][j] > 0:
                lines.append('  S%d -> O%d [label="%s"];' % (i, j, num(v["B"][i][j])))
    lines.append("  { rank=same; " + "; ".join("S%d" % i for i in range(v["n"])) + "; }")
    lines.append("}")
    try:
        proc = subprocess.run([dot_path, "-Tpng", "-Gdpi=110"],
                              input="\n".join(lines).encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
        if proc.returncode == 0 and proc.stdout:
            return base64.b64encode(proc.stdout).decode("ascii")
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

CSS = """
:root { --acc:#2456a6; --bg:#f4f6fa; --card:#ffffff; --line:#d7dde8; --txt:#1c2330; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", system-ui, Arial, sans-serif; background:var(--bg);
       color:var(--txt); margin:0; padding:24px; }
.wrap { max-width:1150px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 2px; color:var(--acc); }
.sub { color:#5a6577; font-size:13px; margin-bottom:18px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
        padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 3px rgba(20,40,80,.06); }
.card h2 { font-size:15px; margin:0 0 12px; color:var(--acc); }
table.grid { border-collapse:collapse; }
table.grid td, table.grid th { border:1px solid var(--line); padding:3px; font-size:13px; }
table.grid th { background:#eef2f9; font-weight:600; padding:4px 8px; }
input.cell { width:74px; border:none; text-align:right; font:inherit; font-size:13px;
             padding:3px 5px; background:#fffdf6; }
input.cell:focus { outline:2px solid var(--acc); background:#fff; }
input.name { width:100%; border:none; font:inherit; font-size:13px; padding:3px 5px;
             background:transparent; text-align:center; }
input.name:focus { outline:2px solid var(--acc); background:#fff; }
input.obs { width:260px; font:inherit; font-size:14px; padding:6px 8px;
            border:1px solid var(--line); border-radius:6px; }
button { font:inherit; font-size:14px; padding:7px 16px; border-radius:7px;
         border:1px solid var(--acc); background:var(--acc); color:#fff; cursor:pointer; }
button:hover { filter:brightness(1.1); }
button.sec { background:#fff; color:var(--acc); }
button.big { font-size:16px; padding:10px 26px; }
.row { display:flex; gap:22px; flex-wrap:wrap; align-items:flex-start; }
pre.tbl { font-family:"Cascadia Mono",Consolas,monospace; font-size:13px; background:#f0f4fb;
          border:1px solid var(--line); border-radius:8px; padding:10px 14px; overflow-x:auto; }
.result { border-left:4px solid #2e7d32; background:#f1f8f1; padding:10px 14px;
          border-radius:0 8px 8px 0; margin:10px 0; font-size:15px; }
.result b { font-family:Consolas,monospace; }
.warn { border-left:4px solid #b8860b; background:#fdf6e3; padding:8px 14px;
        border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
.err { border-left:4px solid #b3261e; background:#fdeeed; padding:8px 14px;
       border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
.ok { border-left:4px solid #2e7d32; background:#f1f8f1; padding:8px 14px;
      border-radius:0 8px 8px 0; margin:8px 0; font-size:13px; }
label { font-size:14px; }
textarea { width:100%; height:90px; font-family:Consolas,monospace; font-size:12px;
           border:1px solid var(--line); border-radius:6px; padding:8px; }
.small { font-size:12px; color:#5a6577; }
img.graph { max-width:100%; border:1px solid var(--line); border-radius:8px; background:#fff; }
select { font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; }
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def render_page(v: dict, messages: list, results_html: str, graph_b64) -> str:
    n, m = v["n"], v["m"]
    parts = []
    parts.append("<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>")
    parts.append("<title>HMM — задача 14.1 (O. Ibe)</title><style>%s</style></head><body><div class='wrap'>" % CSS)
    parts.append("<form method='post' action='/'>")

    # ---- размеры модели
    parts.append("<div class='card'><h2>Размеры модели</h2><div class='row'>")
    parts.append("<label>Скрытых состояний N: <select name='n_states'>" +
                 "".join("<option value='%d'%s>%d</option>" % (k, " selected" if k == n else "", k)
                         for k in range(1, 9)) + "</select></label>")
    parts.append("<label>Символов в алфавите M: <select name='n_symbols'>" +
                 "".join("<option value='%d'%s>%d</option>" % (k, " selected" if k == m else "", k)
                         for k in range(1, 9)) + "</select></label>")
    parts.append("<button class='sec' name='action' value='rebuild'>Перестроить таблицы</button>")
    parts.append("<button class='sec' name='action' value='load_example'>Загрузить пример 14.1</button>")
    parts.append("</div></div>")

    # ---- начальные вероятности
    parts.append("<div class='card'><h2>Начальные вероятности &pi; (рёбра Begin &rarr; состояние)</h2>")
    parts.append("<table class='grid'><tr>")
    for i in range(n):
        parts.append("<th><input class='name' name='st_%d' value='%s' title='имя состояния'></th>" % (i, esc(v["states"][i])))
    parts.append("</tr><tr>")
    for i in range(n):
        parts.append("<td><input class='cell' style='width:100%%' name='pi_%d' value='%s'></td>" % (i, num(v["pi"][i])))
    parts.append("</tr></table>")
    parts.append("<div class='small'>Имена состояний и символов — редактируемые заголовки таблиц.</div></div>")

    # ---- матрица переходов + End
    parts.append("<div class='card'><h2>Матрица переходов A (строка — «из состояния», столбец — «в состояние»)</h2>")
    parts.append("<table class='grid'><tr><th>из \\ в</th>")
    for j in range(n):
        parts.append("<th>%s</th>" % esc(v["states"][j]))
    parts.append("<th>&rarr; End</th></tr>")
    for i in range(n):
        parts.append("<tr><th>%s</th>" % esc(v["states"][i]))
        for j in range(n):
            parts.append("<td><input class='cell' name='a_%d_%d' value='%s'></td>" % (i, j, num(v["A"][i][j])))
        parts.append("<td><input class='cell' name='end_%d' value='%s'></td></tr>" % (i, num(v["end"][i])))
    parts.append("</table><div class='small'>Столбец End — вероятности завершения (переход состояние &rarr; End). "
                 "Сумма строки A вместе с End должна равняться 1.</div></div>")

    # ---- матрица выброса
    parts.append("<div class='card'><h2>Матрица выброса B (состояние &rarr; наблюдаемый символ)</h2>")
    parts.append("<table class='grid'><tr><th>состояние \\ символ</th>")
    for j in range(m):
        parts.append("<th><input class='name' name='sy_%d' value='%s' title='имя символа'></th>" % (j, esc(v["symbols"][j])))
    parts.append("</tr>")
    for i in range(n):
        parts.append("<tr><th>%s</th>" % esc(v["states"][i]))
        for j in range(m):
            parts.append("<td><input class='cell' name='b_%d_%d' value='%s'></td>" % (i, j, num(v["B"][i][j])))
        parts.append("</tr>")
    parts.append("</table></div>")

    # ---- граф модели (сразу после весов)
    if graph_b64:
        parts.append("<div class='card'><h2>Граф модели</h2>"
                     "<img class='graph' src='data:image/png;base64,%s' alt='граф HMM'></div>" % graph_b64)
    else:
        parts.append("<div class='card small'>Для наглядного графа модели установите graphviz "
                     "(в Ubuntu: <code>sudo apt install graphviz</code>, в Windows — установщик с graphviz.org).</div>")

    # ---- действия + наблюдения
    parts.append("<div class='card'><h2>Проверка и наблюдения</h2><div class='row'>")
    parts.append("<button class='sec' name='action' value='check'>Проверить модель</button>")
    parts.append("</div><div class='row' style='margin-top:12px'>")
    parts.append("<label>a) наблюдение для Витерби:<br><input class='obs' name='obs_v' value='%s'></label>" % esc(v["obs_v"]))
    parts.append("<label>b) наблюдение для вероятности:<br><input class='obs' name='obs_p' value='%s'></label>" % esc(v["obs_p"]))
    parts.append("<div style='margin-top:14px'><button class='big' name='action' value='solve'>Решить</button></div>")
    parts.append("</div></div>")

    # ---- обучение (Баум-Велч)
    parts.append("<div class='card'><h2>c) Задача обучения: алгоритм Баума&ndash;Велча</h2>")
    parts.append("<div class='row'>")
    parts.append("<label>Обучающая последовательность наблюдений:<br><input class='obs' style='width:420px' name='obs_t' value='%s'></label>" % esc(v["obs_t"]))
    parts.append("<label>Макс. итераций:<br><input class='obs' style='width:90px' name='train_iters' value='%s'></label>" % esc(v["train_iters"]))
    parts.append("<label>Порог сходимости (по log P):<br><input class='obs' style='width:110px' name='train_tol' value='%s'></label>" % esc(v["train_tol"]))
    parts.append("<label>Зерно ГСЧ (для случайного старта):<br><input class='obs' style='width:110px' name='train_seed' value='%s'></label>" % esc(v["train_seed"]))
    parts.append("<label style='margin-top:22px'><input type='checkbox' name='train_random' %s> случайное начальное приближение</label>"
                 % ("checked" if v["train_random"] else ""))
    parts.append("<div style='margin-top:14px'><button class='big' name='action' value='train'>Обучить</button></div>")
    parts.append("</div><div class='small' style='margin-top:8px'>По алгоритму &sect;14.5.3 переоцениваются только &pi;, A и B "
                 "(вектор End не переоценивается). После обучения новые параметры подставляются в таблицы выше &mdash; "
                 "модель можно сразу проверить пунктами a) и b).</div></div>")

    parts.append("</form>")

    # ---- сообщения и результаты
    for kind, text in messages:
        parts.append("<div class='%s'>%s</div>" % (kind, text))
    parts.append(results_html)

    parts.append("<div class='small' style='margin:18px 0'>Программа к заданию «Meet HMM!»: "
                 "O. Ibe, Markov Processes for Stochastic Modeling, задача 14.1.</div>")
    parts.append("</div></body></html>")
    return "".join(parts)


def solve_html(v: dict) -> tuple:
    """Выполняет проверку модели и оба пункта задачи. Возвращает (messages, results_html)."""
    messages, out = [], []
    try:
        hmm = values_to_hmm(v)
        warnings = hmm.validate()
        for w in warnings:
            messages.append(("warn", "Предупреждение: " + esc(w)))
        if not warnings:
            messages.append(("ok", "Модель корректна: все строки матриц суммируются в 1."))

        # ---------------- пункт a)
        out.append("<div class='card'><h2>a) Алгоритм Витерби: наблюдение {%s}</h2>" % esc(v["obs_v"]))
        res_v = hmm.viterbi(v["obs_v"])
        out.append("<pre class='tbl'>%s</pre>" % esc(format_viterbi_example(hmm, res_v)))
        path_str = " &rarr; ".join(esc(hmm.states[i]) for i in res_v["path"])
        out.append("<div class='result'>Самый вероятный путь состояний: <b>{%s}</b><br>"
                   "Вероятность этого пути: <b>%s</b></div>" % (path_str, fmt(res_v["prob"])))
        if "path_end" in res_v:
            same = "совпадает" if res_v["path_end"] == res_v["path"] else \
                " &rarr; ".join(esc(hmm.states[i]) for i in res_v["path_end"])
            out.append("<div class='small'>С учётом обязательного перехода в End: путь %s, вероятность %s.</div>"
                       % (same, fmt(res_v["prob_end"])))
        out.append("</div>")

        # ---------------- пункт b)
        out.append("<div class='card'><h2>b) Вероятность наблюдения {%s} (прямой алгоритм)</h2>" % esc(v["obs_p"]))
        res_f = hmm.forward(v["obs_p"])
        out.append("<pre class='tbl'>%s</pre>" % esc(format_forward_example(hmm, res_f)))
        out.append("<div class='result'>P(O | &lambda;) = <b>%s</b></div>" % fmt(res_f["prob"]))
        out.append("</div>")
    except HMMError as e:
        messages.append(("err", "Ошибка: " + esc(str(e))))
    return messages, "".join(out)



def train_html(v: dict) -> tuple:
    """Пункт c): обучение модели алгоритмом Баума–Велча.
    Возвращает (messages, results_html, updated_values) — обученные параметры
    подставляются обратно в форму."""
    messages, out = [], []
    try:
        hmm = values_to_hmm(v)
        hmm.validate()
        try:
            max_iter = max(1, min(10000, int(float(v["train_iters"]))))
        except ValueError:
            return [("err", "Поле «Макс. итераций»: значение «%s» не является числом." % esc(v["train_iters"]))], "", v
        try:
            tol = float(v["train_tol"].replace(",", "."))
        except ValueError:
            return [("err", "Поле «Порог сходимости»: значение «%s» не является числом." % esc(v["train_tol"]))], "", v
        try:
            seed = int(v["train_seed"])
        except ValueError:
            seed = 12345
        if v["train_random"]:
            init = random_hmm(hmm.N, hmm.M, seed=seed, states=hmm.states, symbols=hmm.symbols)
            init_note = "случайная модель (зерно ГСЧ %d)" % seed
        else:
            init = hmm
            init_note = "модель из таблиц выше"
        res = init.baum_welch(v["obs_t"], max_iter=max_iter, tol=tol)
        m = res["model"]
        out.append("<div class='card'><h2>c) Обучение Баума&ndash;Велча: наблюдение {%s}</h2>" % esc(v["obs_t"]))
        out.append("<div class='small'>Начальное приближение: %s. Переоцениваются &pi;, A, B (&sect;14.5.3); End не переоценивается.</div>" % init_note)
        out.append("<pre class='tbl'>%s</pre>" % esc(format_baum_welch_table(res)))
        out.append("<div class='result'>log P(O | &lambda;): <b>%.10f</b> &rarr; <b>%.10f</b><br>"
                   "P(O | &lambda;) после обучения: <b>%s</b><br>"
                   "Итераций: <b>%d</b> (сходимость по порогу: %s)</div>"
                   % (res["initial_log_prob"], res["log_prob"], fmt(res["prob"]),
                      res["iterations"], "да" if res["converged"] else "нет, достигнут лимит"))
        out.append("<pre class='tbl'>%s</pre>" % esc(format_model(m)))
        out.append("</div>")
        messages.append(("ok", "Обучение завершено: log P(O|&lambda;) улучшен с %.6f до %.6f. "
                         "Новые параметры подставлены в таблицы." % (res["initial_log_prob"], res["log_prob"])))
        nv = values_from_hmm(m, v)
        nv["end"] = [0.0] * m.N   # Baum-Welch End не переоценивает
        return messages, "".join(out), nv
    except HMMError as e:
        messages.append(("err", "Ошибка: " + esc(str(e))))
    return messages, "", v


# ---------------------------------------------------------------------------
# HTTP-сервер
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # тише в консоли
        pass

    def _send(self, body: bytes, ctype="text/html; charset=utf-8", extra=None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, val in (extra or {}).items():
            self.send_header(k, val)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        v = default_values()
        page = render_page(v, [], "", graph_png_b64(v))
        self._send(page.encode("utf-8"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        qs = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        action = qs.get("action", ["solve"])[0]
        v, errors = values_from_form(qs)
        messages = [("err", esc(e)) for e in errors]
        results = ""

        try:
            if action == "rebuild":
                v = rebuild_values(v, v["n"], v["m"])
                messages.append(("ok", "Таблицы перестроены: N = %d, M = %d." % (v["n"], v["m"])))
            elif action == "load_example":
                v = default_values()
                messages.append(("ok", "Загружена модель из задачи 14.1 (рис. 14.18)."))
            elif action == "check":
                hmm = values_to_hmm(v)
                warns = hmm.validate()
                if warns:
                    messages += [("warn", "Предупреждение: " + esc(w)) for w in warns]
                else:
                    messages.append(("ok", "Модель корректна: все строки матриц суммируются в 1."))
            elif action == "train":
                msgs, results, v = train_html(v)
                messages += msgs
            else:  # solve
                msgs, results = solve_html(v)
                messages += msgs
        except HMMError as e:
            messages.append(("err", "Ошибка: " + esc(str(e))))

        page = render_page(v, messages, results, graph_png_b64(v))
        self._send(page.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Графический интерфейс решения задачи 14.1 (O. Ibe).")
    ap.add_argument("--port", type=int, default=8765, help="порт локального сервера (по умолчанию 8765)")
    ap.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = "http://127.0.0.1:%d/" % args.port
    print("GUI запущен: %s  (остановка — Ctrl+C)" % url)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
