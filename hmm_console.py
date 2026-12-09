# -*- coding: utf-8 -*-
"""
hmm_console.py — консольная программа решения задачи 14.1 (O. Ibe, рис. 14.18).

По умолчанию (без аргументов) решает задачу целиком на данных учебника:
  a) алгоритм Витерби для наблюдения ABBAB  -> самый вероятный путь состояний;
  b) прямой алгоритм (forward) для BAABA    -> вероятность P(O | lambda).

Примеры:
  python3 hmm_console.py
  python3 hmm_console.py --viterbi ABBAB --prob BAABA
  python3 hmm_console.py --pi 0.6,0.4 --a "0.4,0.4;0.3,0.3" --b "0.5,0.5;0.2,0.8" --end 0.2,0.4
  python3 hmm_console.py --model model_ibe14_1.json --viterbi ABBA
  python3 hmm_console.py --json                 # машинночитаемый вывод
  python3 hmm_console.py --brute                # сверка прямого алгоритма с полным перебором
  python3 hmm_console.py --train ABBABABBAAB    # c) обучение на последовательности
  python3 hmm_console.py --init-random --seed 7 --train <OBS> --save-model trained.json

Параметры модели можно задать флагами (--pi/--a/--b/--end), файлом JSON (--model)
или использовать встроенный пример задачи 14.1.
"""

from __future__ import annotations

import argparse
import json
import sys

from hmm_core import (HMM, HMMError, ibe_14_1, random_hmm, fmt, format_model,
                      format_forward_table, format_viterbi_table, format_baum_welch_table)


def parse_matrix(text: str) -> list:
    """'0.4,0.4;0.3,0.3' -> [[0.4,0.4],[0.3,0.3]]"""
    return [[float(x) for x in row.split(",")] for row in text.split(";")]


def parse_vector(text: str) -> list:
    return [float(x) for x in text.split(",")]


def build_model(args) -> HMM:
    if args.model:
        hmm = HMM.load(args.model)
    else:
        hmm = ibe_14_1()
    if args.pi:
        hmm.pi = parse_vector(args.pi)
    if args.a:
        hmm.A = parse_matrix(args.a)
    if args.b:
        hmm.B = parse_matrix(args.b)
    if args.end:
        hmm.end = parse_vector(args.end)
    if args.states:
        hmm.states = args.states.split(",")
    if args.symbols:
        hmm.symbols = args.symbols.split(",")
    hmm.N = len(hmm.pi)
    hmm.M = len(hmm.B[0]) if hmm.B else 0
    return hmm


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Решение задачи 14.1 (O. Ibe): алгоритм Витерби и вероятность наблюдения.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", help="JSON-файл с параметрами модели")
    ap.add_argument("--pi", help="начальные вероятности, напр. 0.6,0.4")
    ap.add_argument("--a", help="матрица переходов, строки через ';', напр. 0.4,0.4;0.3,0.3")
    ap.add_argument("--b", help="матрица выброса, строки через ';'")
    ap.add_argument("--end", help="вероятности перехода в End, напр. 0.2,0.4")
    ap.add_argument("--states", help="имена состояний через ','")
    ap.add_argument("--symbols", help="алфавит наблюдений через ','")
    ap.add_argument("--viterbi", default="ABBAB", metavar="OBS",
                    help="наблюдение для пункта a) (алгоритм Витерби)")
    ap.add_argument("--prob", default="BAABA", metavar="OBS",
                    help="наблюдение для пункта b) (вероятность P(O|lambda))")
    ap.add_argument("--with-end", action="store_true",
                    help="в пункте b) учитывать переходы в состояние End")
    ap.add_argument("--no-tables", action="store_true", help="печатать только ответы")
    ap.add_argument("--brute", action="store_true",
                    help="сверить прямой алгоритм полным перебором всех путей")
    ap.add_argument("--train", metavar="OBS",
                    help="c) задача обучения: обучить модель на последовательности OBS "
                         "(алгоритм Баума-Велча)")
    ap.add_argument("--train-iters", type=int, default=100,
                    help="максимум итераций Баума-Велча")
    ap.add_argument("--train-tol", type=float, default=1e-9,
                    help="порог сходимости по log P(O|lambda)")
    ap.add_argument("--init-random", action="store_true",
                    help="начать обучение со случайной модели (размеры N, M — как у текущей)")
    ap.add_argument("--seed", type=int, default=12345, help="зерно ГСЧ для --init-random")
    ap.add_argument("--save-model", metavar="PATH",
                    help="сохранить обученную модель в JSON-файл")
    ap.add_argument("--json", action="store_true", help="вывод в формате JSON")
    args = ap.parse_args(argv)

    try:
        hmm = build_model(args)
        warnings = hmm.validate()
        res_v = hmm.viterbi(args.viterbi)
        res_f = hmm.forward(args.prob)
        res_b = hmm.brute_force(args.prob) if args.brute else None
        res_t = None
        if args.train:
            if args.init_random:
                init = random_hmm(hmm.N, hmm.M, seed=args.seed,
                                  states=hmm.states, symbols=hmm.symbols)
            else:
                init = hmm
            res_t = init.baum_welch(args.train, max_iter=args.train_iters,
                                    tol=args.train_tol)
            if args.save_model:
                try:
                    res_t["model"].save(args.save_model)
                except OSError as e:
                    raise HMMError("не удалось сохранить модель в «%s»: %s"
                                   % (args.save_model, getattr(e, "strerror", None) or e))
    except HMMError as e:
        print("ОШИБКА: %s" % e, file=sys.stderr)
        return 1

    if args.json:
        out = {
            "model": hmm.to_dict(),
            "warnings": warnings,
            "a_viterbi": {"observation": args.viterbi,
                          "path": [hmm.states[i] for i in res_v["path"]],
                          "probability": res_v["prob"]},
            "b_probability": {"observation": args.prob,
                              "probability": res_f["prob_end"] if args.with_end else res_f["prob"]},
        }
        if "prob_end" in res_f:
            out["b_probability"]["probability_with_end"] = res_f["prob_end"]
        if res_b is not None:
            out["brute_force"] = {"probability": res_b["prob"],
                                  "path": [hmm.states[i] for i in res_b["path"]],
                                  "path_probability": res_b["path_prob"]}
        if res_t is not None:
            out["c_training"] = {
                "observation": args.train,
                "init": "random(seed=%d)" % args.seed if args.init_random else "model",
                "iterations": res_t["iterations"],
                "converged": res_t["converged"],
                "initial_log_prob": res_t["initial_log_prob"],
                "final_log_prob": res_t["log_prob"],
                "final_probability": res_t["prob"],
                "model": res_t["model"].to_dict(),
            }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    line = "=" * 72
    print(line)
    print("HMM: задача 14.1 (O. Ibe, Markov Processes for Stochastic Modeling)")
    print(line)
    print("Модель lambda = (pi, A, B[, End]):")
    print(format_model(hmm))
    for w in warnings:
        print("ПРЕДУПРЕЖДЕНИЕ: " + w)

    # ------------------------------------------------------------- пункт a)
    print()
    print("-" * 72)
    print("a) Алгоритм Витерби: наблюдение {%s}" % args.viterbi)
    print("-" * 72)
    if not args.no_tables:
        print(format_viterbi_table(hmm, res_v))
        print()
    path_str = " -> ".join(hmm.states[i] for i in res_v["path"])
    print("Самый вероятный путь состояний:  {%s}" % path_str)
    print("Вероятность этого пути:           %s" % fmt(res_v["prob"]))
    if "path_end" in res_v:
        alt = "совпадает" if res_v["path_end"] == res_v["path"] else \
            "{%s}" % " -> ".join(hmm.states[i] for i in res_v["path_end"])
        print("С учётом перехода в End:          путь %s, вероятность %s"
              % (alt, fmt(res_v["prob_end"])))

    # ------------------------------------------------------------- пункт b)
    print()
    print("-" * 72)
    print("b) Вероятность наблюдения {%s} (прямой алгоритм)" % args.prob)
    print("-" * 72)
    if not args.no_tables:
        print(format_forward_table(hmm, res_f))
        print()
    if args.with_end and "prob_end" in res_f:
        print("P(O | lambda) = %s   (с учётом перехода в End)" % fmt(res_f["prob_end"]))
        print("P(O | lambda) = %s   (без перехода в End: сумма alpha_T по состояниям)" % fmt(res_f["prob"]))
    else:
        print("P(O | lambda) = %s" % fmt(res_f["prob"]))
        if "prob_end" in res_f:
            print("P(O | lambda) = %s   (если дополнительно требовать переход в End; флаг --with-end)"
                  % fmt(res_f["prob_end"]))

    if res_b is not None:
        print()
        print("-" * 72)
        print("Контроль: полный перебор всех N^T = %d^%d путей" % (hmm.N, len(res_f["obs_idx"])))
        print("-" * 72)
        print("P(O | lambda) перебором = %s (совпало: %s)"
              % (fmt(res_b["prob"]), abs(res_b["prob"] - res_f["prob"]) < 1e-12))
        print("Лучший путь перебором = {%s}, вероятность %s"
              % (" -> ".join(hmm.states[i] for i in res_b["path"]), fmt(res_b["path_prob"])))

    # ------------------------------------------------------------- пункт c)
    if res_t is not None:
        print()
        print("-" * 72)
        print("c) Задача обучения: алгоритм Баума-Велча, наблюдение {%s}" % args.train)
        print("-" * 72)
        if args.init_random:
            print("Начальное приближение: случайная модель (seed=%d), N=%d, M=%d"
                  % (args.seed, hmm.N, hmm.M))
        else:
            print("Начальное приближение: текущая модель (см. выше)")
        if not args.no_tables:
            print(format_baum_welch_table(res_t))
            print()
        print("log P(O|lambda):  до обучения %s  ->  после %s"
              % ("%.10f" % res_t["initial_log_prob"], "%.10f" % res_t["log_prob"]))
        print("P(O|lambda) после обучения: %s" % fmt(res_t["prob"]))
        print("Итераций выполнено: %d (сходимость по порогу %g: %s)"
              % (res_t["iterations"], args.train_tol, "да" if res_t["converged"] else "нет (достигнут лимит)"))
        print()
        print("Обученная модель lambda = (pi, A, B):")
        print(format_model(res_t["model"]))
        print("Примечание: алгоритм Баума-Велча (§14.5.3) не переоценивает End —")
        print("у обученной модели его нет; строки A суммируются в 1.")
        if args.save_model:
            print("Обученная модель сохранена в %s" % args.save_model)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
