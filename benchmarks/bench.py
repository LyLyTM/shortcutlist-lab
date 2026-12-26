"""Benchmark 10 bảng cho shortcutlist-lab. Chạy: python3 -m benchmarks.bench"""
import math
from fractions import Fraction as F

from shortcutlist.core import (
    bayes_ranker_fast, bayes_ranker_from_dist, corrected_offset_odds,
    count_shortcut_ranker, evaluate, hidden_dist, hist_count_dist,
    learned_offset_odds, list_dist, neg_group_probs, offset_ranker_odds,
    repeat_posterior_given_count,
)


def fmt(x):
    return f"{float(x):.4f}"


def table1_leak():
    print("== Bảng 1: P(repeat | số ứng viên lịch sử k), N=16 h=8 m=u=4 ==")
    for rho in [F(1, 5), F(1, 2), F(4, 5)]:
        for kind in ["tgb", "fixed", "uniform"]:
            pc = repeat_posterior_given_count(kind, 16, 8, 4, 4, rho)
            print(f"rho={rho} {kind:8s}",
                  {k: str(v) for k, v in pc.items()})
    for kind in ["tgb", "fixed", "uniform"]:
        hd = hist_count_dist(kind, 16, 8, 4, 4, F(1, 2))
        pk, pr, mi = {}, {}, 0.0
        for (k, rep), p in hd.items():
            pk[k] = pk.get(k, 0) + float(p)
            pr[rep] = pr.get(rep, 0) + float(p)
        for (k, rep), p in hd.items():
            mi += float(p) * math.log2(float(p) / (pk[k] * pr[rep]))
        print(f"MI(đếm lịch sử; repeat) rho=1/2 {kind}: {mi:.4f} bit")


def table2_short_history():
    print("\n== Bảng 2: lịch sử ngắn h<=m thì rò rỉ biến mất (N=16 m=u=4 rho=1/2) ==")
    for h in [1, 2, 3, 4, 5, 6, 8]:
        pc = repeat_posterior_given_count("tgb", 16, h, 4, 4, F(1, 2))
        print(f"h={h}", {k: str(v) for k, v in pc.items()})


def table3_mrr_matrix():
    print("\n== Bảng 3: MRR ranker x generator, N=12 h=6 m=u=3 ==")
    N, h, m, u = 12, 6, 3, 3
    for rho in [F(1, 5), F(1, 2), F(4, 5)]:
        d = {k: list_dist(k, N, h, m, u, rho)
             for k in ["tgb", "fixed", "uniform"]}
        d["hidden"] = hidden_dist(N, h, m, u, rho)
        rankers = {
            "bayesT": bayes_ranker_fast("tgb", N, h, m, u, rho),
            "bayesF": bayes_ranker_fast("fixed", N, h, m, u, rho),
            "bayesH": bayes_ranker_from_dist(d["hidden"]),
            "shortcut": count_shortcut_ranker(h, m),
        }
        print(f"rho={rho}")
        for gname, dist in d.items():
            print(f"  eval {gname:8s}",
                  {r: fmt(evaluate(dist, fn)[0])
                   for r, fn in rankers.items()})


def table4_collapse_split():
    print("\n== Bảng 4: shortcut sụp ở nhóm nào? MRR repeat/novel, N=12 h=6 m=u=3 ==")
    N, h, m, u = 12, 6, 3, 3
    sc = count_shortcut_ranker(h, m)
    for rho in [F(1, 5), F(1, 2), F(4, 5)]:
        for gname, dist in [("tgb", list_dist("tgb", N, h, m, u, rho)),
                            ("fixed", list_dist("fixed", N, h, m, u, rho)),
                            ("hidden", hidden_dist(N, h, m, u, rho))]:
            print(f"rho={rho} {gname:7s} overall={fmt(evaluate(dist, sc)[0])}"
                  f" repeat={fmt(evaluate(dist, sc, lambda y: y < h)[0])}"
                  f" novel={fmt(evaluate(dist, sc, lambda y: y >= h)[0])}")


def table5_asymmetry():
    print("\n== Bảng 5: bất đối xứng m/u và độ sụp repeat, N=16 h=8 rho=1/2 ==")
    sc_m = {}
    for (m, u) in [(1, 7), (1, 5), (2, 4), (3, 3), (4, 2), (5, 1), (7, 1)]:
        N, h, rho = 16, 8, F(1, 2)
        sc = count_shortcut_ranker(h, m)
        dt = list_dist("tgb", N, h, m, u, rho)
        dh = hidden_dist(N, h, m, u, rho)
        df = list_dist("fixed", N, h, m, u, rho)
        rep = lambda y: y < h
        print(f"m={m} u={u} repeat MRR tgb={fmt(evaluate(dt, sc, rep)[0])}"
              f" hidden={fmt(evaluate(dh, sc, rep)[0])}"
              f" fixed={fmt(evaluate(df, sc, rep)[0])}"
              f" | overall tgb={fmt(evaluate(dt, sc)[0])}"
              f" hidden={fmt(evaluate(dh, sc)[0])}")


def table6_offset():
    print("\n== Bảng 6: offset học từ negative huấn luyện, N=12 h=6 m=u=3 ==")
    N, h, m, u = 12, 6, 3, 3
    for rho in [F(1, 5), F(1, 2), F(4, 5)]:
        d = {k: list_dist(k, N, h, m, u, rho)
             for k in ["tgb", "fixed", "uniform"]}
        print(f"rho={rho} no-offset",
              {k: fmt(evaluate(d[k], offset_ranker_odds(h, F(1)))[0])
               for k in d})
        for tk in ["hist", "half", "uniform"]:
            odds = learned_offset_odds(tk, N, h, m, u, rho)
            corr = corrected_offset_odds(tk, N, h, m, u, rho)
            line = (f"  train {tk:8s} qH={neg_group_probs(tk, N, h, m, u, rho)}"
                    f" odds={odds} corr={corr}")
            if odds:
                r = offset_ranker_odds(h, odds)
                line += " offsetMRR=" + str(
                    {k: fmt(evaluate(d[k], r)[0]) for k in d})
            if corr:
                r = offset_ranker_odds(h, corr)
                line += " corrMRR=" + str(
                    {k: fmt(evaluate(d[k], r)[0]) for k in d})
            print(line)


def table7_sign_flip():
    print("\n== Bảng 7: hiệu chỉnh đảo dấu offset, N=16 h=4 m=2 u=3 rho=1/3, train uniform ==")
    N, h, m, u, rho = 16, 4, 2, 3, F(1, 3)
    print("qH", neg_group_probs("uniform", N, h, m, u, rho),
          "odds", learned_offset_odds("uniform", N, h, m, u, rho),
          "corr", corrected_offset_odds("uniform", N, h, m, u, rho))
    for kind in ["tgb", "fixed", "uniform"]:
        d = list_dist(kind, N, h, m, u, rho)
        print(kind, {
            name: fmt(evaluate(d, offset_ranker_odds(h, odds))[0])
            for name, odds in [
                ("offset", learned_offset_odds("uniform", N, h, m, u, rho)),
                ("corr", corrected_offset_odds("uniform", N, h, m, u, rho)),
                ("none", F(1))]},
            "bayes", fmt(evaluate(d, bayes_ranker_fast(kind, N, h, m, u, rho))[0]),
            "shortcut", fmt(evaluate(d, count_shortcut_ranker(h, m))[0]))


def table8_popularity():
    print("\n== Bảng 8: tín hiệu phổ biến hình học tỉ số r, N=12 h=6 m=u=3 rho=1/2 ==")
    N, h, m, u, rho = 12, 6, 3, 3, F(1, 2)
    for r in [F(1), F(3, 2), F(2), F(4)]:
        w = [r ** i for i in range(h)] + [r ** i for i in range(N - h)]
        dt = list_dist("tgb", N, h, m, u, rho, w)
        df = list_dist("fixed", N, h, m, u, rho, w)
        dh = hidden_dist(N, h, m, u, rho, w)
        print(f"r={r} tgb bayesT={fmt(evaluate(dt, bayes_ranker_fast('tgb', N, h, m, u, rho, w))[0])}"
              f" shortcut={fmt(evaluate(dt, count_shortcut_ranker(h, m))[0])}"
              f" feat={fmt(evaluate(dt, offset_ranker_odds(h, F(1), w))[0])}"
              f" | fixed bayesF={fmt(evaluate(df, bayes_ranker_fast('fixed', N, h, m, u, rho, w))[0])}"
              f" feat={fmt(evaluate(df, offset_ranker_odds(h, F(1), w))[0])}"
              f" | hidden bayesT={fmt(evaluate(dh, bayes_ranker_fast('tgb', N, h, m, u, rho, w))[0])}"
              f" bayesH={fmt(evaluate(dh, bayes_ranker_from_dist(dh))[0])}"
              f" shortcut={fmt(evaluate(dh, count_shortcut_ranker(h, m))[0])}"
              f" feat={fmt(evaluate(dh, offset_ranker_odds(h, F(1), w))[0])}")


def table9_rho_misspec():
    print("\n== Bảng 9: Bayes sai rho' (MRR tgb/fixed), N=12 h=6 m=u=3 ==")
    N, h, m, u = 12, 6, 3, 3
    for rho in [F(1, 5), F(4, 5)]:
        dt = list_dist("tgb", N, h, m, u, rho)
        df = list_dist("fixed", N, h, m, u, rho)
        print("rho", rho, {
            str(rp): (fmt(evaluate(dt, bayes_ranker_fast("tgb", N, h, m, u, rp))[0]),
                      fmt(evaluate(df, bayes_ranker_fast("fixed", N, h, m, u, rp))[0]))
            for rp in [F(1, 10), F(1, 5), F(1, 2), F(4, 5), F(9, 10)]})


def table10_auc_scaling():
    print("\n== Bảng 10: AUC + cỡ list, rho=1/2 h=N/2 m=u ==")
    for (N, h, m, u) in [(8, 4, 1, 1), (12, 6, 2, 2), (12, 6, 3, 3),
                         (16, 8, 4, 4)]:
        rho = F(1, 2)
        row = {}
        for kind in ["tgb", "fixed", "uniform"]:
            d = list_dist(kind, N, h, m, u, rho)
            row[kind] = [fmt(x) for x in
                         evaluate(d, count_shortcut_ranker(h, m))]
            row[kind + "-bayes"] = [fmt(x) for x in evaluate(
                d, bayes_ranker_fast(kind, N, h, m, u, rho))]
        dh = hidden_dist(N, h, m, u, rho)
        row["hidden"] = [fmt(x) for x in
                         evaluate(dh, count_shortcut_ranker(h, m))]
        row["hidden-bayes"] = [fmt(x) for x in
                               evaluate(dh, bayes_ranker_from_dist(dh))]
        print(f"N={N} list={1 + m + u}", row)


if __name__ == "__main__":
    table1_leak()
    table2_short_history()
    table3_mrr_matrix()
    table4_collapse_split()
    table5_asymmetry()
    table6_offset()
    table7_sign_flip()
    table8_popularity()
    table9_rho_misspec()
    table10_auc_scaling()
