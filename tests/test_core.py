import unittest
from fractions import Fraction as F

from shortcutlist.core import (
    bayes_ranker_fast, bayes_ranker_from_dist, corrected_offset_odds,
    count_shortcut_ranker, evaluate, expected_auc, expected_rr,
    hidden_dist, hist_count_dist, learned_offset_odds, list_dist,
    neg_counts, neg_group_probs, offset_ranker_odds, posterior,
    prior, repeat_posterior_given_count,
)


class TestDist(unittest.TestCase):
    def test_mass_one_all_generators(self):
        for kind in ["tgb", "fixed", "uniform"]:
            d = list_dist(kind, 12, 6, 3, 3, F(1, 3))
            self.assertEqual(sum(d.values()), F(1))
        d = hidden_dist(12, 6, 3, 3, F(1, 3))
        self.assertEqual(sum(d.values()), F(1))

    def test_prior_sums_and_groups(self):
        p = prior(10, 4, F(2, 5))
        self.assertEqual(sum(p), F(1))
        self.assertEqual(sum(p[:4]), F(2, 5))

    def test_list_size_fixed(self):
        for kind in ["tgb", "fixed", "uniform"]:
            d = list_dist(kind, 12, 6, 3, 3, F(1, 2))
            self.assertTrue(all(len(lst) == 7 for _, lst in d))
            self.assertTrue(all(y in lst for y, lst in d))

    def test_neg_counts_cap_short_history(self):
        # h=3, m=4: pool lịch sử cạn, bù bằng negative chưa tới
        self.assertEqual(neg_counts("tgb", 16, 3, 4, 4, 0), (2, 6))
        self.assertEqual(neg_counts("tgb", 16, 3, 4, 4, 10), (3, 5))


class TestLeak(unittest.TestCase):
    def test_tgb_count_reveals_repeat_exactly(self):
        pc = repeat_posterior_given_count("tgb", 16, 8, 4, 4, F(1, 5))
        self.assertEqual(pc, {4: F(0), 5: F(1)})

    def test_fixed_count_reveals_nothing(self):
        pc = repeat_posterior_given_count("fixed", 16, 8, 4, 4, F(1, 5))
        self.assertEqual(pc, {5: F(1, 5)})

    def test_short_history_no_leak(self):
        for h in [1, 2, 3, 4]:
            pc = repeat_posterior_given_count("tgb", 16, h, 4, 4, F(1, 3))
            self.assertEqual(list(pc.values()), [F(1, 3)])
        pc = repeat_posterior_given_count("tgb", 16, 5, 4, 4, F(1, 3))
        self.assertEqual(pc, {4: F(0), 5: F(1)})

    def test_uniform_partial_leak_monotone(self):
        pc = repeat_posterior_given_count("uniform", 16, 8, 4, 4, F(1, 2))
        vals = [pc[k] for k in sorted(pc)]
        self.assertTrue(all(a < b for a, b in zip(vals, vals[1:])))
        self.assertTrue(all(F(0) < v < F(1) for v in vals))

    def test_hidden_count_independent(self):
        hd = hist_count_dist("fixed", 12, 6, 3, 3, F(1, 2))
        self.assertEqual(set(hd), {(4, True), (4, False)})


class TestPosterior(unittest.TestCase):
    def test_posterior_normalizes_and_zeroes_impossible(self):
        # list tgb với m+1=4 ứng viên lịch sử: positive novel không thể
        lst = frozenset({0, 1, 2, 3, 6, 7, 8})
        post = posterior("tgb", 12, 6, 3, 3, F(1, 2), lst)
        self.assertEqual(sum(post.values()), F(1))
        self.assertEqual(post[6], F(0))
        self.assertEqual(post[8], F(0))
        self.assertEqual(post[0], F(1, 4))

    def test_fast_bayes_matches_posterior(self):
        N, h, m, u, rho = 12, 6, 3, 3, F(1, 3)
        w = [F(2) ** i for i in range(h)] + [F(3) ** i for i in range(N - h)]
        for kind in ["tgb", "fixed", "uniform"]:
            bf = bayes_ranker_fast(kind, N, h, m, u, rho, w)
            d = list_dist(kind, N, h, m, u, rho, w)
            for _, lst in list(d)[:150]:
                post = posterior(kind, N, h, m, u, rho, lst, w)
                sc = bf(lst)
                z = sum(sc.values())
                for i in lst:
                    self.assertEqual(sc[i] / z, post[i])


class TestRankers(unittest.TestCase):
    def setUp(self):
        self.N, self.h, self.m, self.u = 12, 6, 3, 3
        self.rho = F(1, 5)
        self.dt = list_dist("tgb", self.N, self.h, self.m, self.u, self.rho)
        self.df = list_dist("fixed", self.N, self.h, self.m, self.u, self.rho)
        self.dh = hidden_dist(self.N, self.h, self.m, self.u, self.rho)
        self.sc = count_shortcut_ranker(self.h, self.m)

    def test_shortcut_equals_bayes_on_tgb_uniform_weights(self):
        bT = bayes_ranker_fast("tgb", self.N, self.h, self.m, self.u, self.rho)
        self.assertEqual(evaluate(self.dt, self.sc), evaluate(self.dt, bT))

    def test_shortcut_repeat_immune_on_fixed(self):
        rep = lambda y: y < self.h
        self.assertEqual(evaluate(self.df, self.sc, rep)[0],
                         evaluate(self.dt, self.sc, rep)[0])
        nov = lambda y: y >= self.h
        self.assertLess(evaluate(self.df, self.sc, nov)[0],
                        evaluate(self.dt, self.sc, nov)[0])

    def test_shortcut_collapses_on_hidden_both_groups(self):
        for subset in [lambda y: y < self.h, lambda y: y >= self.h]:
            self.assertLess(evaluate(self.dh, self.sc, subset)[0],
                            evaluate(self.dt, self.sc, subset)[0])

    def test_bayes_optimal_on_own_generator(self):
        bF = bayes_ranker_fast("fixed", self.N, self.h, self.m, self.u, self.rho)
        self.assertGreaterEqual(evaluate(self.df, bF)[0],
                                evaluate(self.df, self.sc)[0])
        bH = bayes_ranker_from_dist(self.dh)
        self.assertGreaterEqual(evaluate(self.dh, bH)[0],
                                evaluate(self.dh, self.sc)[0])

    def test_expected_rr_ties(self):
        sc = {0: 1, 1: 1, 2: 0}
        self.assertEqual(expected_rr(sc, 0), F(3, 4))
        self.assertEqual(expected_rr(sc, 2), F(1, 3))
        self.assertEqual(expected_auc(sc, 0), F(3, 4))


class TestOffset(unittest.TestCase):
    def test_correction_recovers_prior_odds(self):
        for tk in ["half", "uniform"]:
            corr = corrected_offset_odds(tk, 12, 6, 3, 3, F(1, 5))
            self.assertEqual(corr, F(1, 4))  # rho/(1-rho)

    def test_hist_only_training_correction_undefined(self):
        self.assertEqual(neg_group_probs("hist", 12, 6, 3, 3, F(1, 2)), F(1))
        self.assertEqual(learned_offset_odds("hist", 12, 6, 3, 3, F(1, 2)), F(0))
        self.assertIsNone(corrected_offset_odds("hist", 12, 6, 3, 3, F(1, 2)))

    def test_corrected_ranker_equals_bayes_on_fixed(self):
        N, h, m, u, rho = 12, 6, 3, 3, F(1, 5)
        df = list_dist("fixed", N, h, m, u, rho)
        corr = corrected_offset_odds("half", N, h, m, u, rho)
        bF = bayes_ranker_fast("fixed", N, h, m, u, rho)
        self.assertEqual(evaluate(df, offset_ranker_odds(h, corr))[0],
                         evaluate(df, bF)[0])

    def test_sign_flip_config(self):
        N, h, m, u, rho = 16, 4, 2, 3, F(1, 3)
        odds = learned_offset_odds("uniform", N, h, m, u, rho)
        corr = corrected_offset_odds("uniform", N, h, m, u, rho)
        self.assertGreater(odds, F(1))
        self.assertLess(corr, F(1))
        # offset đúng cho list uniform (= Bayes), hiệu chỉnh đúng cho fixed
        du = list_dist("uniform", N, h, m, u, rho)
        df = list_dist("fixed", N, h, m, u, rho)
        bU = bayes_ranker_fast("uniform", N, h, m, u, rho)
        bF = bayes_ranker_fast("fixed", N, h, m, u, rho)
        self.assertEqual(evaluate(du, offset_ranker_odds(h, odds))[0],
                         evaluate(du, bU)[0])
        self.assertEqual(evaluate(df, offset_ranker_odds(h, corr))[0],
                         evaluate(df, bF)[0])


if __name__ == "__main__":
    unittest.main()
