"""Census exact candidate list trong temporal link prediction.

Mô hình tự hình thức hoá (chỉ lấy cảm hứng từ abstract arXiv:2612.40226):
- N destination, tập lịch sử H của source có h phần tử (0..h-1),
  phần còn lại là destination chưa từng tới.
- Positive y: repeat (y thuộc H) với xác suất rho, novel với 1-rho;
  trong mỗi nhóm, xác suất tỉ lệ trọng số phổ biến w_i (mặc định đều).
- Ba generator candidate list, tổng số negative cố định m+u:
  * "tgb":   m negative lấy đều từ H\\{y}, u negative lấy đều từ
             phần chưa tới \\{y}. Số ứng viên lịch sử trong list là
             m+1 nếu y repeat, m nếu y novel: thành phần list lộ
             trạng thái repeat/novel của đáp án.
  * "fixed": tổng số ứng viên lịch sử gồm cả positive cố định m+1
             (y repeat: m negative lịch sử; y novel: m+1 negative
             lịch sử, u-1 negative chưa tới). Thành phần không lộ gì.
  * "uniform": m+u negative lấy đều từ mọi destination khác y.
  Khi pool không đủ (h nhỏ), số negative lịch sử bị cắt ở kích thước
  pool và phần thiếu bù bằng negative chưa tới (và ngược lại), giữ
  tổng list cố định -- đúng tinh thần "up to half" của TGB.

Mọi xác suất/MRR/AUC kỳ vọng đều exact Fraction, phá hoà đều.
"""
from fractions import Fraction
from itertools import combinations
from math import comb

F = Fraction


def prior(N, h, rho, weights=None):
    """P(y=i): rho chia theo weights trong H, 1-rho ngoài H."""
    w = weights or [F(1)] * N
    wh = sum(w[:h])
    wu = sum(w[h:])
    p = []
    for i in range(N):
        if i < h:
            p.append(rho * w[i] / wh if wh else F(0))
        else:
            p.append((1 - rho) * w[i] / wu if wu else F(0))
    return p


def neg_counts(kind, N, h, m, u, y):
    """(số negative lịch sử, số negative chưa tới) cho positive y."""
    total = m + u
    pool_h = h - (1 if y < h else 0)
    pool_u = (N - h) - (0 if y < h else 1)
    if kind == "tgb":
        want_h = m
    elif kind == "fixed":
        want_h = m if y < h else m + 1
    elif kind == "uniform":
        return None  # lấy đều từ cả hai pool gộp
    else:
        raise ValueError(kind)
    nh = max(0, min(want_h, pool_h, total))
    nu = total - nh
    if nu > pool_u:  # pool chưa tới thiếu: bù ngược sang lịch sử
        nu = pool_u
        nh = total - nu
    return nh, nu


def list_dist(kind, N, h, m, u, rho, weights=None):
    """Phân phối exact trên (y, frozenset list): dict -> Fraction."""
    p = prior(N, h, rho, weights)
    dist = {}
    for y in range(N):
        if p[y] == 0:
            continue
        if kind == "uniform":
            others = [i for i in range(N) if i != y]
            k = m + u
            prob = p[y] / comb(N - 1, k)
            for negs in combinations(others, k):
                key = (y, frozenset((y,) + negs))
                dist[key] = dist.get(key, F(0)) + prob
        else:
            nh, nu = neg_counts(kind, N, h, m, u, y)
            pool_h = [i for i in range(h) if i != y]
            pool_u = [i for i in range(h, N) if i != y]
            prob = p[y] / (comb(len(pool_h), nh) * comb(len(pool_u), nu))
            for hs in combinations(pool_h, nh):
                for us in combinations(pool_u, nu):
                    key = (y, frozenset((y,) + hs + us))
                    dist[key] = dist.get(key, F(0)) + prob
    return dist


def posterior(kind, N, h, m, u, rho, lst, weights=None):
    """P(y=i | list=lst) exact cho i thuộc lst, theo generator kind."""
    p = prior(N, h, rho, weights)
    unnorm = {}
    for i in lst:
        if p[i] == 0:
            unnorm[i] = F(0)
            continue
        if kind == "uniform":
            lik = F(1, comb(N - 1, m + u))
        else:
            nh, nu = neg_counts(kind, N, h, m, u, i)
            kh = sum(1 for j in lst if j < h) - (1 if i < h else 0)
            ku = len(lst) - 1 - kh
            if kh != nh or ku != nu:
                lik = F(0)
            else:
                pool_h = h - (1 if i < h else 0)
                pool_u = (N - h) - (0 if i < h else 1)
                lik = F(1, comb(pool_h, nh) * comb(pool_u, nu))
        unnorm[i] = p[i] * lik
    z = sum(unnorm.values())
    return {i: (v / z if z else F(0)) for i, v in unnorm.items()}


def expected_rr(scores, y):
    """E[1/rank của y] khi phá hoà đều; scores: dict i->so sánh được."""
    sy = scores[y]
    above = sum(1 for i, s in scores.items() if s > sy)
    tied = sum(1 for s in scores.values() if s == sy)
    return sum(F(1, above + j) for j in range(1, tied + 1)) / tied


def expected_auc(scores, y):
    """AUC pairwise của y so với các negative trong list, hoà tính 1/2."""
    sy = scores[y]
    negs = [s for i, s in scores.items() if i != y]
    if not negs:
        return F(1)
    tot = F(0)
    for s in negs:
        tot += F(1) if sy > s else (F(1, 2) if sy == s else F(0))
    return tot / len(negs)


def evaluate(dist, score_fn, subset=None):
    """(MRR, AUC) kỳ vọng exact; score_fn(lst)->dict điểm.

    subset: None | "repeat" | "novel" -- điều kiện hoá theo y.
    """
    cache = {}
    rr_cache = {}
    mrr = auc = mass = F(0)
    for (y, lst), prob in dist.items():
        # h suy từ score_fn không được; subset dùng thuộc tính y<h
        # do caller đóng gói qua closure nếu cần -- ở đây subset là
        # hàm y->bool hoặc None.
        if subset is not None and not subset(y):
            continue
        if lst not in cache:
            cache[lst] = score_fn(lst)
        sc = cache[lst]
        key = (tuple(sorted(sc.values())), sc[y])
        if key not in rr_cache:
            rr_cache[key] = (expected_rr(sc, y), expected_auc(sc, y))
        rr, au = rr_cache[key]
        mrr += prob * rr
        auc += prob * au
        mass += prob
    if mass == 0:
        return F(0), F(0)
    return mrr / mass, auc / mass


# --- Các ranker -------------------------------------------------------

def bayes_ranker(kind, N, h, m, u, rho, weights=None):
    """Ranker list-aware tối ưu nếu generator thật là kind."""
    def fn(lst):
        return posterior(kind, N, h, m, u, rho, lst, weights)
    return fn


def count_shortcut_ranker(h, m):
    """Chỉ nhìn thành phần list: đủ m+1 ứng viên lịch sử thì xếp
    lịch sử trước, ngược lại xếp chưa-tới trước (hoà trong nhóm)."""
    def fn(lst):
        kh = sum(1 for j in lst if j < h)
        hist_first = kh >= m + 1
        return {i: (1 if (i < h) == hist_first else 0) for i in lst}
    return fn


def offset_ranker(h, delta, weights=None):
    """Ranker pointwise: điểm = log w_i + delta*[i lịch sử].
    So sánh exact bằng cặp (nhóm, w) khi delta là log-odds hữu tỉ:
    ở đây delta là Fraction cộng trực tiếp vào log-trọng-số xấp xỉ
    bằng chính w khi weights đều; xem offset_ranker_odds cho exact."""
    def fn(lst):
        return {i: (delta if i < h else F(0)) +
                (weights[i] if weights else F(0)) for i in lst}
    return fn


def offset_ranker_odds(h, odds, weights=None):
    """Điểm exact dạng odds nhân: score_i = w_i * odds^[i lịch sử].
    odds = exp(delta) hữu tỉ nên thứ tự exact, không cần float."""
    w = weights or None
    def fn(lst):
        return {i: (w[i] if w else F(1)) * (odds if i < h else F(1))
                for i in lst}
    return fn


def neg_group_probs(train_kind, N, h, m, u, rho, weights=None):
    """q_H = P(một negative huấn luyện thuộc H), exact.

    train_kind: "hist" (mọi negative từ H), "half" (m/(m+u) từ H,
    kiểu TGB), "uniform".
    """
    p = prior(N, h, rho, weights)
    q = F(0)
    for y in range(N):
        if p[y] == 0:
            continue
        if train_kind == "hist":
            frac_h = F(1) if h - (1 if y < h else 0) > 0 else F(0)
        elif train_kind == "half":
            nh, nu = neg_counts("tgb", N, h, m, u, y)
            frac_h = F(nh, nh + nu)
        elif train_kind == "uniform":
            frac_h = F(h - (1 if y < h else 0), N - 1)
        else:
            raise ValueError(train_kind)
        q += p[y] * frac_h
    return q


def learned_offset_odds(train_kind, N, h, m, u, rho, weights=None):
    """Odds exp(delta) mà log-linear một đặc trưng [i thuộc H] học được
    ở optimum quần thể khi huấn luyện positive vs negative lấy mẫu:
    delta = log[ (rho/(1-rho)) * (q_U/q_H) ]. Trả Fraction exact."""
    q_h = neg_group_probs(train_kind, N, h, m, u, rho, weights)
    if q_h == 1:
        return F(0)  # offset -> -vô hạn: lịch sử bị đè tuyệt đối
    if q_h == 0:
        return None  # offset -> +vô hạn
    return (rho / (1 - rho)) * ((1 - q_h) / q_h)


def corrected_offset_odds(train_kind, N, h, m, u, rho, weights=None):
    """Trừ log xác suất lấy mẫu: delta - log(q_H/q_U) = log odds tiên
    nghiệm rho/(1-rho). Trả về odds đã hiệu chỉnh, exact."""
    q_h = neg_group_probs(train_kind, N, h, m, u, rho, weights)
    if q_h in (F(0), F(1)):
        # Negative không bao giờ đến từ một nhóm: log xác suất lấy
        # mẫu vô hạn, hiệu chỉnh không xác định (vi phạm support).
        return None
    odds = learned_offset_odds(train_kind, N, h, m, u, rho, weights)
    return odds * (q_h / (1 - q_h))


def hist_count_dist(kind, N, h, m, u, rho, weights=None):
    """Phân phối exact của (số ứng viên lịch sử trong list, y repeat?)."""
    dist = list_dist(kind, N, h, m, u, rho, weights)
    out = {}
    for (y, lst), prob in dist.items():
        kh = sum(1 for j in lst if j < h)
        key = (kh, y < h)
        out[key] = out.get(key, F(0)) + prob
    return out


def repeat_posterior_given_count(kind, N, h, m, u, rho, weights=None):
    """P(y repeat | số ứng viên lịch sử = k) cho từng k quan sát được."""
    hd = hist_count_dist(kind, N, h, m, u, rho, weights)
    out = {}
    for k in sorted({k for k, _ in hd}):
        rep = hd.get((k, True), F(0))
        nov = hd.get((k, False), F(0))
        out[k] = rep / (rep + nov)
    return out


def mixture_dist(dists_weights):
    """Hỗn hợp exact của các phân phối (y, list)."""
    out = {}
    for dist, w in dists_weights:
        for key, prob in dist.items():
            out[key] = out.get(key, F(0)) + w * prob
    return out


def hidden_dist(N, h, m, u, rho, weights=None):
    """List che giấu thành phần: tổng ứng viên lịch sử K thuộc
    {m, m+1} đều nhau, độc lập với trạng thái repeat/novel của y
    (hỗn hợp 1/2 fixed(m-1) + 1/2 fixed(m)). Đếm lịch sử không
    còn thông tin về đáp án, nhưng vẫn biến thiên để đánh lừa
    ranker học shortcut đếm."""
    return mixture_dist([
        (list_dist("fixed", N, h, m - 1, u + 1, rho, weights), F(1, 2)),
        (list_dist("fixed", N, h, m, u, rho, weights), F(1, 2)),
    ])


def posterior_from_dist(dist, lst):
    """P(y=i | list=lst) tính trực tiếp từ phân phối chung exact."""
    unnorm = {}
    for (y, l), prob in dist.items():
        if l == lst:
            unnorm[y] = unnorm.get(y, F(0)) + prob
    z = sum(unnorm.values())
    return {i: unnorm.get(i, F(0)) / z for i in lst}


def bayes_ranker_from_dist(dist):
    """Ranker Bayes tối ưu cho phân phối chung cho trước (cache)."""
    by_list = {}
    for (y, l), prob in dist.items():
        by_list.setdefault(l, {})[y] = by_list.setdefault(l, {}).get(y, F(0)) + prob
    cache = {}
    def fn(lst):
        if lst not in cache:
            unnorm = by_list.get(lst, {})
            z = sum(unnorm.values())
            cache[lst] = {i: (unnorm.get(i, F(0)) / z if z else F(0)) for i in lst}
        return cache[lst]
    return fn


def bayes_ranker_fast(kind, N, h, m, u, rho, weights=None):
    """Bayes list-aware dạng đóng: điểm_i = p_i * lik_{nhóm(i)}(k_h),
    lik chỉ phụ thuộc số ứng viên lịch sử k_h của list. Tương đương
    posterior() nhưng không liệt kê lại tổ hợp cho từng list."""
    p = prior(N, h, rho, weights)
    def lik(i, kh, lst_len):
        if kind == "uniform":
            return F(1, comb(N - 1, m + u))
        nh, nu = neg_counts(kind, N, h, m, u, i)
        my_kh = nh + (1 if i < h else 0)
        if kh != my_kh or lst_len - 1 - (kh - (1 if i < h else 0)) != nu:
            return F(0)
        pool_h = h - (1 if i < h else 0)
        pool_u = (N - h) - (0 if i < h else 1)
        return F(1, comb(pool_h, nh) * comb(pool_u, nu))
    cache = {}
    def fn(lst):
        kh = sum(1 for j in lst if j < h)
        key = (kh, len(lst))
        if key not in cache:
            # hệ số likelihood theo nhóm (mọi i cùng nhóm như nhau
            # trừ p_i): lấy i đại diện mỗi nhóm
            lh = lik(0, kh, len(lst)) if h > 0 else F(0)
            lu = lik(N - 1, kh, len(lst)) if N > h else F(0)
            cache[key] = (lh, lu)
        lh, lu = cache[key]
        return {i: p[i] * (lh if i < h else lu) for i in lst}
    return fn
