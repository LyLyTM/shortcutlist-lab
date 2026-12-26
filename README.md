# shortcutlist-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **shortcut
learning từ candidate list lấy mẫu trong temporal link prediction**:
khi nào thành phần của list tự lộ đáp án, ranker học shortcut sụp ra
sao khi list bị che giấu thành phần, và hiệu chỉnh xác suất lấy mẫu
thật sự sửa được gì.

Lấy cảm hứng từ abstract của *Shortcut Learning From Sampled Candidate
Lists in Temporal Link Prediction* (Nipun Bansal, arXiv:2612.40226,
nộp 24/12/2026). Lab chỉ đọc abstract nên **không tái lập** TGB,
DyGFormer hay con số MRR giảm 66,6 điểm của bài báo; mọi mô hình dưới
đây do lab tự hình thức hoá để kiểm chứng exact các cơ chế mà
abstract khẳng định, trong một census hữu hạn.

## Mô hình

`N` destination, tập lịch sử `H` của source có `h` phần tử. Positive
`y` là repeat (`y ∈ H`) với xác suất `rho`, novel với `1−rho`; trong
mỗi nhóm xác suất tỉ lệ trọng số phổ biến `w_i`. Ba generator list
(tổng negative cố định `m+u`, pool thiếu thì bù chéo — "up to half"):

- **tgb**: `m` negative đều từ `H∖{y}`, `u` negative đều từ phần chưa
  tới. Số ứng viên lịch sử trong list là `m+1` nếu repeat, `m` nếu
  novel.
- **fixed**: tổng ứng viên lịch sử gồm cả positive cố định `m+1`
  (generator bài báo đề xuất).
- **uniform**: `m+u` negative đều từ mọi destination khác.
- **hidden**: tổng ứng viên lịch sử `K ∈ {m, m+1}` đều nhau, độc lập
  với repeat/novel — list che giấu thành phần nhưng vẫn biến thiên.

Ranker: Bayes list-aware tối ưu theo từng generator (posterior exact,
dạng đóng theo nhóm), shortcut chỉ đếm lịch sử, ranker pointwise
offset `odds^[i∈H]` với offset học ở optimum quần thể của log-linear
một đặc trưng, bản hiệu chỉnh trừ log xác suất lấy mẫu, và ranker
chỉ dùng phổ biến. MRR/AUC kỳ vọng exact, phá hoà đều.

## Phát hiện chính (benchmark 10 bảng)

- **Đếm lịch sử lộ đáp án hoàn hảo — nhưng chỉ khi lịch sử đủ dài**:
  list tgb có `P(repeat | k=m+1) = 1`, `P(repeat | k=m) = 0` exact mọi
  `rho`; thông tin tương hỗ tại `rho=1/2` đúng **1 bit**. List fixed:
  `P(repeat|k) = rho`, MI = 0. List uniform chỉ rò 0,038 bit
  (`N=16, h=8, m=u=4, rho=1/2`). Biên sắc exact: `h <= m` thì pool
  lịch sử cạn, số đếm hằng số `= h` và rò rỉ biến mất hoàn toàn
  (`P(repeat|k) = rho`); `h = m+1` là rò hoàn hảo ngay. "Source có
  lịch sử dài" của abstract có ngưỡng chính xác `h > m`.
- **Shortcut đếm = Bayes tối ưu trên list tgb** (trọng số đều): MRR
  giống hệt exact mọi `rho` (0,5208 tại `m=u=3`), và không phụ thuộc
  `rho` — thành phần list là thống kê đủ, ranker không cần biết tỉ lệ
  repeat. AUC shortcut trên tgb ghim 0,75 mọi cỡ list `m=u`
  (3→9 ứng viên), trong khi MRR giảm 0,75→0,4567.
- **Sụp đổ khi che giấu phụ thuộc cách che**: trên list **fixed**,
  MRR repeat của shortcut **không đổi chút nào** (0,5208) — tổng cố
  định `m+1` luôn kích hoạt nhánh "lịch sử trước", repeat vẫn ở nhóm
  đầu; toàn bộ thiệt hại dồn vào novel (0,5208→0,1698), AUC tụt dưới
  mức ngẫu nhiên (0,4583 tại list 7). Chỉ list **hidden** (tổng biến
  thiên ngẫu nhiên) mới đánh sụp cả repeat: 0,5208→0,3453 tại
  `m=u=3`, và tệ nhất khi `m` nhỏ — `m=1, u=7`: repeat MRR
  0,7500→0,4306 (−31,9 điểm). Con số "repeat giảm tới 66,6 điểm" của
  abstract vì thế là tính chất của generator che giấu cụ thể, không
  phải của mọi list không rò rỉ.
- **Generator fixed gần như miễn phí cho ranker tối ưu**: Bayes trên
  fixed đạt 0,5269/0,4005/0,4506 tại `rho=1/5, 1/2, 4/5` so với Bayes
  trên tgb 0,5208 — bỏ rò rỉ không tốn MRR tối ưu (thậm chí lãi khi
  `rho` lệch), chỉ giết shortcut. Ngược lại Bayes huấn luyện trên
  hidden đem sang tgb có thể thảm hoạ: 0,1899 tại `rho=1/2`, tệ hơn
  cả shortcut trên hidden — posterior của generator này anti-correlate
  với thành phần list tgb.
- **Offset và hiệu chỉnh: đúng/sai phụ thuộc generator đánh giá**.
  Offset học được có odds exact `(rho/(1−rho))·(q_U/q_H)`; hiệu chỉnh
  trừ log xác suất lấy mẫu khôi phục đúng odds tiên nghiệm
  `rho/(1−rho)`, và ranker hiệu chỉnh **trùng exact** Bayes trên list
  fixed (khớp khẳng định MLP hiệu chỉnh ngang list-aware của
  abstract, ở dạng exact). Nhưng khi `h ≪ N` và `rho < 1/2`, hiệu
  chỉnh **đảo dấu** offset (odds 17/11 → 1/2 tại `N=16, h=4, rho=1/3`,
  train uniform): offset chưa hiệu chỉnh trùng exact Bayes trên list
  **uniform** (0,4497) và hiệu chỉnh làm nó tệ đi (0,3835), trong khi
  trên fixed thì ngược lại (0,3407 → 0,4759 = Bayes). Hiệu chỉnh
  không "sửa lỗi" tuyệt đối — nó đổi mục tiêu từ posterior của
  sampler huấn luyện sang tiên nghiệm, đúng khi generator đánh giá
  là fixed, sai khi là uniform.
- **Biên support: hiệu chỉnh không xác định khi negative chỉ đến từ
  một nhóm**. Train toàn negative lịch sử (`q_H = 1`) cho offset
  `→ −∞` (odds 0) và log xác suất lấy mẫu vô hạn — không có hiệu
  chỉnh hữu hạn nào cứu được; phải đổi sampler huấn luyện.
- **Tín hiệu phổ biến không cứu shortcut, và không thay được rò rỉ**:
  trọng số hình học tỉ số `r=4` đưa Bayes tgb lên 0,9104 nhưng MRR
  shortcut đứng yên 0,5208 (nó mù trước phổ biến); ranker chỉ-phổ-biến
  gần Bayes trên fixed/hidden (0,7502 so 0,7679) nhưng hụt xa trên tgb
  (0,7671 so 0,9104) — phần chênh đúng là giá trị của thông tin thành
  phần list mà pointwise không dùng được. Bayes hidden = Bayes fixed
  exact mọi `r` trong census.
- **Sai `rho` chỉ quan trọng qua một ngưỡng**: Bayes tgb bất biến
  hoàn toàn với `rho'` giả định; Bayes fixed giữ tối ưu cho mọi
  `rho'` cùng phía ngưỡng posterior, và sụp về mức shortcut
  (0,5269→0,2400 tại `rho=1/5`) khi `rho'` vượt ngưỡng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 10 bảng, ~37 giây
```

## English summary

Exact rational census of sampled candidate lists in temporal link
prediction, inspired by the abstract of arXiv:2612.40226 (abstract
only; TGB numbers not reproduced). A TGB-style list leaks the
repeat/novel status of the positive perfectly (1 bit at rho=1/2) —
but only when the source history exceeds the historical-negative
quota (`h > m`); at `h <= m` the leak vanishes exactly. A pure
counting shortcut equals the Bayes-optimal list-aware ranker on such
lists, is untouched on repeat positives by the fixed-total generator
(all damage lands on novel positives), and collapses on both groups
only when the historical total is randomised. Sampling-probability
correction recovers the prior odds exactly and matches Bayes on
fixed lists, yet flips the offset sign and hurts on uniform lists
when history is short; it is undefined when training negatives come
from a single group. Popularity signal never rescues the shortcut,
whose MRR is invariant to it.
