"""S_Aspect có phân biệt được sản phẩm người dùng thực sự mua (val) với sản phẩm ngẫu nhiên không?

Với mỗi cặp đúng (u, i) trong val, so S_Aspect(u, i) với S_Aspect(u, j) cho j lấy ngẫu nhiên cùng nhóm độ thưa.
AUC = P(S đúng > S ngẫu nhiên) + 0,5·P(bằng nhau). AUC ≈ 0,5 nghĩa là tín hiệu không cá nhân hóa được.
Cũng so với "điểm chất lượng" không cá nhân hóa (trung bình s_i(a)) để xem S_Aspect có hơn một prior chất lượng không.

Dùng: python 06_aspect_signal_test.py <split_dir> <lexicon_dir>
(Tái dùng hàm mine() trong 04_aspect_coverage.py bằng cách import động.)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sd, lexd = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location("cov", Path(__file__).with_name("04_aspect_coverage.py"))
sys.argv = [sys.argv[0], str(sd), lexd]
# chạy lại script 04 để có ra, w, Smat (in lại báo cáo độ phủ)
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)
w, Smat, cnt, vw = cov.w, cov.Smat, cov.cnt, cov.vw

rng = np.random.default_rng(0)
quality = Smat.mean(axis=1)  # prior chất lượng, không cá nhân hóa
print("\n=== Khả năng phân biệt (AUC, 1 mẫu âm ngẫu nhiên cùng nhóm cho mỗi cặp đúng) ===")
mean_s = {}
for name, pool_mask, m in (("thưa 1–5", cnt <= 5, (vw.cnt >= 1) & (vw.cnt <= 5)), ("dày >5", cnt > 5, vw.cnt > 5)):
    pool = cnt[pool_mask].index.to_numpy()
    sub = vw[m]
    neg = rng.choice(pool, size=len(sub))

    def S(u, i):
        if u not in w.index or i not in Smat.index:
            return 0.0
        return float(w.loc[u].values @ Smat.loc[i].values)

    sp = np.array([S(u, i) for u, i in zip(sub.user_id, sub.parent_asin)])
    sn = np.array([S(u, j) for u, j in zip(sub.user_id, neg)])
    qp = quality.reindex(sub.parent_asin).fillna(0).to_numpy()
    qn = quality.reindex(neg).fillna(0).to_numpy()
    auc = lambda a, b: float((a > b).mean() + 0.5 * (a == b).mean())
    print(f"SP {name}: n={len(sub):,} | AUC S_Aspect = {auc(sp, sn):.3f} | AUC prior chất lượng = {auc(qp, qn):.3f} "
          f"| S TB đúng {sp.mean():+.3f} vs ngẫu nhiên {sn.mean():+.3f}")
    mean_s[name] = Smat.reindex(pool).fillna(0).abs().max(axis=1).mean()
print(f"\nmax_a |s_i(a)| trung bình: thưa {mean_s['thưa 1–5']:.3f} vs dày {mean_s['dày >5']:.3f} "
      "(k = 3 kéo sản phẩm thưa về 0 → S_Aspect thiên về sản phẩm dày khi xếp hạng chung)")
