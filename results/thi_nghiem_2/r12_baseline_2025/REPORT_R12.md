# AspectRec, R12: baseline 2025 · 2026-12-15 05:06
Gói dữ liệu 2026-12-12T16:56:04+00:00 · luật v3 · GPU Tesla T4 · tổng 91 phút
LightGCN seed 0 validation lệch 8.3e-17 so với thí nghiệm 2

### LightCCF trên validation
   model  tau  ssl_lambda  best_epoch  phút  ndcg@10 all  recall@20 all  recall@100 all  ndcg@10 dense  ndcg@10 sparse  recall@100 sparse  hits@10 sparse  median_best_rank sparse
LightCCF 0.20         0.5          15   4.2       0.0099         0.0222          0.0516         0.0190          0.0009             0.0127               8                  13332.0
LightCCF 0.20         1.0          15   4.2       0.0101         0.0222          0.0523         0.0191          0.0010             0.0129               9                  13206.5
LightCCF 0.20         5.0          15   4.2       0.0101         0.0221          0.0525         0.0193          0.0009             0.0129               9                  13142.5
LightCCF 0.24         0.5          15   4.2       0.0101         0.0225          0.0543         0.0194          0.0007             0.0117               7                  12352.0
LightCCF 0.24         1.0          15   4.2       0.0102         0.0225          0.0545         0.0196          0.0008             0.0117               7                  12028.5
LightCCF 0.24         5.0          15   4.2       0.0104         0.0225          0.0547         0.0199          0.0008             0.0123               7                  11897.5
LightCCF 0.28         0.5          15   4.2       0.0100         0.0226          0.0553         0.0193          0.0006             0.0113               7                  11236.0
LightCCF 0.28         1.0          15   4.2       0.0102         0.0230          0.0561         0.0197          0.0007             0.0108               7                  11013.5
LightCCF 0.28         5.0          45   6.9       0.0106         0.0247          0.0576         0.0206          0.0008             0.0128               7                  11002.0

### CAGED trên validation
model  caged_eps  caged_beta  best_epoch  phút  ndcg@10 all  recall@20 all  recall@100 all  ndcg@10 dense  ndcg@10 sparse  recall@100 sparse  hits@10 sparse  median_best_rank sparse   caged_updates
CAGED      0.001         0.0          50   6.8       0.0084         0.0182          0.0489         0.0168          0.0003             0.0041               2                   9771.5 [5, 10, 15, 25]
CAGED      0.001         1.0          50   6.8       0.0084         0.0182          0.0489         0.0168          0.0003             0.0041               2                   9766.0 [5, 10, 15, 25]
CAGED      0.010         0.0          50   6.8       0.0082         0.0183          0.0497         0.0165          0.0003             0.0043               2                  10056.5     [5, 10, 25]
CAGED      0.010         1.0          50   6.8       0.0082         0.0184          0.0497         0.0165          0.0003             0.0043               2                  10055.0     [5, 10, 25]
CAGED      0.100         0.0          15   3.9       0.0079         0.0160          0.0463         0.0159          0.0003             0.0032               2                  11082.0         [5, 10]
CAGED      0.100         1.0          15   3.9       0.0079         0.0160          0.0464         0.0160          0.0003             0.0032               2                  11054.0         [5, 10]

### Cấu hình chọn (NDCG@10 validation)
{"LightCCF": {"model": "lightccf", "params": {"tau": 0.28, "ssl_lambda": 5.0}, "best_epoch": 45, "caged_updates": null, "val": {"ndcg@10 all": 0.0106474612992905, "recall@20 all": 0.0246809558613371, "recall@100 all": 0.0575787356483277, "ndcg@10 dense": 0.0206451684349767, "ndcg@10 sparse": 0.0007743757428738, "recall@100 sparse": 0.0128150948991696, "hits@10 sparse": 7.0, "median_best_rank sparse": 11002.0}}, "CAGED": {"model": "caged", "params": {"caged_eps": 0.001, "caged_beta": 0.0}, "best_epoch": 50, "caged_updates": [5, 10, 15, 25], "val": {"ndcg@10 all": 0.0083531220961311, "recall@20 all": 0.0182084902139452, "recall@100 all": 0.0488896755072281, "ndcg@10 dense": 0.0167720002874289, "ndcg@10 sparse": 0.0002965599051008, "recall@100 sparse": 0.0040776986951364, "hits@10 sparse": 2.0, "median_best_rank sparse": 9771.5}, "fixed": {"caged_scvar": 1.0, "caged_lr": 0.0005}}, "base": {"model": "lightgcn", "dim": 64, "layers": 3, "lr": 0.001, "reg": 0.0001, "batch": 4096, "epochs": 300, "eval_every": 5, "patience": 6, "early_stop": true, "seed": 0}}

### Test 1 (đã dùng; không chọn gì từ bảng này)
     model  ndcg@10 all  recall@100 all  ndcg@10 sparse  recall@100 sparse  hits@10 sparse  best_epoch  phút  recall@20 all  ndcg@10 dense  median_best_rank sparse
A (Bảng 2)       0.0086          0.0535          0.0001             0.0017             1.0         NaN   NaN            NaN            NaN                      NaN
B (Bảng 2)       0.0090          0.0547          0.0002             0.0025             3.0         NaN   NaN            NaN            NaN                      NaN
E (Bảng 2)       0.0089          0.0547          0.0001             0.0022             1.0         NaN   NaN            NaN            NaN                      NaN
  LightCCF       0.0105          0.0576          0.0003             0.0117             4.0        45.0   3.9          0.024         0.0203                  10707.0
     CAGED       0.0087          0.0538          0.0001             0.0017             1.0        50.0   4.0          0.020         0.0171                   9727.5