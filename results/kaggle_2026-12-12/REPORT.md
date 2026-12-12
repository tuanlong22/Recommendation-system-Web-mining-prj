# AspectRec — báo cáo chạy 2026-12-12 01:04
Gói dữ liệu 2026-12-11T15:17:20+00:00 · luật v3 · GPU Tesla T4 · PPR torch · tổng 68 phút

### Phần 1: baseline trên validation
                     run    model  best_epoch  ndcg@10  recall@20  recall@100  ndcg@10 thưa  recall@100 thưa  rank tv thưa  hits@10 thưa  ndcg@10 dày  phút
  bpr_lr1e-3_reg1e-4_val      bpr        90.0   0.0016     0.0043      0.0131        0.0000           0.0004       28319.5             0       0.0030   3.5
  bpr_lr1e-3_reg1e-5_val      bpr       115.0   0.0017     0.0042      0.0128        0.0000           0.0004       27866.5             0       0.0031   4.2
  bpr_lr5e-3_reg1e-4_val      bpr        35.0   0.0015     0.0039      0.0127        0.0000           0.0010       28416.0             0       0.0028   2.0
  bpr_lr5e-3_reg1e-5_val      bpr        25.0   0.0015     0.0036      0.0126        0.0000           0.0003       28976.5             0       0.0028   1.7
lgcn2_lr1e-3_reg1e-4_val lightgcn        25.0   0.0080     0.0163      0.0433        0.0003           0.0021       10653.5             2       0.0160   3.6
lgcn2_lr1e-3_reg1e-5_val lightgcn        20.0   0.0080     0.0161      0.0429        0.0003           0.0019       10851.0             2       0.0160   3.2
lgcn3_lr1e-3_reg1e-4_val lightgcn        50.0   0.0083     0.0179      0.0490        0.0003           0.0041        9716.0             2       0.0168   6.4
lgcn3_lr1e-3_reg1e-5_val lightgcn        50.0   0.0083     0.0179      0.0490        0.0003           0.0041        9731.5             2       0.0168   6.4
                 pop_val      pop         NaN   0.0040     0.0087      0.0268        0.0000           0.0000       20334.5             0       0.0076   0.1

Chọn: {"bpr": ["bpr_lr1e-3_reg1e-5_val", 115], "lightgcn": ["lgcn3_lr1e-3_reg1e-4_val", 50]}

### Phần 2: tốt nhất theo NDCG@10 toàn bộ (validation)
 config                        combo  ndcg@10 all  recall@20 all  ndcg@10 sparse  recall@100 sparse  median_best_rank sparse  hits@10 sparse  ndcg@10 dense
      A                            A       0.0083         0.0179          0.0003             0.0041                   9716.0               2         0.0168
 ASPECT                    ASPECT|k3       0.0010         0.0038          0.0000             0.0000                  22959.5               0         0.0022
      B               B|beta0.1|lam0       0.0086         0.0186          0.0005             0.0041                   9713.5               4         0.0172
      C             C|beta0.1|lam0.1       0.0085         0.0184          0.0004             0.0041                   9720.5               4         0.0170
      D                D|gamma0.1|k1       0.0085         0.0183          0.0003             0.0041                   9741.5               2         0.0169
     D'               D'|gamma0.1|k3       0.0083         0.0184          0.0003             0.0039                   9754.5               2         0.0167
      E E|beta0.1|gamma0.1|lam0.1|k1       0.0087         0.0186          0.0004             0.0043                   9733.5               3         0.0173
    PPR                     PPR|lam0       0.0055         0.0130          0.0017             0.0154                  14480.0              22         0.0101
QUALITY                   QUALITY|k3       0.0013         0.0018          0.0000             0.0000                  21089.0               0         0.0027


### Phần 2: tốt nhất theo NDCG@10 nhóm thưa (validation)
 config                      combo  ndcg@10 all  recall@20 all  ndcg@10 sparse  recall@100 sparse  median_best_rank sparse  hits@10 sparse  ndcg@10 dense
      A                          A       0.0083         0.0179          0.0003             0.0041                   9716.0               2         0.0168
 ASPECT                  ASPECT|k1       0.0004         0.0022          0.0000             0.0007                  23371.5               0         0.0008
      B               B|beta1|lam0       0.0078         0.0190          0.0012             0.0093                   9722.0              14         0.0151
      C             C|beta1|lam0.1       0.0079         0.0188          0.0009             0.0072                   9771.0              10         0.0157
      D              D|gamma0.1|k1       0.0085         0.0183          0.0003             0.0041                   9741.5               2         0.0169
     D'             D'|gamma0.1|k1       0.0083         0.0180          0.0003             0.0039                   9680.5               2         0.0166
      E E|beta1|gamma0.1|lam0.1|k1       0.0080         0.0188          0.0009             0.0072                   9799.5              10         0.0159
    PPR                   PPR|lam0       0.0055         0.0130          0.0017             0.0154                  14480.0              22         0.0101
QUALITY                 QUALITY|k1       0.0002         0.0016          0.0000             0.0000                  22625.0               0         0.0005

Trùng top-20 với Popularity: {"LightGCN": 0.166, "PPR λ=0": 0.042, "PPR λ=0.1": 0.132}

### Phần 3: Bảng 2 trên TEST
   combo  ndcg@10 all  recall@20 all  ndcg@10 sparse  recall@100 sparse  median_best_rank sparse  hits@10 sparse  ndcg@10 dense
     POP       0.0034         0.0086          0.0000             0.0000                  22594.0               0         0.0063
     BPR       0.0018         0.0047          0.0000             0.0007                  25140.5               0         0.0034
       A       0.0086         0.0198          0.0001             0.0017                   9752.0               1         0.0170
       B       0.0090         0.0205          0.0002             0.0025                   9733.0               3         0.0178
       C       0.0089         0.0203          0.0001             0.0024                   9748.0               2         0.0176
       D       0.0088         0.0194          0.0001             0.0019                   9779.0               1         0.0172
      D'       0.0087         0.0197          0.0001             0.0017                   9895.0               1         0.0172
       E       0.0089         0.0200          0.0001             0.0022                   9796.0               1         0.0176
E@sparse       0.0093         0.0210          0.0005             0.0049                   9915.5               7         0.0182


### Phần 3: bootstrap trên TEST (1.000 lần, theo người dùng)
so sánh  group     metric   delta  ci_low  ci_high  n_users  có ý nghĩa  hits@10 x  hits@10 y
  E − A    all    ndcg@10  0.0003  0.0001   0.0005    11650        True        352        338
  E − A    all recall@100  0.0012  0.0001   0.0023    11650        True        352        338
  E − A sparse    ndcg@10  0.0000  0.0000   0.0001     4718       False          1          1
  E − A sparse recall@100  0.0005  0.0000   0.0011     4718       False          1          1
  E − A  dense    ndcg@10  0.0006  0.0002   0.0010     7388        True        351        337
  E − A  dense recall@100  0.0022  0.0002   0.0040     7388        True        351        337
 D − D'    all    ndcg@10  0.0000 -0.0001   0.0001    11650       False        346        346
 D − D'    all recall@100  0.0010  0.0001   0.0019    11650        True        346        346
 D − D' sparse    ndcg@10  0.0000  0.0000   0.0001     4718       False          1          1
 D − D' sparse recall@100  0.0002  0.0000   0.0006     4718       False          1          1
 D − D'  dense    ndcg@10 -0.0000 -0.0002   0.0002     7388       False        345        345
 D − D'  dense recall@100  0.0016 -0.0001   0.0032     7388       False        345        345
  C − B    all    ndcg@10 -0.0001 -0.0003   0.0000    11650       False        355        362
  C − B    all recall@100 -0.0002 -0.0006   0.0001    11650       False        355        362
  C − B sparse    ndcg@10 -0.0001 -0.0002   0.0000     4718       False          2          3
  C − B sparse recall@100 -0.0001 -0.0003   0.0000     4718       False          2          3
  C − B  dense    ndcg@10 -0.0002 -0.0005   0.0001     7388       False        353        359
  C − B  dense recall@100 -0.0006 -0.0014   0.0001     7388       False        353        359
  B − A    all    ndcg@10  0.0004  0.0001   0.0006    11650        True        362        338
  B − A    all recall@100  0.0012  0.0005   0.0020    11650        True        362        338
  B − A sparse    ndcg@10  0.0001  0.0000   0.0003     4718       False          3          1
  B − A sparse recall@100  0.0008  0.0002   0.0017     4718        True          3          1
  B − A  dense    ndcg@10  0.0008  0.0003   0.0012     7388        True        359        337
  B − A  dense recall@100  0.0024  0.0011   0.0038     7388        True        359        337
  D − A    all    ndcg@10  0.0001 -0.0000   0.0003    11650       False        346        338
  D − A    all recall@100  0.0006 -0.0005   0.0018    11650       False        346        338
  D − A sparse    ndcg@10  0.0000  0.0000   0.0001     4718       False          1          1
  D − A sparse recall@100  0.0002  0.0000   0.0006     4718       False          1          1
  D − A  dense    ndcg@10  0.0002 -0.0001   0.0005     7388       False        345        337
  D − A  dense recall@100  0.0013 -0.0006   0.0031     7388       False        345        337
 D' − A    all    ndcg@10  0.0001 -0.0000   0.0002    11650       False        346        338
 D' − A    all recall@100 -0.0004 -0.0015   0.0007    11650       False        346        338
 D' − A sparse    ndcg@10  0.0000  0.0000   0.0000     4718       False          1          1
 D' − A sparse recall@100  0.0000  0.0000   0.0000     4718       False          1          1
 D' − A  dense    ndcg@10  0.0002 -0.0000   0.0005     7388       False        345        337
 D' − A  dense recall@100 -0.0003 -0.0022   0.0016     7388       False        345        337

Demo: hợp lệ · 300 người dùng · 30 lời giải thích để chấm