# AspectRec — phân tích bổ sung 2026-12-12 06:03
Gói dữ liệu 2026-12-11T15:17:20+00:00 · GPU Tesla T4 · PPR torch · tổng 10 phút
Tham số (chọn trên validation): {"A": "A", "B": "B|beta0.1|lam0", "E": "E|beta0.1|gamma0.1|lam0.1|k1", "B@sparse": "B|beta1|lam0", "E@sparse": "E|beta1|gamma0.1|lam0.1|k1", "PPR": "PPR|lam0"}
Độ lệch so với lần chạy chính: {"A": 9.86623976961809e-17, "B": 5.551115123125783e-17, "E": 9.540979117872439e-17, "E@sparse": 8.131516293641283e-17}

### Bảng test
   combo  ndcg@10 all  recall@20 all  recall@100 all  ndcg@10 sparse  recall@20 sparse  recall@100 sparse  hits@10 sparse  median_best_rank sparse  ndcg@10 dense  recall@100 dense
       A       0.0086         0.0198          0.0535          0.0001            0.0008             0.0017               1                   9752.0         0.0170            0.1129
       B       0.0090         0.0205          0.0547          0.0002            0.0008             0.0025               3                   9733.0         0.0178            0.1153
       E       0.0089         0.0200          0.0547          0.0001            0.0006             0.0022               1                   9796.0         0.0176            0.1151
B@sparse       0.0094         0.0208          0.0571          0.0008            0.0022             0.0064               8                   9779.0         0.0180            0.1179
E@sparse       0.0093         0.0210          0.0566          0.0005            0.0018             0.0049               7                   9915.5         0.0182            0.1174
     PPR       0.0061         0.0141          0.0388          0.0010            0.0045             0.0117              12                  15971.5         0.0113            0.0777

### Bootstrap (1.000 lần, theo người dùng)
            so sánh  group     metric    delta   ci_low  ci_high  n_users  có ý nghĩa  hits@10 x  hits@10 y
       E@sparse − A    all    ndcg@10  0.00070  0.00011  0.00134    11650        True        365        338
       E@sparse − A    all  recall@20  0.00117 -0.00000  0.00258    11650       False        365        338
       E@sparse − A    all recall@100  0.00309  0.00130  0.00493    11650        True        365        338
       E@sparse − A sparse    ndcg@10  0.00047  0.00014  0.00086     4718        True          7          1
       E@sparse − A sparse  recall@20  0.00096 -0.00014  0.00219     4718       False          7          1
       E@sparse − A sparse recall@100  0.00326  0.00178  0.00492     4718        True          7          1
       E@sparse − A  dense    ndcg@10  0.00123  0.00010  0.00243     7388        True        358        337
       E@sparse − A  dense  recall@20  0.00225 -0.00010  0.00454     7388       False        358        337
       E@sparse − A  dense recall@100  0.00447  0.00137  0.00784     7388        True        358        337
       B@sparse − A    all    ndcg@10  0.00073  0.00001  0.00151    11650        True        376        338
       B@sparse − A    all  recall@20  0.00097 -0.00046  0.00260    11650       False        376        338
       B@sparse − A    all recall@100  0.00355  0.00150  0.00566    11650        True        376        338
       B@sparse − A sparse    ndcg@10  0.00070  0.00020  0.00131     4718        True          8          1
       B@sparse − A sparse  recall@20  0.00138  0.00021  0.00276     4718        True          8          1
       B@sparse − A sparse recall@100  0.00472  0.00293  0.00661     4718        True          8          1
       B@sparse − A  dense    ndcg@10  0.00100 -0.00035  0.00234     7388       False        368        337
       B@sparse − A  dense  recall@20  0.00147 -0.00137  0.00423     7388       False        368        337
       B@sparse − A  dense recall@100  0.00502  0.00124  0.00881     7388        True        368        337
E@sparse − B@sparse    all    ndcg@10 -0.00003 -0.00039  0.00032    11650       False        365        376
E@sparse − B@sparse    all  recall@20  0.00020 -0.00075  0.00112    11650       False        365        376
E@sparse − B@sparse    all recall@100 -0.00046 -0.00172  0.00069    11650       False        365        376
E@sparse − B@sparse sparse    ndcg@10 -0.00023 -0.00052  0.00001     4718       False          7          8
E@sparse − B@sparse sparse  recall@20 -0.00042 -0.00106  0.00000     4718       False          7          8
E@sparse − B@sparse sparse recall@100 -0.00146 -0.00245 -0.00054     4718        True          7          8
E@sparse − B@sparse  dense    ndcg@10  0.00023 -0.00045  0.00095     7388       False        358        368
E@sparse − B@sparse  dense  recall@20  0.00077 -0.00094  0.00272     7388       False        358        368
E@sparse − B@sparse  dense recall@100 -0.00055 -0.00271  0.00181     7388       False        358        368
            PPR − A    all    ndcg@10 -0.00258 -0.00357 -0.00150    11650        True        242        338
            PPR − A    all  recall@20 -0.00573 -0.00779 -0.00356    11650        True        242        338
            PPR − A    all recall@100 -0.01474 -0.01823 -0.01107    11650        True        242        338
            PPR − A sparse    ndcg@10  0.00091  0.00040  0.00152     4718        True         12          1
            PPR − A sparse  recall@20  0.00372  0.00182  0.00563     4718        True         12          1
            PPR − A sparse recall@100  0.01004  0.00741  0.01303     4718        True         12          1
            PPR − A  dense    ndcg@10 -0.00571 -0.00789 -0.00372     7388        True        230        337
            PPR − A  dense  recall@20 -0.01437 -0.01824 -0.01071     7388        True        230        337
            PPR − A  dense recall@100 -0.03523 -0.04170 -0.02896     7388        True        230        337
              E − B    all    ndcg@10 -0.00010 -0.00028  0.00007    11650       False        352        362
              E − B    all  recall@20 -0.00049 -0.00112  0.00009    11650       False        352        362
              E − B    all recall@100 -0.00006 -0.00117  0.00102    11650       False        352        362
              E − B sparse    ndcg@10 -0.00007 -0.00025  0.00007     4718       False          1          3
              E − B sparse  recall@20 -0.00021 -0.00064  0.00000     4718       False          1          3
              E − B sparse recall@100 -0.00032 -0.00088  0.00000     4718       False          1          3
              E − B  dense    ndcg@10 -0.00019 -0.00053  0.00014     7388       False        351        359
              E − B  dense  recall@20 -0.00045 -0.00162  0.00075     7388       False        351        359
              E − B  dense recall@100 -0.00019 -0.00219  0.00172     7388       False        351        359
       B@sparse − B    all    ndcg@10  0.00035 -0.00028  0.00101    11650       False        376        362
       B@sparse − B    all  recall@20  0.00026 -0.00109  0.00176    11650       False        376        362
       B@sparse − B    all recall@100  0.00231  0.00033  0.00422    11650        True        376        362
       B@sparse − B sparse    ndcg@10  0.00060  0.00011  0.00119     4718        True          8          3
       B@sparse − B sparse  recall@20  0.00138  0.00030  0.00256     4718        True          8          3
       B@sparse − B sparse recall@100  0.00390  0.00226  0.00567     4718        True          8          3
       B@sparse − B  dense    ndcg@10  0.00023 -0.00099  0.00144     7388       False        368        359
       B@sparse − B  dense  recall@20  0.00004 -0.00262  0.00270     7388       False        368        359
       B@sparse − B  dense recall@100  0.00262 -0.00082  0.00589     7388       False        368        359

### Trùng top-20 (2.000 người dùng test)
            LightGCN  PPR λ=0  PPR λ=0.1  Popularity
LightGCN       1.000    0.148      0.169       0.191
PPR λ=0        0.148    1.000      0.807       0.053
PPR λ=0.1      0.169    0.807      1.000       0.145
Popularity     0.191    0.053      0.145       1.000