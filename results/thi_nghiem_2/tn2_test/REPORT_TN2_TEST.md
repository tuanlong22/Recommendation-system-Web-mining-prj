# AspectRec, thí nghiệm 2: TEST 2 · 2026-12-22 04:17
Giao thức đóng băng ở commit ae152fe2d67ceb2a78a5c4306fc5a7bf429deaae · gói dữ liệu 2026-12-22T03:07:15+00:00 · luật v3 · GPU Tesla T4 · PPR torch · tổng 17 phút
Dữ liệu: {"n_learn_rows": 327916, "n_learn_pairs": 327916, "n_users": 42939, "n_items": 87521, "n_target_rows": 7420, "n_new_users_skipped": 0, "n_repeat_pairs_dropped": 0, "n_eval_users": 3206, "pct_sparse_items": 0.8504473212143371, "truth_by_group": {"dense": 3578, "unseen": 2147, "sparse": 1695}, "users_by_group": {"dense": 1998, "sparse": 1231, "unseen": 1319}}

### Bảng test 2
   combo  ndcg@10 all  recall@20 all  recall@100 all  ndcg@10 sparse  recall@100 sparse  hits@10 sparse  median_best_rank sparse  ndcg@10 dense  recall@100 dense
     POP       0.0016         0.0038          0.0199          0.0000             0.0000               0                  24453.0         0.0027            0.0393
LightCCF       0.0087         0.0232          0.0624          0.0000             0.0056               0                   5409.0         0.0165            0.1244
   CAGED       0.0063         0.0173          0.0473          0.0003             0.0032               1                   7937.0         0.0114            0.0933
       A       0.0063         0.0171          0.0472          0.0003             0.0032               1                   7977.0         0.0113            0.0930
       B       0.0073         0.0179          0.0485          0.0008             0.0041               1                   7974.0         0.0128            0.0951
   B-new       0.0077         0.0182          0.0524          0.0011             0.0041               2                   7970.0         0.0132            0.1020
   E-new       0.0066         0.0177          0.0483          0.0008             0.0041               1                   8073.0         0.0117            0.0943
 B-adapt       0.0076         0.0180          0.0507          0.0011             0.0041               2                   7970.0         0.0131            0.0992
     PPR       0.0064         0.0158          0.0429          0.0008             0.0052               2                  11981.0         0.0111            0.0845
   D-new       0.0062         0.0178          0.0478          0.0002             0.0041               1                   8079.0         0.0114            0.0925
   Q-new       0.0063         0.0173          0.0470          0.0003             0.0041               1                   8124.0         0.0114            0.0921
      B*       0.0077         0.0185          0.0535          0.0008             0.0027               2                   8017.0         0.0134            0.1047
  LCCF-B       0.0093         0.0227          0.0637          0.0003             0.0064               1                   5434.0         0.0171            0.1265
  LCCF-D       0.0089         0.0227          0.0632          0.0000             0.0068               0                   5579.0         0.0169            0.1240
  LCCF-Q       0.0089         0.0234          0.0626          0.0000             0.0060               0                   5503.0         0.0169            0.1251
  LCCF-E       0.0091         0.0229          0.0630          0.0002             0.0060               1                   5470.0         0.0168            0.1256

### Bootstrap (1.000 lần, theo người dùng; các cặp đăng ký trước)
          so sánh  group     metric    delta   ci_low  ci_high  n_users  có ý nghĩa  hits@10 x  hits@10 y
        B-new − A    all    ndcg@10  0.00149  0.00058  0.00244     3206        True         79         73
        B-new − A    all  recall@20  0.00113 -0.00063  0.00306     3206       False         79         73
        B-new − A    all recall@100  0.00524  0.00290  0.00817     3206        True         79         73
        B-new − A sparse    ndcg@10  0.00083  0.00000  0.00217     1231       False          2          1
        B-new − A sparse  recall@20  0.00081  0.00000  0.00244     1231       False          2          1
        B-new − A sparse recall@100  0.00081  0.00000  0.00244     1231       False          2          1
        B-new − A  dense    ndcg@10  0.00198  0.00066  0.00341     1998        True         77         72
        B-new − A  dense  recall@20  0.00156 -0.00146  0.00459     1998       False         77         72
        B-new − A  dense recall@100  0.00905  0.00442  0.01357     1998        True         77         72
    E-new − B-new    all    ndcg@10 -0.00110 -0.00181 -0.00045     3206        True         74         79
    E-new − B-new    all  recall@20 -0.00051 -0.00258  0.00151     3206       False         74         79
    E-new − B-new    all recall@100 -0.00415 -0.00665 -0.00191     3206        True         74         79
    E-new − B-new sparse    ndcg@10 -0.00029 -0.00087  0.00000     1231       False          1          2
    E-new − B-new sparse  recall@20 -0.00081 -0.00244  0.00000     1231       False          1          2
    E-new − B-new sparse recall@100  0.00000  0.00000  0.00000     1231       False          1          2
    E-new − B-new  dense    ndcg@10 -0.00149 -0.00270 -0.00042     1998        True         73         77
    E-new − B-new  dense  recall@20  0.00060 -0.00259  0.00383     1998       False         73         77
    E-new − B-new  dense recall@100 -0.00777 -0.01256 -0.00338     1998        True         73         77
        B-new − B    all    ndcg@10  0.00041 -0.00003  0.00090     3206       False         79         77
        B-new − B    all  recall@20  0.00034 -0.00101  0.00180     3206       False         79         77
        B-new − B    all recall@100  0.00390  0.00207  0.00606     3206        True         79         77
        B-new − B sparse    ndcg@10  0.00029  0.00000  0.00087     1231       False          2          1
        B-new − B sparse  recall@20  0.00081  0.00000  0.00244     1231       False          2          1
        B-new − B sparse recall@100  0.00000  0.00000  0.00000     1231       False          2          1
        B-new − B  dense    ndcg@10  0.00044 -0.00028  0.00124     1998       False         77         76
        B-new − B  dense  recall@20 -0.00014 -0.00228  0.00210     1998       False         77         76
        B-new − B  dense recall@100  0.00689  0.00345  0.01036     1998        True         77         76
  B-adapt − B-new    all    ndcg@10 -0.00012 -0.00051  0.00024     3206       False         80         79
  B-adapt − B-new    all  recall@20 -0.00023 -0.00062  0.00000     3206       False         80         79
  B-adapt − B-new    all recall@100 -0.00175 -0.00317 -0.00055     3206        True         80         79
  B-adapt − B-new sparse    ndcg@10  0.00000  0.00000  0.00000     1231       False          2          2
  B-adapt − B-new sparse  recall@20  0.00000  0.00000  0.00000     1231       False          2          2
  B-adapt − B-new sparse recall@100  0.00000  0.00000  0.00000     1231       False          2          2
  B-adapt − B-new  dense    ndcg@10 -0.00010 -0.00081  0.00049     1998       False         78         77
  B-adapt − B-new  dense  recall@20 -0.00042 -0.00108  0.00000     1998       False         78         77
  B-adapt − B-new  dense recall@100 -0.00282 -0.00526 -0.00075     1998        True         78         77
 B-new − LightCCF    all    ndcg@10 -0.00100 -0.00267  0.00064     3206       False         79         87
 B-new − LightCCF    all  recall@20 -0.00495 -0.00867 -0.00143     3206        True         79         87
 B-new − LightCCF    all recall@100 -0.00992 -0.01617 -0.00391     3206        True         79         87
 B-new − LightCCF sparse    ndcg@10  0.00110  0.00000  0.00278     1231       False          2          0
 B-new − LightCCF sparse  recall@20 -0.00027 -0.00244  0.00217     1231       False          2          0
 B-new − LightCCF sparse recall@100 -0.00152 -0.00604  0.00298     1231       False          2          0
 B-new − LightCCF  dense    ndcg@10 -0.00322 -0.00605 -0.00009     1998        True         77         87
 B-new − LightCCF  dense  recall@20 -0.01165 -0.01852 -0.00465     1998        True         77         87
 B-new − LightCCF  dense recall@100 -0.02240 -0.03355 -0.01076     1998        True         77         87
    B-new − CAGED    all    ndcg@10  0.00144  0.00062  0.00237     3206        True         79         72
    B-new − CAGED    all  recall@20  0.00086 -0.00078  0.00272     3206       False         79         72
    B-new − CAGED    all recall@100  0.00513  0.00276  0.00797     3206        True         79         72
    B-new − CAGED sparse    ndcg@10  0.00083  0.00000  0.00217     1231       False          2          1
    B-new − CAGED sparse  recall@20  0.00081  0.00000  0.00244     1231       False          2          1
    B-new − CAGED sparse recall@100  0.00081  0.00000  0.00244     1231       False          2          1
    B-new − CAGED  dense    ndcg@10  0.00188  0.00066  0.00324     1998        True         77         71
    B-new − CAGED  dense  recall@20  0.00114 -0.00176  0.00405     1998       False         77         71
    B-new − CAGED  dense recall@100  0.00876  0.00421  0.01322     1998        True         77         71
LCCF-B − LightCCF    all    ndcg@10  0.00053  0.00018  0.00097     3206        True         94         87
LCCF-B − LightCCF    all  recall@20 -0.00051 -0.00170  0.00068     3206       False         94         87
LCCF-B − LightCCF    all recall@100  0.00130 -0.00020  0.00307     3206       False         94         87
LCCF-B − LightCCF sparse    ndcg@10  0.00031  0.00000  0.00094     1231       False          1          0
LCCF-B − LightCCF sparse  recall@20 -0.00027 -0.00081  0.00000     1231       False          1          0
LCCF-B − LightCCF sparse recall@100  0.00081  0.00000  0.00244     1231       False          1          0
LCCF-B − LightCCF  dense    ndcg@10  0.00064  0.00010  0.00125     1998        True         93         87
LCCF-B − LightCCF  dense  recall@20 -0.00075 -0.00302  0.00147     1998       False         93         87
LCCF-B − LightCCF  dense recall@100  0.00202 -0.00061  0.00497     1998       False         93         87
  LCCF-E − LCCF-B    all    ndcg@10 -0.00018 -0.00049  0.00007     3206       False         92         94
  LCCF-E − LCCF-B    all  recall@20  0.00020 -0.00093  0.00106     3206       False         92         94
  LCCF-E − LCCF-B    all recall@100 -0.00066 -0.00266  0.00127     3206       False         92         94
  LCCF-E − LCCF-B sparse    ndcg@10 -0.00008 -0.00024  0.00000     1231       False          1          1
  LCCF-E − LCCF-B sparse  recall@20  0.00000  0.00000  0.00000     1231       False          1          1
  LCCF-E − LCCF-B sparse recall@100 -0.00043 -0.00114  0.00000     1231       False          1          1
  LCCF-E − LCCF-B  dense    ndcg@10 -0.00027 -0.00092  0.00020     1998       False         91         93
  LCCF-E − LCCF-B  dense  recall@20  0.00073 -0.00100  0.00270     1998       False         91         93
  LCCF-E − LCCF-B  dense recall@100 -0.00087 -0.00387  0.00231     1998       False         91         93
  LCCF-D − LCCF-Q    all    ndcg@10 -0.00003 -0.00062  0.00049     3206       False         92         89
  LCCF-D − LCCF-Q    all  recall@20 -0.00065 -0.00224  0.00089     3206       False         92         89
  LCCF-D − LCCF-Q    all recall@100  0.00064 -0.00164  0.00293     3206       False         92         89
  LCCF-D − LCCF-Q sparse    ndcg@10  0.00000  0.00000  0.00000     1231       False          0          0
  LCCF-D − LCCF-Q sparse  recall@20  0.00000  0.00000  0.00000     1231       False          0          0
  LCCF-D − LCCF-Q sparse recall@100  0.00081  0.00000  0.00244     1231       False          0          0
  LCCF-D − LCCF-Q  dense    ndcg@10  0.00004 -0.00104  0.00096     1998       False         92         89
  LCCF-D − LCCF-Q  dense  recall@20 -0.00111 -0.00400  0.00180     1998       False         92         89
  LCCF-D − LCCF-Q  dense recall@100 -0.00116 -0.00564  0.00331     1998       False         92         89
    D-new − Q-new    all    ndcg@10 -0.00006 -0.00021  0.00007     3206       False         75         75
    D-new − Q-new    all  recall@20  0.00042 -0.00068  0.00161     3206       False         75         75
    D-new − Q-new    all recall@100  0.00082 -0.00083  0.00284     3206       False         75         75
    D-new − Q-new sparse    ndcg@10 -0.00003 -0.00008  0.00000     1231       False          1          1
    D-new − Q-new sparse  recall@20  0.00000  0.00000  0.00000     1231       False          1          1
    D-new − Q-new sparse recall@100  0.00000  0.00000  0.00000     1231       False          1          1
    D-new − Q-new  dense    ndcg@10 -0.00007 -0.00040  0.00022     1998       False         74         74
    D-new − Q-new  dense  recall@20  0.00142 -0.00058  0.00376     1998       False         74         74
    D-new − Q-new  dense recall@100  0.00039 -0.00320  0.00358     1998       False         74         74
           B* − A    all    ndcg@10  0.00147  0.00043  0.00262     3206        True         74         73
           B* − A    all  recall@20  0.00146 -0.00114  0.00424     3206       False         74         73
           B* − A    all recall@100  0.00634  0.00272  0.01042     3206        True         74         73
           B* − A sparse    ndcg@10  0.00049  0.00000  0.00132     1231       False          2          1
           B* − A sparse  recall@20  0.00081  0.00000  0.00244     1231       False          2          1
           B* − A sparse recall@100 -0.00054 -0.00325  0.00217     1231       False          2          1
           B* − A  dense    ndcg@10  0.00216  0.00035  0.00413     1998        True         72         72
           B* − A  dense  recall@20  0.00209 -0.00301  0.00696     1998       False         72         72
           B* − A  dense recall@100  0.01177  0.00425  0.01902     1998        True         72         72
       B* − B-new    all    ndcg@10 -0.00002 -0.00078  0.00076     3206       False         74         79
       B* − B-new    all  recall@20  0.00033 -0.00188  0.00264     3206       False         74         79
       B* − B-new    all recall@100  0.00110 -0.00194  0.00420     3206       False         74         79
       B* − B-new sparse    ndcg@10 -0.00035 -0.00122  0.00018     1231       False          2          2
       B* − B-new sparse  recall@20  0.00000  0.00000  0.00000     1231       False          2          2
       B* − B-new sparse recall@100 -0.00135 -0.00406  0.00054     1231       False          2          2
       B* − B-new  dense    ndcg@10  0.00018 -0.00100  0.00143     1998       False         72         77
       B* − B-new  dense  recall@20  0.00053 -0.00381  0.00481     1998       False         72         77
       B* − B-new  dense recall@100  0.00271 -0.00288  0.00852     1998       False         72         77

### Hiệu của hai hiệu giữa hai backbone (R13)
                            so sánh  group     metric   hiệu 1   hiệu 2    delta   ci_low  ci_high  n_users  có ý nghĩa
  (LCCF-B − LightCCF) − (B-new − A)    all    ndcg@10  0.00053  0.00149 -0.00097 -0.00180 -0.00011     3206        True
  (LCCF-B − LightCCF) − (B-new − A)    all recall@100  0.00130  0.00524 -0.00393 -0.00696 -0.00103     3206        True
  (LCCF-B − LightCCF) − (B-new − A) sparse    ndcg@10  0.00031  0.00083 -0.00052 -0.00126  0.00000     1231       False
  (LCCF-B − LightCCF) − (B-new − A) sparse recall@100  0.00081  0.00081  0.00000  0.00000  0.00000     1231       False
  (LCCF-B − LightCCF) − (B-new − A)  dense    ndcg@10  0.00064  0.00198 -0.00134 -0.00277  0.00013     1998       False
  (LCCF-B − LightCCF) − (B-new − A)  dense recall@100  0.00202  0.00905 -0.00703 -0.01196 -0.00151     1998        True
(LCCF-E − LCCF-B) − (E-new − B-new)    all    ndcg@10 -0.00018 -0.00110  0.00092  0.00029  0.00165     3206        True
(LCCF-E − LCCF-B) − (E-new − B-new)    all recall@100 -0.00066 -0.00415  0.00349  0.00044  0.00658     3206        True
(LCCF-E − LCCF-B) − (E-new − B-new) sparse    ndcg@10 -0.00008 -0.00029  0.00021 -0.00016  0.00087     1231       False
(LCCF-E − LCCF-B) − (E-new − B-new) sparse recall@100 -0.00043  0.00000 -0.00043 -0.00114  0.00000     1231       False
(LCCF-E − LCCF-B) − (E-new − B-new)  dense    ndcg@10 -0.00027 -0.00149  0.00122 -0.00004  0.00247     1998       False
(LCCF-E − LCCF-B) − (E-new − B-new)  dense recall@100 -0.00087 -0.00777  0.00690  0.00172  0.01259     1998        True

Trùng top-20 với Popularity: {"LightGCN": 0.164, "PPR λ=0": 0.084, "PPR λ=0.1": 0.223}
Lời giải thích để chấm: 60