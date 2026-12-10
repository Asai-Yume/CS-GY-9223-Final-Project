# Training budget1,000 vs2,000：cost与quality A/B

本轮只增加training budget；保持原10个DBpedia film pools、三种samplers、初始100条、batch10、20% exploration、frozen MiniLM、balanced LR C10、gate0.030、DeepSeek non-thinking和原audit。2,000的前1,000个training IDs与原trajectory逐项一致，audit RNG salt也保持1000。原budget1,000结果未重跑或改写。

新增150条trajectories：148个LR fits、2个one-class failures；6,300个新policy replays验证通过。与旧6,300个合并共12,600个unique cells，所有failures保留。新增API calls /spending均0；cache中的labels仍计入各policy的logical cost。

## 两张heatmaps怎么读

横轴是reference positives比例，纵轴是training budget；每个method一个panel，10k与50k分行。Quality颜色是reference precision /recall同时≥90%的observed pass rate，cell另写mean P /R；这是完整pipeline metrics，包含已付费oracle answers和audit corrections，不是standalone LR。每cell为5个models各20个audit draws，不是100个独立queries。

[Quality heatmap · quality-heatmap.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)

API savings颜色和标注按相对Full scan的mean计算；每cell另标mean人民币API cost。斜线与*表示至少一个run未满足reference targets，因此不能仅凭这格的低cost宣布quality-constrained payoff。尚未扣local monetary cost。

[API savings heatmap · api-savings-heatmap.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)

## Budget A/B：所有primary gate comparisons

每个training seed先平均20次audit，再比较两个budgets；Δcost=budget2000−budget1000，负数表示增加training后整体API cost反而更低。下表reference passes必须和cost一起看。没有按最好seed或成功runs筛选。

| N | Positives | Method | 1,000 cost /savings | 2,000 cost /savings | ΔAPI cost | Passes1,000→2,000 | 2,000更便宜seeds /5 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | ¥1.2617 /29.45% | ¥1.3489 /24.58% | ¥+0.0872 | 100→100 | 2/5 |
| 10,000 | 1.00% | NN | ¥1.3187 /26.27% | ¥1.3053 /27.01% | ¥-0.0134 | 100→100 | 3/5 |
| 10,000 | 1.00% | Query-guided | ¥1.2529 /29.94% | ¥1.2281 /31.33% | ¥-0.0248 | 100→100 | 3/5 |
| 50,000 | 1.00% | Random | ¥2.5122 /72.00% | ¥2.5042 /72.09% | ¥-0.0080 | 100→100 | 2/5 |
| 50,000 | 1.00% | NN | ¥2.4182 /73.05% | ¥2.3932 /73.33% | ¥-0.0249 | 100→100 | 4/5 |
| 50,000 | 1.00% | Query-guided | ¥2.8846 /67.85% | ¥2.6404 /70.57% | ¥-0.2442 | 100→100 | 5/5 |
| 10,000 | 0.50% | Random | ¥1.6655 /6.86% | ¥1.6041 /10.30% | ¥-0.0614 | 9→22 | 3/5 |
| 10,000 | 0.50% | NN | ¥1.4824 /17.10% | ¥1.5064 /15.76% | ¥+0.0240 | 21→24 | 0/5 |
| 10,000 | 0.50% | Query-guided | ¥1.4884 /16.76% | ¥1.5063 /15.77% | ¥+0.0178 | 21→22 | 0/5 |
| 50,000 | 0.50% | Random | ¥4.6740 /47.91% | ¥4.2276 /52.88% | ¥-0.4464 | 100→100 | 2/5 |
| 50,000 | 0.50% | NN | ¥3.8924 /56.62% | ¥4.0372 /55.01% | ¥+0.1448 | 100→100 | 3/5 |
| 50,000 | 0.50% | Query-guided | ¥4.2531 /52.60% | ¥3.8625 /56.95% | ¥-0.3905 | 100→100 | 5/5 |
| 10,000 | 0.20% | Random | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.20% | NN | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.20% | Query-guided | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 50,000 | 0.20% | Random | ¥8.6527 /3.57% | ¥7.5731 /15.60% | ¥-1.0796 | 0→0 | 4/5 |
| 50,000 | 0.20% | NN | ¥8.0134 /10.70% | ¥7.5936 /15.38% | ¥-0.4198 | 0→0 | 2/5 |
| 50,000 | 0.20% | Query-guided | ¥6.9878 /22.13% | ¥5.6660 /36.86% | ¥-1.3218 | 0→0 | 5/5 |
| 10,000 | 0.10% | Random | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.10% | NN | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.10% | Query-guided | ¥1.7885 /0.00% | ¥1.7885 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 50,000 | 0.10% | Random | ¥8.9735 /0.00% | ¥8.9571 /0.18% | ¥-0.0164 | 0→0 | 1/5 |
| 50,000 | 0.10% | NN | ¥8.9735 /0.00% | ¥8.9397 /0.38% | ¥-0.0338 | 0→0 | 1/5 |
| 50,000 | 0.10% | Query-guided | ¥8.8172 /1.74% | ¥7.3511 /18.08% | ¥-1.4662 | 0→0 | 5/5 |
| 10,000 | 0.05% | Random | ¥1.7886 /0.00% | ¥1.7886 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.05% | NN | ¥1.7886 /0.00% | ¥1.7886 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 10,000 | 0.05% | Query-guided | ¥1.7886 /0.00% | ¥1.7886 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 50,000 | 0.05% | Random | ¥8.9735 /0.00% | ¥8.9735 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 50,000 | 0.05% | NN | ¥8.9735 /0.00% | ¥8.9735 /0.00% | ¥+0.0000 | 0→0 | 0/5 |
| 50,000 | 0.05% | Query-guided | ¥8.9735 /0.00% | ¥8.9570 /0.18% | ¥-0.0164 | 0→0 | 1/5 |

## 多花training的钱是否被抵消

下表分别列出四个stages的API cost变化；四项相加等于上表ΔAPI cost。所有阶段按unique rows计费，训练过的rows后续不重复收费。Census可由audit读完所有unknown rows造成，remaining fallback为0也可能已支付Full scan。

| N | Positives | Method | Δtraining ¥ | Δrouting ¥ | Δaudit ¥ | Δfallback ¥ | Δtotal ¥ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | +0.178274 | -0.045972 | -0.045066 | +0.000000 | +0.087236 |
| 10,000 | 1.00% | NN | +0.175151 | -0.068872 | -0.119675 | +0.000000 | -0.013396 |
| 10,000 | 1.00% | Query-guided | +0.174409 | -0.102501 | -0.096691 | +0.000000 | -0.024782 |
| 50,000 | 1.00% | Random | +0.179520 | -0.159817 | -0.027729 | +0.000000 | -0.008026 |
| 50,000 | 1.00% | NN | +0.175777 | -0.269075 | +0.068349 | +0.000000 | -0.024949 |
| 50,000 | 1.00% | Query-guided | +0.173092 | -0.477667 | +0.060420 | +0.000000 | -0.244155 |
| 10,000 | 0.50% | Random | +0.178207 | -0.022813 | -0.216829 | +0.000000 | -0.061436 |
| 10,000 | 0.50% | NN | +0.174839 | -0.054812 | -0.096042 | +0.000000 | +0.023985 |
| 10,000 | 0.50% | Query-guided | +0.175184 | -0.086004 | -0.071337 | +0.000000 | +0.017842 |
| 50,000 | 0.50% | Random | +0.179527 | -0.067475 | -0.558436 | +0.000000 | -0.446384 |
| 50,000 | 0.50% | NN | +0.172932 | -0.299205 | +0.271027 | +0.000000 | +0.144753 |
| 50,000 | 0.50% | Query-guided | +0.172295 | -0.567797 | +0.004974 | +0.000000 | -0.390528 |
| 10,000 | 0.20% | Random | +0.178238 | +0.011694 | -0.189932 | +0.000000 | +0.000000 |
| 10,000 | 0.20% | NN | +0.176471 | -0.020837 | +0.166330 | -0.321964 | +0.000000 |
| 10,000 | 0.20% | Query-guided | +0.175028 | -0.111162 | -0.063866 | +0.000000 | +0.000000 |
| 50,000 | 0.20% | Random | +0.179523 | -0.002629 | +0.502442 | -1.758952 | -1.079616 |
| 50,000 | 0.20% | NN | +0.173967 | -0.054132 | +1.219430 | -1.759057 | -0.419792 |
| 50,000 | 0.20% | Query-guided | +0.173543 | -0.571755 | -0.923622 | +0.000000 | -1.321833 |
| 10,000 | 0.10% | Random | +0.178297 | +0.014177 | -0.192475 | +0.000000 | +0.000000 |
| 10,000 | 0.10% | NN | +0.175380 | -0.018317 | +0.164923 | -0.321986 | +0.000000 |
| 10,000 | 0.10% | Query-guided | +0.175110 | -0.095727 | -0.079384 | +0.000000 | +0.000000 |
| 50,000 | 0.10% | Random | +0.179603 | +0.032598 | +1.530406 | -1.758975 | -0.016368 |
| 50,000 | 0.10% | NN | +0.175298 | -0.030686 | +1.580720 | -1.759086 | -0.033754 |
| 50,000 | 0.10% | Query-guided | +0.173032 | -0.469397 | -1.169789 | +0.000000 | -1.466154 |
| 10,000 | 0.05% | Random | +0.178337 | +0.002022 | +0.463610 | -0.643969 | +0.000000 |
| 10,000 | 0.05% | NN | +0.174211 | -0.007735 | +0.477677 | -0.644152 | +0.000000 |
| 10,000 | 0.05% | Query-guided | +0.174921 | -0.087171 | -0.087751 | +0.000000 | +0.000000 |
| 50,000 | 0.05% | Random | +0.179595 | +0.029519 | -0.137111 | -0.072003 | +0.000000 |
| 50,000 | 0.05% | NN | +0.177145 | +0.088215 | +3.252597 | -3.517956 | +0.000000 |
| 50,000 | 0.05% | Query-guided | +0.172819 | -0.217226 | +0.027984 | +0.000000 | -0.016422 |

## Quality与discovery diagnostics

Training positives统计DeepSeek yes labels；pre-audit recall衡量gate初始output相对DeepSeek的recall，没有包含之后audit发现的positives。One-class models不具备proxy scores，pre-audit mean将它们排除并单列count；final quality和cost汇总仍包含它们。

| N | Positives | Method | Budget | Training positives | Pre-audit oracle recall | Final reference P /R | Reference passes | Census | One-class models /5 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | 1000 | 9.0 | 98.48% | 94.83% /99.00% | 100/100 | 0/100 | 0/5 |
| 10,000 | 1.00% | NN | 1000 | 89.4 | 99.05% | 94.62% /99.00% | 100/100 | 0/100 | 0/5 |
| 10,000 | 1.00% | Query-guided | 1000 | 103.0 | 99.05% | 94.78% /99.00% | 100/100 | 0/100 | 0/5 |
| 10,000 | 1.00% | Random | 2000 | 18.4 | 98.29% | 94.87% /98.93% | 100/100 | 0/100 | 0/5 |
| 10,000 | 1.00% | NN | 2000 | 102.6 | 99.05% | 94.72% /99.00% | 100/100 | 0/100 | 0/5 |
| 10,000 | 1.00% | Query-guided | 2000 | 104.2 | 99.24% | 94.70% /99.00% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | Random | 1000 | 10.2 | 99.03% | 97.17% /99.50% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | NN | 1000 | 212.0 | 98.99% | 97.13% /99.42% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | Query-guided | 1000 | 257.0 | 99.22% | 97.14% /99.60% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | Random | 2000 | 22.4 | 99.30% | 96.96% /99.50% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | NN | 2000 | 325.0 | 98.95% | 97.28% /99.57% | 100/100 | 0/100 | 0/5 |
| 50,000 | 1.00% | Query-guided | 2000 | 418.6 | 99.03% | 97.26% /99.60% | 100/100 | 0/100 | 0/5 |
| 10,000 | 0.50% | Random | 1000 | 5.2 | 94.91% | 89.26% /98.00% | 9/100 | 59/100 | 0/5 |
| 10,000 | 0.50% | NN | 1000 | 40.4 | 98.18% | 89.44% /98.00% | 21/100 | 0/100 | 0/5 |
| 10,000 | 0.50% | Query-guided | 1000 | 54.0 | 98.18% | 89.44% /98.00% | 21/100 | 0/100 | 0/5 |
| 10,000 | 0.50% | Random | 2000 | 11.0 | 97.09% | 89.50% /97.94% | 22/100 | 32/100 | 0/5 |
| 10,000 | 0.50% | NN | 2000 | 52.4 | 98.55% | 89.49% /98.00% | 24/100 | 0/100 | 0/5 |
| 10,000 | 0.50% | Query-guided | 2000 | 54.2 | 98.55% | 89.45% /98.00% | 22/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | Random | 1000 | 5.6 | 97.15% | 93.95% /98.95% | 100/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | NN | 1000 | 96.6 | 98.20% | 94.11% /99.30% | 100/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | Query-guided | 1000 | 171.6 | 98.35% | 94.30% /99.60% | 100/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | Random | 2000 | 11.2 | 97.98% | 93.95% /99.18% | 100/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | NN | 2000 | 149.8 | 98.05% | 94.16% /99.36% | 100/100 | 0/100 | 0/5 |
| 50,000 | 0.50% | Query-guided | 2000 | 231.8 | 98.58% | 94.17% /99.60% | 100/100 | 0/100 | 0/5 |
| 10,000 | 0.20% | Random | 1000 | 2.0 | 48.80% | 76.00% /95.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.20% | NN | 1000 | 13.0 | 96.00% | 76.00% /95.00% | 0/100 | 100/100 | 1/5 |
| 10,000 | 0.20% | Query-guided | 1000 | 24.0 | 96.00% | 76.00% /95.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.20% | Random | 2000 | 4.6 | 74.40% | 76.00% /95.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.20% | NN | 2000 | 21.8 | 96.00% | 76.00% /95.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.20% | Query-guided | 2000 | 24.0 | 96.00% | 76.00% /95.00% | 0/100 | 100/100 | 0/5 |
| 50,000 | 0.20% | Random | 1000 | 3.0 | 92.74% | 84.84% /98.79% | 0/100 | 84/100 | 1/5 |
| 50,000 | 0.20% | NN | 1000 | 22.4 | 93.80% | 85.10% /98.82% | 0/100 | 55/100 | 1/5 |
| 50,000 | 0.20% | Query-guided | 1000 | 83.2 | 95.73% | 85.77% /99.00% | 0/100 | 0/100 | 0/5 |
| 50,000 | 0.20% | Random | 2000 | 6.0 | 89.91% | 85.16% /98.89% | 0/100 | 51/100 | 0/5 |
| 50,000 | 0.20% | NN | 2000 | 48.6 | 94.53% | 85.39% /98.93% | 0/100 | 33/100 | 0/5 |
| 50,000 | 0.20% | Query-guided | 2000 | 100.8 | 98.12% | 85.40% /99.00% | 0/100 | 0/100 | 0/5 |
| 10,000 | 0.10% | Random | 1000 | 1.6 | 35.00% | 62.50% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.10% | NN | 1000 | 7.2 | 85.94% | 62.50% /100.00% | 0/100 | 100/100 | 1/5 |
| 10,000 | 0.10% | Query-guided | 1000 | 15.0 | 93.75% | 62.50% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.10% | Random | 2000 | 3.2 | 62.50% | 62.50% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.10% | NN | 2000 | 10.4 | 90.00% | 62.50% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.10% | Query-guided | 2000 | 15.2 | 95.00% | 62.50% /100.00% | 0/100 | 100/100 | 0/5 |
| 50,000 | 0.10% | Random | 1000 | 1.6 | 61.03% | 73.53% /100.00% | 0/100 | 100/100 | 1/5 |
| 50,000 | 0.10% | NN | 1000 | 13.0 | 87.13% | 73.53% /100.00% | 0/100 | 100/100 | 1/5 |
| 50,000 | 0.10% | Query-guided | 1000 | 47.2 | 92.65% | 73.87% /100.00% | 0/100 | 90/100 | 0/5 |
| 50,000 | 0.10% | Random | 2000 | 3.0 | 62.94% | 73.53% /99.96% | 0/100 | 99/100 | 0/5 |
| 50,000 | 0.10% | NN | 2000 | 22.2 | 90.00% | 73.58% /99.98% | 0/100 | 98/100 | 0/5 |
| 50,000 | 0.10% | Query-guided | 2000 | 58.2 | 97.06% | 74.10% /100.00% | 0/100 | 0/100 | 0/5 |
| 10,000 | 0.05% | Random | 1000 | 0.8 | 39.39% | 45.45% /100.00% | 0/100 | 100/100 | 2/5 |
| 10,000 | 0.05% | NN | 1000 | 3.8 | 78.79% | 45.45% /100.00% | 0/100 | 100/100 | 2/5 |
| 10,000 | 0.05% | Query-guided | 1000 | 10.0 | 90.91% | 45.45% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.05% | Random | 2000 | 1.6 | 27.27% | 45.45% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.05% | NN | 2000 | 7.8 | 81.82% | 45.45% /100.00% | 0/100 | 100/100 | 0/5 |
| 10,000 | 0.05% | Query-guided | 2000 | 10.2 | 92.73% | 45.45% /100.00% | 0/100 | 100/100 | 0/5 |
| 50,000 | 0.05% | Random | 1000 | 1.0 | 46.51% | 58.14% /100.00% | 0/100 | 100/100 | 2/5 |
| 50,000 | 0.05% | NN | 1000 | 3.0 | 42.64% | 58.14% /100.00% | 0/100 | 100/100 | 2/5 |
| 50,000 | 0.05% | Query-guided | 1000 | 28.0 | 86.05% | 58.14% /100.00% | 0/100 | 100/100 | 0/5 |
| 50,000 | 0.05% | Random | 2000 | 2.0 | 63.57% | 58.14% /100.00% | 0/100 | 100/100 | 2/5 |
| 50,000 | 0.05% | NN | 2000 | 12.2 | 82.79% | 58.14% /100.00% | 0/100 | 100/100 | 0/5 |
| 50,000 | 0.05% | Query-guided | 2000 | 35.8 | 93.02% | 58.18% /100.00% | 0/100 | 99/100 | 0/5 |

## 本轮观察

- 30个gate A/B pairs中，9个pairs的两个budgets均100/100达标；其中7个在budget2000时mean API cost更低。
- 从未全部达标变为100/100达标的pairs：0；从100/100变为部分或全部失败的pairs：0。这些是本批dependent pools的描述性结果，不是population概率。
- 每个budget共150条trajectories；one-class failures从14减少到2。更多training缓解了找不到positive、无法训练LR的问题，但本轮没有扩大所有runs都满足reference targets的tested region。
- 50k /0.5%的Query-guided：增加training cost ¥0.1723，routing cost变化¥-0.5678，audit变化¥+0.0050，最终total API cost变化¥-0.3905。不能只看training positive yield或routing节约。
- 50k /0.5%的NN：增加training cost ¥0.1729，routing cost变化¥-0.2992，audit变化¥+0.2710，最终total API cost变化¥+0.1448。不能只看training positive yield或routing节约。
- 50k /1.00%，NN：API savings 73.05%→73.33%，reference passes 100→100/100。
- 50k /0.50%，NN：API savings 56.62%→55.01%，reference passes 100→100/100。
- 50k /0.20%，NN：API savings 10.70%→15.38%，reference passes 0→0/100。
- 50k /0.10%，NN：API savings 0.00%→0.38%，reference passes 0→0/100。
- 50k /0.05%，NN：API savings 0.00%→0.00%，reference passes 0→0/100。

## 边界与verification

- Budget2000使用相同raw LR score threshold0.030；更多training会改变score distribution，但本轮没有重新tune threshold或做probability calibration。这回答固定execution policy下增加training的效果，不是为两个budgets分别优化后的最好结果。
- Full scan自身的reference quality随prevalence下降而下降，保持原baseline：50k在1% /0.5% /0.2% /0.1% /0.05%的precision分别96.51% /93.26% /84.62% /73.53% /58.14%。更好的training不自动纠正DeepSeek与reference的disagreement；oracle-relative audit也不提供该保证。
- Training /routing /audit /fallback计费全部按raw response usage重建；没有新provider request，也没有把12,600个logical costs累加成实际支出。当前currency估值沿用历史中国区pricing，不是invoice或新报价。
- Local sampler /fit /audit timings保存在全部CSV；Query-guided scoring单列每query一次。Vectors复用，但deployment embeddings不免费。未测完整cold setup或hardware monetary bill，cost结论仍是API-only；budget1000 timings来自旧run，不作跨次runtime speedup推断。
- Direct proxy score0.5 +同audit也完整保存在CSV，和gate使用相同training IDs /scores。Heatmaps只展示primary gate；original-five与20 repeated audits分开，所有failures和one-class runs保留。
- Verification：150个training prefix一致；150个unqueried-label perturbation检查；6,300个新runs逐row masks /audit bounds /outputs /metrics /costs复算；全部old results、inputs、embeddings和50,475条real responses的frozen hashes不变。
- 同一pool的多budgets、prevalences和sizes高度相关；只有两个budget值，不插值最优budget，不声称跨dataset成立。当前default配置保留，任何后续budget选择需要明确适用setting。

## 文件

- [Frozen A/B plan](../training-budget-ab-plan.md)
- Frozen hashes（本地底稿）
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
- [All summary groups · budget-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
- [All12,600 policy cells · budget-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
- [Paired A/B table · paired-budget-comparison.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
- [Quality PDF · quality-heatmap.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
- [API savings PDF · api-savings-heatmap.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)
