# Kai's J-stage reports and figures

The archive provided by Kai contains G1, J1–J6 and R1. All eight report texts match the versions already in the team repository after newline normalization. The release includes 14 original figure files (7 plots in both PNG and PDF), 59 result CSVs and 24 study metadata JSONs. Six Parquet tables contain one row per experimental run or checkpoint. The release supplies equivalent CSVs with the same row counts and column names.

[Download Kai's reports, figures and result tables](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/kai-research-results.zip) · [Jev and DeepSeek paired comparison](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/kai-j6-label-quality.csv) · [Jev on the natural tables](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/kai-j2-natural.csv) · [Original team reports](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/tree/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports)

## J6 S3 duplicate keys

The supplied run-level table confirms 42 extra rows among 11,942 S3 rows, leaving 11,900 distinct experiment keys. They occur in three settings. The 200-label one-class path writes S3 rows with a 1,000-label budget, followed by the actual 1,000-label run for the same key. The original published J6 aggregates are preserved for provenance. A per-run S3 analysis should use one 1,000-label row per key. There were no duplicate keys for the other methods in this table, including S5 and S5b. Boqing's independent comparisons use a separate dataset and execution path.

| Dataset | Filter | Prevalence | Rows in table | Extra S3 entries |
| --- | --- | ---: | ---: | ---: |
| dbpedia | dbpedia.film | 0.10% | 100,000 | 21 |
| jigsaw | jigsaw.threat | 0.10% | 100,000 | 14 |
| jigsaw | jigsaw.threat | 0.25% | 100,000 | 7 |

The [source implementation](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/src/needle/j6.py) writes the 200-label iteration before the 1,000-label iteration. The offline archive omits individual error examples, row selections and raw provider probes. Kai and Boqing's reported costs retain their respective experiment definitions.
