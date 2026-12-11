# Shared artifacts

These files are **not** in git. They are needed to rerun the stages without paid calls. Kai uploads the five archives to the shared NYU Google Drive folder; each table row records the archive that holds the file. Run `python scripts/verify_artifacts.py` after unpacking; it checks every artifact path against the recorded byte size and SHA-256.

Archive layout: each archive stores its files at the archive root, so unpack them into the directory named below (or at the repo root and keep the paths shown).

| artifact | bytes | SHA-256 | rows | stage | command that made it | archive |
|---|---:|---|---:|---|---|---|
| `cache/labels/jev.parquet` | 23535913 | `f75579a46994bb9167cee6c99b3fea397a8fa205c16866eb244a2be0e9cde854` | 1431463 | J1/J2 | `python -m needle.fill_jev`; `python -m needle.full_pass` | `labels.zip` |
| `cache/labels/deepseek.parquet` | 8292523 | `28bee0e55b38b70feb847959879a01b72f9e3d9b1852e88dc9d91f16791b16f1` | 509971 | J5/J6 | `python -m needle.fill_llm` (full pass, prompt v1) | `labels.zip` |
| `cache/labels/deepseek_prompt_b_exact.parquet` | 52117 | `6e8c23efdaf61aea9be53f9816310f0e1d32d27debb82af45b933b699b68877b` | 2250 | J6 | `python -m needle.fill_llm --prompt-version B` | `labels.zip` |
| `cache/embeddings/dbpedia.npy` | 230400128 | `baac6e495eadd83b6a120ebdfebfd3b64a57d319e690f914c22bf8f9fd392296` | 150000 | J3 | `python -m needle.embed --dataset all` | `embeddings.zip` |
| `cache/embeddings/dbpedia_row_ids.npy` | 8400128 | `5f24b9f49d6402997a0f772d26cf57e162a307105282bfe170f09292547d8041` | 150000 | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/dbpedia_meta.json` | 853 | `a3f942910e0c32c240e6505a865b0a8f4cafea1c5fa42be46d029261609c46df` | — | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/dbpedia_all.npy` | 967680128 | `9e670a4c41dc4ac139f26770dffc074001317340fe50cd4f5c4ec4be0b4618e4` | 630000 | J5 | `python -m needle.embed --dataset dbpedia_all` | `embeddings.zip` |
| `cache/embeddings/dbpedia_all_row_ids.npy` | 10870803 | `3596e439585d058a294dd2694b135d352cd4c7863f174fa4cdb05830534b05b2` | 630000 | J5 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/dbpedia_all_meta.json` | 633 | `988f579ffa4e024baa6b72ac14f9f2bb6b908f0ad119c495d58f3dd7884204b5` | — | J5 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/jigsaw.npy` | 245101184 | `c25226f3c81c61d63508f1781df188aaa1eaeae3e2bc0d773201832aed616d4d` | 159571 | J3 | `python -m needle.embed --dataset all` | `embeddings.zip` |
| `cache/embeddings/jigsaw_row_ids.npy` | 14680660 | `2185092f789f2bd62376dba91e335195c7c69e21fb1cc7e06500f6a8094fa265` | 159571 | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/jigsaw_meta.json` | 853 | `81019b08041199c5e439e3d9491f42386a7109ef332a61e4159d93d400f42d49` | — | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/toxic.npy` | 76800128 | `931ed1db02068f602c87df2017ceccb95d3c9a65eb6008626275eac1f178ef07` | 50000 | J3 | `python -m needle.embed --dataset all` | `embeddings.zip` |
| `cache/embeddings/toxic_row_ids.npy` | 2200128 | `40d17ed25278a89a87f7eb24516842036fd64b90fc8cdb3cc3c60f8442ae7654` | 50000 | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/toxic_meta.json` | 847 | `94714263c9a0f53bd3dd6182fecd66ce59f628f2d31683a86f92d417aff79952` | — | J3 | generated with `needle.embed` | `embeddings.zip` |
| `cache/embeddings/filter_texts.npy` | 15488 | `340f67f2bb1d77a72cea5aff0081544fb55227a5f786ee8561a56fb6a9fb4a0e` | 10 | J4 | `python -m needle.embed_filters` | `embeddings.zip` |
| `cache/embeddings/filter_texts_ids.npy` | 928 | `f782dca651bbc0f8fac2866af2be4c8ced3ce4f325017ee90cf94d1d84d950d6` | 10 | J4 | generated with `needle.embed_filters` | `embeddings.zip` |
| `cache/embeddings/filter_texts_meta.json` | 1376 | `6b577e36ee14d5114efedb5fce43377e159fda73b252cb50cceb84bb8c3adb5c` | — | J4 | generated with `needle.embed_filters` | `embeddings.zip` |
| `data/processed/toxic.parquet` | 7305674 | `cdbaee6dc69c1790a6802c40ba4ef5163278ef991fc6455459cd0d9d37a0f26f` | 50000 | J1 | `python -m needle.data --dataset all` | `processed-data.zip` |
| `data/processed/jigsaw.parquet` | 27836793 | `9ae7d080473ac99a735ddf7f54c5e3e37fcb18530764740fc27616a63f58f7bb` | 159571 | J1 | `python -m needle.data --dataset all` | `processed-data.zip` |
| `data/processed/dbpedia.parquet` | 18788941 | `ccd119d3d71acbe59fee990c50a94c11e70f9c9cb510b143c1381ad175356bff` | 150000 | J1/J3 | `python -m needle.data --dataset all` | `processed-data.zip` |
| `data/processed/dbpedia_all.parquet` | 77052281 | `f91e9995661649a89605ff5a65d68919f8246e4e346b506e076f84258336d8bb` | 630000 | J5 | `python -m needle.data --dataset dbpedia_all` | `processed-data.zip` |

## Result and figure archives

These archives are not inputs to the unit tests; they are the paper's generated tables and figures. Unpack `results.zip` into `reports/` and `figures.zip` into `reports/figures/`.

| archive | bytes | SHA-256 | what it holds |
|---|---:|---|---|
| `labels.zip` | 31885794 | `26eb1c7d57ea57b5bb940b93939508ebd0bdce8b6498910872e84516293bd9c2` | Jev, DeepSeek and prompt-B label caches |
| `embeddings.zip` | 1556396640 | `636630ddc8495c489ec2b4f38551f42a5ebc5fc0a0faa200031bee293094fbbd` | all pool embeddings, row-id indexes and filter-text vectors |
| `processed-data.zip` | 131004132 | `d27f45d9e6a042c8f9f1808fc0f1148a0c4f272516648daea6827380280bf2e0` | normalized toxic, jigsaw, dbpedia and dbpedia_all parquet |
| `results.zip` | 6131303 | `fdb35c0ebf47ba75c0a3342346ca57794fca085e8abd105a049a43a656df681b` | ignored CSV/JSON/parquet result tables under `reports/` |
| `figures.zip` | 1751702 | `a8a7a7da220b5576b7760a278f1598fe8715f80b6ec3ebe63c3de66b55568297` | PDF/PNG figures under `reports/figures/` |

## Project 6 research publication

The [research release](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/tag/boqing-research-2026-12-11) includes [Boqing's research](reports/B1.md) and [Kai's supplied reports](research/kai/README.md). The [complete collection](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip) is 45,133,038 bytes. Its SHA-256 is 03d0bacc035937c3f4e5d6172ee5a6f27902b7419cb47e3b3c37cb014f9e26ef. The [file index](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/file-index.csv) identifies every study file by owner, path, type, CSV row count, bytes and checksum. [Asset checksums](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/SHA256SUMS.txt) accompany the downloads.

## J7 replay results

| archive | bytes | SHA-256 | what it holds |
|---|---:|---|---|
| `j7-results.zip` | 298754 | `59e8f3b33cc8f0639cac1683c48f39f964607323157fc59f5df8c85a525996d8` | J7 CSVs (`j7_replay_cells`, `j7_noise`, `j7_cert_bins`, `j7_cert_split`, `j7_spearman`, `j7_crossings`, `j7_head_to_head`, `j7_mechanism`, `j7_chung`, `j7_numbers`) and the four `j7_oracle_noise_*` files |

## Merged report and matched table-size results

The manuscript directory includes the new run-level and summary CSVs for the 0.1% DBpedia film size comparison and the inputs for all paper figures and tables. The report release contains the PDF and editable LaTeX source. Individual rows, oracle responses and embeddings are kept in the team caches. [Report and source](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/tag/project-6-report-v4.1) · [Experiment record](reports/B2.md) · [Reproduction guide](report/REPRODUCE.md)
