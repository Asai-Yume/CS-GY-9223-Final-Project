# Reproducing the report exhibits

Run the paper commands from the directory containing `main.tex`. The Overleaf source ZIP includes every figure and table body. Use XeLaTeX with BibTeX in Overleaf, or run `tectonic main.tex` locally. A configured TeX installation can compile the supplied assets offline.

**Data and caches:** download `cache.zip`, `reports.zip` and `processed-data.zip` from the [shared Google Drive folder](https://drive.google.com/drive/folders/1tMFhyqiP_0nZu6wnHdYNojFjnw4fJwjP?usp=sharing), unzip them at the repository root, then run `python scripts/verify_artifacts.py` (it should report 22 OK).

## Rebuild from experimental results

The cost-study figures use the aggregate CSVs in `data/`. The new film table uses 75 run-level pairs and Python's standard library. Its checker recomputes both arms' costs from their three token counts, checks confusion counts and verifies the stage accounting and quality decisions.

```sh
python -m pip install numpy==2.1.3 pandas==2.2.3 matplotlib==3.9.2 scikit-learn==1.6.1
python scripts/plot_figures.py
python scripts/film_size_table.py
```

To rebuild the other numeric table bodies and regenerate the cost-study figure inputs, extract the published result tables and supply Kai's J7 report. In a repository checkout the report is already at `../reports/J7.md`. Standalone users can place a copy there or pass its location. [Download the result tables](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-result-tables.zip) · [J7 stage report](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/main/reports/J7.md)

```sh
python -m zipfile -e project6-result-tables.zip released
python scripts/prepare_results.py released/group_project/experiments/artifacts --kai-reports released/kai/reports
python scripts/certification_tables.py released/kai/reports ../reports/J7.md
python scripts/plot_figures.py
python scripts/film_size_table.py
tectonic main.tex
```

### Figures

| Figure in the manuscript | Source | Build or restore |
| --- | --- | --- |
| H2 discovery and held-out recall | `data/acquisition.csv` | `python scripts/plot_figures.py` produces `discovery.pdf`. |
| Absolute-quality break-even by subtype | `data/subtype-map.csv` | The same command produces `subtype-map.pdf`. |
| Total-cost break-even by prevalence | `data/payoff-map.csv` | The same command produces `payoff-map.pdf`. |
| Single-look audit size | `data/audit-floor.csv` | The same command produces `audit-floor.pdf`. |
| Historical 1% film budget curve | `data/film-budget.csv` | The same command produces `film-budget.pdf`. |
| Historical prevalence-by-budget heatmap | `data/film-budget-grid.csv` | The same command produces `film-budget-map.pdf`. |
| Oracle noise and certified recall | Original J7 S3 vector figure, included as `figures/oracle-noise.pdf`. J7 §§5–6 document the cell rule and results. | Use the included vector or restore it from the J7 results archive with the command below. |

For the original oracle-noise vector, the following command accepts the stage's `j7-results.zip` in this directory. Its hash is listed in the repository artifact manifest. The vector is already supplied for readers using the manuscript package. [Artifact manifest](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/main/ARTIFACTS.md)

```sh
python - <<'PY'
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
with ZipFile("j7-results.zip") as archive:
    item, = [n for n in archive.namelist() if Path(n).name == "j7_oracle_noise_s3.pdf"]
    vector = archive.read(item)
assert sha256(vector).hexdigest() == "1930aa698b02fce679b25b25bba2264e63a767c7b1f102f1f6dea1bed7d22f12"
Path("figures/oracle-noise.pdf").write_bytes(vector)
PY
```

### Tables

Paths in the middle column are relative to the released cost or certification study. The scripts in the final column take the arguments shown above.

| Table in the manuscript | Primary input | Build |
| --- | --- | --- |
| Workloads and evaluation populations | Protocol and fixed pool definitions in `main.tex` | `tectonic main.tex` |
| Proxy failure predictors | Controlled-grid runs and `H1-held-out.csv` | `prepare_results.py` → `tables/h1.tex` |
| 500,000-row film, reference-label oracle | `H3-scale.csv`, `H3-routing-tar.csv` | `prepare_results.py` → `tables/audit.tex` |
| Main DeepSeek pools | `same-quality-frontier.csv`, `fullscan-human-quality.csv` | `prepare_results.py` → `tables/natural.tex` |
| Film training, routing and audit stages | `method-comparison.csv` | `prepare_results.py` → `tables/film-stages.tex` |
| Accuracy gate and certificate decisions | `j4_decision_accuracy_method.csv`, one-class exclusions as indicated in the caption | `certification_tables.py` → `tables/decision-accuracy.tex` |
| Film at 0.1% with a fixed DeepSeek prompt, three table sizes | `data/film-size-runs.csv` | `film_size_table.py` → `tables/film-size.tex` and `data/film-size-summary.csv` |
| Toxic on the 38,642-comment confirmation set | `toxic-routing-j5-v1/holdout-summary.csv` | `prepare_results.py` → `tables/toxic.tex` |
| Jev, DeepSeek and their cascade | `j2_s5_natural.csv`, `j6_label_quality.csv`, `j6_replay_cells.csv` | `prepare_results.py` → `tables/jev.tex` |
| Labeler quality, false yeses and crossover | Natural precision from J2/J6. Mean ratios at 0.1% from J7 §5e. | `certification_tables.py` → `tables/labeler-quality.tex` |
| Candidate training-example selection | `curation-study-2026-12-08/detailed-summary.csv` | `prepare_results.py` → `tables/curation.tex` |

## Replay decisions row by row

For the new size study, restore the cost study's DBpedia sources, MiniLM vectors, original DeepSeek responses/token receipts, query vectors and 100k reference replay under `research/boqing/group_project/experiments/`. Use the frozen team caches. Run the following commands from the repository root. The code checks all 25 original 100k table hashes, decision counts and token totals against the published stress runs. Phase runtimes are measured again, so the last digits of local cost can vary by machine.

```sh
python -m pip install numpy==2.1.3 pandas==2.2.3 scipy==1.15.2 scikit-learn==1.6.1 pyarrow==19.0.0
python research/boqing/group_project/experiments/workplan/film_size.py --output report/data
python report/scripts/film_size_table.py
```

The cost study's replay code lives under `research/boqing/group_project/experiments/workplan/`. The certification study's separate frozen inputs and embeddings are described in `ARTIFACTS.md`. With its caches installed, `python -m needle.j7` replays the Jev-oracle runs used for the noise analysis. The released run and summary tables suffice for inspecting the published results. Original comments, provider receipts and individual model answers are held in the team caches.
