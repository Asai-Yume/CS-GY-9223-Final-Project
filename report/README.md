# When Do Proxy Models Pay Off?

Kai Kang and Boqing Xin · CS-GY 9223 Data Engineering · NYU Tandon · December 2026

The merged report combines the cost and certification studies. Its GitHub package contains the manuscript, figures, table bodies and the paired 0.1% film size experiment. [Repository](https://github.com/Asai-Yume/CS-GY-9223-Final-Project) · [Per-exhibit reproduction guide](REPRODUCE.md)

## Compile the report

Import the source ZIP into Overleaf, set **main.tex** as the main document and choose **XeLaTeX** with BibTeX. The manuscript follows the supplied ACM **sigconf** proceedings template. The **nonacm** option identifies it as a course report. The project uses the standard **acmart** class and **ACM-Reference-Format** bibliography style supplied by TeX Live. All figure PDFs and table inputs are included. To compile locally with Tectonic (XeTeX), run the following command in this directory.

~~~sh
tectonic main.tex
~~~

The results include both authors’ studies, the original J7 vector figure and a paired comparison of 10,000, 50,000 and 100,000 rows with the same film predicate and DeepSeek prompt. The figure and table guide gives the source, command and artifact requirements for every exhibit. [Reproduction commands](REPRODUCE.md)

The report ships with the 75 paired size replays and their three-row summary. Each replay accounts for distinct labeled rows, cache hits, cache misses, output tokens and local compute. The full row-level inputs and model caches are managed separately by the team. [Paired runs](data/film-size-runs.csv) · [Size summary](data/film-size-summary.csv)
