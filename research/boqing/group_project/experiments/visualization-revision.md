# Continuous quality visualization revision

User requested continuous performance rather than a binary pass/fail view.

Primary quality heatmaps now display mean Precision, Recall and F1 on an absolute 0–100% scale. They do not clip or transform values at the 90% targets. Each cell averages five fitted-model seeds (including any one-class fallback cases) with twenty audit draws each. F1 is computed per run and then averaged, not computed from mean Precision and Recall.

The pass-rate charts are retained as an auxiliary view. Their 0/100 values count runs meeting both original targets; they are not quality scores. Generic `quality-heatmap-*.png/pdf` links now point to continuous F1 charts with explicit titles.

Example: N=50,000, prevalence=0.2%, Query-guided, training budget=2,000 has mean Precision 85.40%, Recall 99.00%, F1 91.70%, while zero of the 100 audit runs meet both original 90% targets. A pass count of zero does not imply zero performance.

All metrics describe the final pipeline including audit/fallback. Interpret them together with cost and fallback behavior, not as standalone LR scores. Continuous improvements below the targets remain part of the research results; the original criteria only delimit the separately reported quality-constrained payoff comparison.

The frozen experimental plan, training/routing/audit settings, raw results, measured costs and best-tested-budget selections are unchanged. No experiment was rerun and no API request was made for this revision. The 119,700-row `grid-runs.csv` is byte-identical to the previously verified version.

Raw CSV SHA-256: `0f453264c0b529b7020164c8a2fed7fa6840e2d57c9337e6860636ae105c9832`

Revision recorded at 2026-12-08T17:04:08.023798+00:00.
