# Revision notes — synthetic-data evaluation

The original submission PDFs are preserved. The current revised manuscript reports actual simulation experiments. The prior conceptual HTML is retained as Trustworthy_AI_Banking_Conceptual_Backup.html.

## Completed changes

- Added four vector graphs (recall, false-positive rate, average precision, second-stage workload), with mean/sample-SD error bars and separate fraud-prevalence panels. The current manuscript is 11 pages; numerical experiment results are unchanged.

- Updated abstract, introduction, evaluation, discussion, and conclusion to distinguish measured synthetic evidence from real-bank and mapping validation.
- Retained clearer taxonomy, calibrated IAM guidance, qualified technical recommendations, and selected NIST outcome associations.
- Added explicit generator equations, model/threshold settings, delayed-label adaptation, five seeds at two prevalences, monitoring comparison, timing microbenchmarks, and anchored SHA-256 integrity checks.
- Reported negative findings: cascade gating reduced full-model calls but increased scoring cost; adaptation reduced shifted false positives with lower recall/AP; PSI and KS detected benign shifts but missed mimicry degradation.
- Author metadata and the selected venue's official template still require application.

## Reproducibility artifacts

The synthetic_validation folder contains run.cjs (no external dependencies), README.md (full methods and limitations), results.json (all 90 evaluations), results.csv (mean/SD summaries), data_*.jsonl (complete seed-11 streams at 1% fraud), and verification.json (deterministic rerun check). Timing varies with system load. Other streams regenerate from the code.

## Remaining evidence boundaries

The Gaussian score proxies were not fitted or validated against real banking records. These experiments test selected transaction controls and log integrity, not the entire framework. No real-world improvement, uniform benefit, demographic fairness, SHAP stability, SMOTE benefit, LLM protection, or compliance is established. The account-takeover walkthrough remains hypothetical and separate from the experiment.

Independent mapping reliability/usefulness, realistic datasets, broader generators/models, deployment overhead, a full CPG/SOC crosswalk, and a documented systematic search remain outstanding. This is a working manuscript requiring author review and venue formatting before submission.

## Visualization redesign

Figures 2�5 now use four complementary chart types: dot-and-whisker recall, paired-seed recall/FPR scatterplot, mean/SD average-precision heatmap, and stacked workload shares. Coincident static/cascade outcomes share a series where appropriate. Data and numerical results are unchanged.
