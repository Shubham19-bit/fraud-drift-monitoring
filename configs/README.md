# Experiment configs

One YAML file per experiment (added with the phase that needs it). Conventions:

- All experimental settings live here, never in code.
- A top-level `smoke:` block holds a *small* version of the run. It is deep-merged over the
  base settings with `--smoke` (or `smoke=True` from a notebook) and writes to `results/smoke/`,
  which is gitignored. Always run the smoke config before a full run.
- `seeds:` defaults to `[0, 1, 2, 3, 4]` and can be overridden with `--seed`.
- Each run writes its resolved config to `results/<name>/config.resolved.yaml`.
- Months 6–7 of BAF are test data only; thresholds, calibration and reference windows use
  months 0–5 (train = 0–4, validation = 5).

Example skeleton:

```yaml
name: example
seeds: [0, 1, 2, 3, 4]
grid:
  pi: [0.01, 0.02]
  n: [1000, 5000]
smoke:
  seeds: [0]
  grid:
    pi: [0.02]
    n: [1000]
```
