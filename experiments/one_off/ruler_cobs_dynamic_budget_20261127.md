# RULER 32K offline COBS budget replay

Run from the AdaBlock checkout. The input root must mirror the original paths in
`results/ruler_cobs_coverage95_20261125/per_question.csv`. Include the original
manifest, protocol.py, analyze_coverage.py, 650 indexed NPZ files, and archived
Full audit JSONs used by analyze_coverage.py. Mount or copy these data separately
from Git. GPU026 staging is `/root/autodl-tmp/adablock_ruler32k_inputs_20261127`.

```bash
PY=/root/miniconda3/bin/python
SCRIPT=experiments/one_off/ruler_cobs_dynamic_budget_20261127.py
INPUTS=/root/autodl-tmp/adablock_ruler32k_inputs_20261127
$PY "$SCRIPT" check --inputs "$INPUTS"
$PY "$SCRIPT" extract --inputs "$INPUTS" --device cuda:0 --smoke
$PY "$SCRIPT" all --inputs "$INPUTS" --device cuda:0
```

Use `extract` and `report` separately to regenerate tables without reading raw NPZs
again. The default output directory is `results/ruler_cobs_dynamic_budget_20261127`.
NumPy and Matplotlib are required. CUDA extraction also uses PyTorch. CPU
extraction implements the same ordering and calculations.

- Each scene uses one Full decode step, layer and KV head, with complete history
  only. Score ties prefer lower block ID. All A(k) values use the COBS order.
  The visible tail is always kept. The task table gives historical coverage and,
  separately, full coverage computed as tail + (1 − tail) × historical coverage.
- Deciles have equal scene counts (within one scene), with bucket 1 lowest.
  Exact P(32) ties are split in index order. Within-layer/head pooled deciles pool
  equal ranks formed independently within each layer/head. An additional oracle
  takes the 32 highest true shares outside the COBS top 32. The difference from
  the observed 32-to-64 gain quantifies the extra mass recoverable with the same
  additional read count if those extra blocks were ranked perfectly.
- Each fold uses 12 tasks for all calibration, including the dynamic center and
  beta. Thresholds select the nearest achievable calibration mean reads, with
  lower reads breaking ties. Beta maximizes calibration mean true coverage after
  this alignment, with the smaller beta breaking numerical ties within 1e-12.
  Cumulative fallback rates measure P(64) below the target. The plot sweeps
  prespecified calibration read targets and plots observed held-out reads.
  The interpolation table linearly interpolates between adjacent curve points
  bracketing 32 actual reads. Those estimates are descriptive and are distinct
  from the frozen 32-target runs.
- Means weight each question equally. Coverage P5 is the nearest-rank scene
  quantile. The paired 95% intervals use 10,000 question bootstrap draws
  stratified by task, conditional on the frozen calibrations and this task set.
  `gain_from_64 - loss_from_16` equals each rule's coverage difference from top-32.
