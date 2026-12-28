# Research Round 167 Part 2 — Durable Intent Recovery (`#3`) & Empirical Margin-Quantile Calibration (`#7`)

**Review commit addressed:** `adec0fc` (Critical item #3, High item #7)
**Base commit:** `e88e356fe857b2790a10af66933fdc769a222502`
**Worker:** `round167_worker.py` (unchanged)

## Results — `research_round167_part2.py` (`runs_v3/research_round167_part2/results.json`)
- **#3 Durable intent recovery alone:** `op1` (`fid=0, rev=1, 0.30`) persisted then child hard-exited (`rc=73`) before drain; `op2` (`fid=0, rev=2, 0.60`) appended; fresh restart given **only** the store DB path drained twice (`d1=2, d2=0`), yielding `seq_revs=[1, 2]`, `seq_vals=[0.3, 0.6]`, `pending_left=0`, exact replay parity.
- **#7 Empirical margin-quantile calibration (`D[:6000]` MiniLM, `sigma=1.2`):** `n_positive_cal_active_margins=0` → calibrated `c=0.0`; held-out `active_recall=1.0`, `dormant_recall=1.0`, `active_loss=0.0` (within 1% budget).
