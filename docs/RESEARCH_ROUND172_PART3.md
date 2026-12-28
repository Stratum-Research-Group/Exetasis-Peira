# Research Round 172 Part 3 — `auth_rev`-Bound Compact FP32 Cache Invalidation (`#4`)

**Review commit addressed:** `8a2a066` (Critical item #4 — invalidate compact caches on authorization revision change)
**Base commit:** `5afa19700b33333acb08ec83794de55e0e050d99`
**Worker:** `round172_worker.py` (unchanged)

## Results — `research_round172_part3.py` (`runs_v3/research_round172_part3/results.json`)
- `AuthBoundCompactCache` keys the compact FP32 matrix strictly by `(ckpt_version, auth_rev)` inside a SQLite `BEGIN` snapshot.
- `rebuilds=2`, `hits=2`, `pre_revoke_top1=[2]`, `post_revoke_top1=[0]`, `auth_revs=[1, 1, 2, 2]` (`all_ok=True`).
