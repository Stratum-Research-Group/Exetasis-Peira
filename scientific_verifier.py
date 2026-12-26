#!/usr/bin/env python3
"""
scientific_verifier.py — Consolidated, permanent cumulative scientific claim verifier
combining capabilities validated across Exetasis Peira Rounds 23-29:
  - Subject/object identity & directional argument ordering (active & passive voice)
  - Synonym canonicalization & negation/antonym detection
  - Logical condition tracking (if/when/unless)
  - Unit conversion (temperature K/°C/°F, time ms/s/min, frequency Hz/kHz)
  - Numerical interval containment, disjointness, and partial overlap
  - Unsupported causal-jump abstention (correlates with -> causes)
  - Four-way output: supported | contradicted | different_context | insufficient
  - Explicit human-readable decision explanation string
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

_SYN_REL = {
    "enhances": "improves",
    "boosts": "improves",
    "elevates": "increases",
    "reduces": "decreases",
    "suppresses": "inhibits",
    "is associated with": "correlates with",
}
_STEM_PASS = {
    "improved": "improves",
    "enhanced": "improves",
    "increased": "increases",
    "decreased": "decreases",
    "inhibited": "inhibits",
    "reduced": "decreases",
}
_ANTONYMS = {
    "increases": "decreases",
    "decreases": "increases",
    "inhibits": "does not inhibit",
    "does not inhibit": "inhibits",
    "improves": "degrades",
    "degrades": "improves",
}
_PASS_RE = re.compile(
    r"^(.+?)\s+is\s+(improved|increased|decreased|inhibited|enhanced|reduced)\s+by\s+(.+?)\.?$",
    re.I,
)
_ACT_RE = re.compile(
    r"^(.+?)\s+(does not inhibit|is associated with|correlates with|improves|enhances|boosts|increases|elevates|decreases|reduces|degrades|inhibits|suppresses|causes|precedes)\s+(.+?)\.?$",
    re.I,
)
_LOG_RE = re.compile(r"^(if\s+[^,]+|when\s+[^,]+|unless\s+[^,]+),\s*", re.I)
_TEMP_RE = re.compile(r"\bat\s+(-?\d+(?:\.\d+)?)\s*(K|°C|C|°F|F)\b", re.I)
_TIME_RE = re.compile(r"\bwithin\s+(\d+(?:\.\d+)?)\s*(ms|s|min)\b", re.I)
_FREQ_RE = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*(kHz|Hz)\b", re.I)
_INTV_RE = re.compile(r"\bfor\s+D\s+in\s+\[(\d+),\s*(\d+)\]", re.I)
_PREC_RE = re.compile(r"\bin\s+(float32|float64)\b", re.I)


def to_kelvin(val: float, unit: str) -> float:
    u = unit.lower().strip()
    if u == "k":
        return val
    if u in ("c", "°c"):
        return val + 273.15
    if u in ("f", "°f"):
        return (val - 32.0) * 5.0 / 9.0 + 273.15
    raise ValueError(f"Unsupported temperature unit: {unit}")


def to_seconds(val: float, unit: str) -> float:
    u = unit.lower().strip()
    if u == "s":
        return val
    if u == "ms":
        return val * 1e-3
    if u == "min":
        return val * 60.0
    raise ValueError(f"Unsupported time unit: {unit}")


def to_hz(val: float, unit: str) -> float:
    u = unit.lower().strip()
    return val * 1000.0 if u == "khz" else val


def parse_statement(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip().rstrip(".")
    conds: Dict[str, Any] = {}
    for m in _TEMP_RE.finditer(s):
        conds["temp"] = round(to_kelvin(float(m.group(1)), m.group(2)), 2)
    for m in _TIME_RE.finditer(s):
        conds["time"] = round(to_seconds(float(m.group(1)), m.group(2)), 4)
    for m in _FREQ_RE.finditer(s):
        conds["freq"] = round(to_hz(float(m.group(1)), m.group(2)), 2)
    for m in _INTV_RE.finditer(s):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo > hi:
            return None
        conds["interval"] = (lo, hi)
    for m in _PREC_RE.finditer(s):
        conds["prec"] = m.group(1).lower()

    core = _TEMP_RE.sub("", s)
    core = _TIME_RE.sub("", core)
    core = _FREQ_RE.sub("", core)
    core = _INTV_RE.sub("", core)
    core = _PREC_RE.sub("", core)
    core = re.sub(r"\s+", " ", core).strip(" ,")

    lm = _LOG_RE.match(core)
    log_cond = lm.group(1).lower().strip() if lm else ""
    core = _LOG_RE.sub("", core).strip(" ,")

    mp = _PASS_RE.match(core)
    if mp:
        return {
            "s": mp.group(3).strip().lower(),
            "r": _STEM_PASS.get(mp.group(2).lower(), mp.group(2).lower()),
            "o": mp.group(1).strip().lower(),
            "log_cond": log_cond,
            "conds": conds,
        }
    ma = _ACT_RE.match(core)
    if ma:
        rel = ma.group(2).lower()
        return {
            "s": ma.group(1).strip().lower(),
            "r": _SYN_REL.get(rel, rel),
            "o": ma.group(3).strip().lower(),
            "log_cond": log_cond,
            "conds": conds,
        }
    return None


def verify(evidence: str, claim: str) -> Tuple[str, str]:
    """Returns (label, explanation) where label in {supported, contradicted, different_context, insufficient}."""
    pe, pc = parse_statement(evidence), parse_statement(claim)
    if pe is None or pc is None:
        return "insufficient", "unparsed_or_invalid_statement"
    if pe["s"] != pc["s"] or pe["o"] != pc["o"]:
        return "insufficient", "entity_or_direction_mismatch"
    if pe["r"] == "correlates with" and pc["r"] == "causes":
        return "insufficient", "unsupported_causal_jump"
    if pe["log_cond"] != pc["log_cond"]:
        return "insufficient", "logical_condition_mismatch"

    ce, cc = pe["conds"], pc["conds"]
    if ce or cc:
        if set(ce.keys()) != set(cc.keys()):
            return "insufficient", "missing_or_extra_condition_dimension"
        for k in ce:
            if k == "interval":
                lo_e, hi_e = ce[k]
                lo_c, hi_c = cc[k]
                if hi_e < lo_c or hi_c < lo_e:
                    return "different_context", "disjoint_intervals"
                if not (lo_c >= lo_e and hi_c <= hi_e):
                    return "insufficient", "partial_interval_overlap"
            elif k in ("temp", "time", "freq"):
                if abs(ce[k] - cc[k]) >= 0.05:
                    return "different_context", f"{k}_mismatch"
            elif ce[k] != cc[k]:
                return "different_context", f"{k}_mismatch"

    if pe["r"] == _ANTONYMS.get(pc["r"]):
        return "contradicted", "antonym_relation_same_conditions"
    if pe["r"] == pc["r"]:
        return "supported", "exact_relation_and_compatible_conditions"
    return "insufficient", "relation_mismatch"
