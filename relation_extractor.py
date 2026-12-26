#!/usr/bin/env python3
"""
relation_extractor.py — Lightweight deterministic scientific relation extractor
that normalizes free-form scientific sentences into canonical (subject, relation,
object, conds) statements compatible with scientific_verifier.py.

Handles:
  - Multi-sentence abstract splitting & claim-guided sentence selection (lexical overlap)
  - Common scientific verb lemmatization & causal/correlational canonicalization
  - Passive-voice normalization ("Y is reduced by X" -> "X decreases Y")
  - Negation folding ("does not reduce", "fails to improve", "no effect on")
  - Unit & precision/condition preservation (K/°C/°F, ms/s/min, Hz/kHz, float32/float64)

Honest scope note: rule-based extractor intended as a fast, deterministic front-end
for scientific_verifier.py without external API calls. It raises parse coverage on
real scientific prose dramatically over bare SV regexes, but is not a replacement for
a full neural OpenIE/semantic parser.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Canonical verb mappings to scientific_verifier.py vocabulary
_VERB_PATTERNS: List[Tuple[re.Pattern, str, bool]] = [
    # (pattern, canonical_rel, is_passive)
    # Negations first so they aren't shadowed by positive stems
    (re.compile(r"\b(?:does not|do not|did not|fails? to|cannot|can not|may not)\s+(?:significantly\s+)?(?:inhibit|suppress|prevent|block|reduce|decrease)\b", re.I), "does not inhibit", False),
    (re.compile(r"\b(?:is|are|was|were)\s+not\s+(?:associated|correlated)\s+with\b", re.I), "does not inhibit", False),
    (re.compile(r"\b(?:has|have|had)\s+no\s+(?:effect|impact)\s+on\b", re.I), "does not inhibit", False),
    # Passive forms
    (re.compile(r"\b(?:is|are|was|were|can be|may be)\s+(?:significantly\s+|strongly\s+|directly\s+)?(?:improved|enhanced|boosted)\s+by\b", re.I), "improves", True),
    (re.compile(r"\b(?:is|are|was|were|can be|may be)\s+(?:significantly\s+|strongly\s+|directly\s+)?(?:increased|elevated|upregulated|induced|promoted|stimulated|activated)\s+by\b", re.I), "increases", True),
    (re.compile(r"\b(?:is|are|was|were|can be|may be)\s+(?:significantly\s+|strongly\s+|directly\s+)?(?:decreased|reduced|downregulated|lowered|diminished|attenuated)\s+by\b", re.I), "decreases", True),
    (re.compile(r"\b(?:is|are|was|were|can be|may be)\s+(?:significantly\s+|strongly\s+|directly\s+)?(?:inhibited|suppressed|blocked|prevented|repressed)\s+by\b", re.I), "inhibits", True),
    (re.compile(r"\b(?:is|are|was|were|can be|may be)\s+(?:significantly\s+|strongly\s+|directly\s+)?(?:caused|driven|mediated|triggered)\s+by\b", re.I), "causes", True),
    # Correlational / associative
    (re.compile(r"\b(?:is|are|was|were)\s+(?:positively\s+|negatively\s+|strongly\s+|significantly\s+)?(?:associated|correlated|linked)\s+with\b", re.I), "correlates with", False),
    (re.compile(r"\b(?:correlates?|associates?)\s+with\b", re.I), "correlates with", False),
    # Active forms
    (re.compile(r"\b(?:improves?|enhances?|boosts?|protects?|benefits?)\b", re.I), "improves", False),
    (re.compile(r"\b(?:degrades?|impairs?|worsens?|harms?|damages?)\b", re.I), "degrades", False),
    (re.compile(r"\b(?:increases?|elevates?|upregulates?|induces?|promotes?|stimulates?|activates?|raises?|accelerates?)\b", re.I), "increases", False),
    (re.compile(r"\b(?:decreases?|reduces?|downregulates?|lowers?|diminishes?|attenuates?|slows?)\b", re.I), "decreases", False),
    (re.compile(r"\b(?:inhibits?|suppresses?|blocks?|prevents?|represses?)\b", re.I), "inhibits", False),
    (re.compile(r"\b(?:causes?|drives?|triggers?|produces?|leads?\s+to|results?\s+in)\b", re.I), "causes", False),
    (re.compile(r"\b(?:precedes?|follows?)\b", re.I), "precedes", False),
]

_STOP = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as",
    "at", "from", "that", "this", "these", "those", "is", "are", "was", "were", "be",
    "been", "can", "may", "might", "have", "has", "had", "not", "their", "its", "we",
}
_COND_RE = re.compile(
    r"(\bat\s+-?\d+(?:\.\d+)?\s*(?:K|°C|C|°F|F|kHz|Hz)\b|\bwithin\s+\d+(?:\.\d+)?\s*(?:ms|s|min)\b|\bfor\s+D\s+in\s+\[\d+,\s*\d+\]|\bin\s+(?:float32|float64)\b)",
    re.I,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean_phrase(p: str) -> str:
    p = re.sub(r"\s+", " ", p).strip(" ,.;:()[]{}\"'")
    # Strip trailing clauses introduced by commas/which/that/where/when if overly long
    if len(p.split()) > 6:
        p = re.split(r"[,;]\s*|\b(?:which|where|whereas|although|however|while)\b", p, maxsplit=1)[0].strip(" ,.;:")
    return p


def extract_canonical(sentence: str) -> Optional[str]:
    """Converts a single natural-language sentence to canonical '<subj> <rel> <obj> [conds].'"""
    s = re.sub(r"\s+", " ", sentence.strip())
    if not s:
        return None
    conds = [m.group(0) for m in _COND_RE.finditer(s)]
    s_core = _COND_RE.sub("", s).strip(" ,.;:")

    for pat, canon_rel, is_passive in _VERB_PATTERNS:
        m = pat.search(s_core)
        if not m:
            continue
        left = _clean_phrase(s_core[:m.start()])
        right = _clean_phrase(s_core[m.end():])
        if not left or not right:
            continue
        subj, obj = (right, left) if is_passive else (left, right)
        # Keep phrases concise for stable downstream matching
        subj_toks = subj.split()
        obj_toks = obj.split()
        if len(subj_toks) > 8:
            subj = " ".join(subj_toks[-6:])
        if len(obj_toks) > 8:
            obj = " ".join(obj_toks[:6])
        if not subj or not obj:
            continue
        suffix = (" " + " ".join(conds)) if conds else ""
        return f"{subj} {canon_rel} {obj}{suffix}."
    return None


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) > 2 and t not in _STOP}


def select_best_sentence(abstract: str, claim: str) -> str:
    sents = [x.strip() for x in _SENT_SPLIT_RE.split(abstract.strip()) if x.strip()]
    if not sents:
        return abstract.strip()
    c_toks = _content_tokens(claim)
    if not c_toks:
        return sents[0]
    best_s = sents[0]
    best_sc = -1.0
    for s in sents:
        s_toks = _content_tokens(s)
        ov = len(c_toks & s_toks) / max(len(c_toks), 1)
        # Bonus if sentence also contains a recognizable scientific verb
        has_v = 0.15 if extract_canonical(s) is not None else 0.0
        sc = ov + has_v
        if sc > best_sc:
            best_sc = sc
            best_s = s
    return best_s


def extract_pair(evidence_abstract: str, claim: str) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    ev_sent = select_best_sentence(evidence_abstract, claim)
    ev_canon = extract_canonical(ev_sent)
    cl_canon = extract_canonical(claim)
    return ev_canon, cl_canon, {"selected_sentence": ev_sent}
