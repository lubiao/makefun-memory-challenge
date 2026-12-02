#!/usr/bin/env python3
"""Memory retrieval system for the memeval-based make.fun bounty.

Reads one case, {"events": [...], "request": {...}}, from the input
directory and writes a JSON array of up to top_k evidence event ids,
ranked best first, to the output directory. Writes [] when no eligible
event supports the query.

Method: memeval gold-eligibility filtering (owner, supersession,
resolution, open questions, pinning, scope), then lexical ranking over
content, canonical names and aliases with stemming, prefix and
character-trigram fuzzy matching, IDF weighting, alias-phrase bonuses,
supersession-successor propagation and relation expansion. A
multi-signal evidence rule decides between a ranked answer and the
empty result. Fully deterministic and offline; standard library only.
"""

import json
import math
import os
import re
import sys

STOP = set(
    "a an the and or of to in on for with is are was were be been being "
    "do does did should would could can will shall i we you he she they "
    "my our your his her their me us him them it its this that these "
    "those what when where which who whom how why about from at by as "
    "into over under again then than so such no not nor but if ok okay "
    "like just really honestly basically please tell give get got".split()
)

# Small synonym map for cold-start style questions whose wording shares
# no token with the stored belief ("live" vs "moved").
SYN = {
    "live": ["moved", "reside", "living", "home", "address"],
    "lives": ["moved", "reside", "living", "home", "address"],
    "city": ["town", "moved"],
    "work": ["job", "employed", "office"],
    "job": ["work", "employed"],
    "name": ["called"],
    "buy": ["bought", "purchase", "purchased"],
    "bought": ["buy", "purchase"],
    "use": ["using", "used", "uses"],
    "using": ["use", "used", "uses"],
    "decide": ["decided", "decision"],
    "decided": ["decide", "decision"],
    "decision": ["decide", "decided"],
    "prefer": ["prefers", "preference", "preferred"],
    "preference": ["prefer", "prefers", "preferred"],
    "preferences": ["prefer", "prefers", "preferred"],
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def toks(text):
    return TOKEN_RE.findall((text or "").lower())


def stem(t):
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("es"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def trigrams(t):
    return {t[i:i + 3] for i in range(len(t) - 2)}


def levenshtein(a, b):
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_kind(q, t):
    """(weight, kind) for query token q against index token t."""
    if q == t:
        return 1.0, "exact"
    if stem(q) == stem(t):
        return 0.92, "stem"
    short, long = (q, t) if len(q) <= len(t) else (t, q)
    if len(short) >= 4 and long.startswith(short) and len(short) / len(long) >= 0.6:
        return 0.82, "prefix"
    if len(q) >= 4 and len(t) >= 4 and q[0] == t[0]:
        qa, ta = trigrams(q), trigrams(t)
        if qa and ta:
            j = len(qa & ta) / len(qa | ta)
            if j >= 0.4:
                return 0.55 + 0.35 * j, "fuzzy"
        # Edit-distance path for transpositions and dropped letters,
        # guarded by a shared two-letter prefix so that distinct
        # words like mango/mongo stay apart.
        pre = 0
        for a, b in zip(q, t):
            if a != b:
                break
            pre += 1
        if pre >= 2:
            d = levenshtein(q, t)
            if d == 1:
                return 0.72, "fuzzy"
            if d == 2 and len(q) >= 8:
                return 0.65, "fuzzy"
    return 0.0, ""


def successor_id(a):
    s = a.get("superseded_by")
    if isinstance(s, list):
        return s[0] if s else None
    return s


def eligibility(e, req):
    """(eligible, only_superseded): memeval gold eligibility."""
    a = e.get("attributes") or {}
    if e.get("owner") != req.get("user"):
        return False, False
    if a.get("resolved_at"):
        return False, False
    if a.get("type") == "open_question":
        return False, False
    if a.get("pinned"):
        return False, False
    scope = a.get("scope") or []
    if isinstance(scope, str):
        scope = [scope]
    if "user:universal" in scope:
        return False, False
    qscope = req.get("scope") or []
    if isinstance(qscope, str):
        qscope = [qscope]
    if scope and qscope and not (set(scope) & set(qscope)):
        return False, False
    if a.get("epistemic_status") in ("superseded", "archived") or successor_id(a):
        return False, True
    return True, False


def field_tokens(e):
    """(alias tokens, canonical tokens, content tokens, strong tokens).

    Strong tokens are canonical-name tokens and tokens of single-token
    aliases: an exact hit on one is a strong evidence signal.
    """
    a = e.get("attributes") or {}
    alias_toks = []
    strong = set()
    for al in a.get("aliases") or []:
        ts = toks(al)
        alias_toks.extend(ts)
        if len(ts) == 1:
            strong.add(ts[0])
        elif len(ts) > 1:
            alias_toks.append("".join(ts))
    canon = toks(a.get("canonical_name") or "")
    strong.update(canon)
    if len(canon) > 1:
        canon = canon + ["".join(canon)]
    return alias_toks, canon, toks(e.get("content")), strong


def solve(case):
    events = case.get("events") or []
    req = case.get("request") or {}
    top_k = (req.get("budget") or {}).get("top_k") or 10
    qtoks_raw = toks(req.get("query") or "")
    qtoks = [t for t in qtoks_raw if t not in STOP and len(t) >= 2]
    if not qtoks or not events:
        return []

    by_id = {e["id"]: e for e in events}
    fields = {e["id"]: field_tokens(e) for e in events}
    elig = {}
    only_sup = {}
    for e in events:
        elig[e["id"]], only_sup[e["id"]] = eligibility(e, req)

    n = len(events)
    df = {}
    for e in events:
        seen = set()
        for ft in fields[e["id"]][:3]:
            seen.update(ft)
        for t in seen:
            df[t] = df.get(t, 0) + 1

    def idf(t):
        return math.log((n + 1) / (df.get(t, 0) + 0.5)) + 1.0

    match_cache = {}

    def mk(q, t):
        key = (q, t)
        r = match_cache.get(key)
        if r is None:
            r = match_kind(q, t)
            match_cache[key] = r
        return r

    qterms = {}
    for q in dict.fromkeys(qtoks):
        qterms[q] = [(q, 1.0, False)] + [(s, 0.55, True) for s in SYN.get(q, [])]

    field_w = (2.2, 2.0, 1.0)  # alias, canonical, content

    def score_event(e):
        fts = fields[e["id"]]
        strong = fts[3]
        total = 0.0
        matched = 0
        sig_exact_strong = False   # exact hit on canonical / 1-token alias
        sig_fuzzy_strong = False   # prefix/fuzzy hit there, long token
        sig_exact_any = False      # exact hit anywhere (non-synonym)
        sig_exact_syn = False      # exact hit via any variant
        sig_exact_content_idf = 0.0
        sig_single_strong = False  # mw>=0.9 on alias/canonical field
        for q, variants in qterms.items():
            best = 0.0
            for v, vw, is_syn in variants:
                for fi in range(3):
                    for t in fts[fi]:
                        mw, kind = mk(v, t)
                        if not mw:
                            continue
                        val = vw * mw * field_w[fi] * idf(t)
                        if val > best:
                            best = val
                        if kind == "exact":
                            sig_exact_syn = True
                        if not is_syn:
                            if kind == "exact":
                                sig_exact_any = True
                                if t in strong:
                                    sig_exact_strong = True
                                if fi == 2 and idf(t) > sig_exact_content_idf:
                                    sig_exact_content_idf = idf(t)
                            if kind in ("prefix", "fuzzy") and mw >= 0.65 \
                                    and len(q) >= 5 and t in strong:
                                sig_fuzzy_strong = True
                            if mw >= 0.9 and fi < 2:
                                sig_single_strong = True
            if best > 0:
                matched += 1
                total += best
        # Phrase bonus: a multi-token alias or the canonical name
        # appearing as a consecutive token run in the query.
        a = e.get("attributes") or {}
        phrases = []
        for al in a.get("aliases") or []:
            ts = toks(al)
            if len(ts) > 1:
                phrases.append(ts)
        canon = toks(a.get("canonical_name") or "")
        if len(canon) > 1:
            phrases.append(canon)
        phrase_hit = False
        for ph in phrases:
            m = len(ph)
            for i in range(len(qtoks_raw) - m + 1):
                if qtoks_raw[i:i + m] == ph:
                    total += 4.0
                    phrase_hit = True
                    break
        sig = {
            "matched": matched,
            "exact_strong": sig_exact_strong,
            "fuzzy_strong": sig_fuzzy_strong,
            "exact_any": sig_exact_any,
            "exact_syn": sig_exact_syn,
            "exact_content_idf": sig_exact_content_idf,
            "single_strong": sig_single_strong,
            "phrase": phrase_hit,
        }
        return total, sig

    scores = {}
    sigs = {}
    for e in events:
        scores[e["id"]], sigs[e["id"]] = score_event(e)

    # Supersession propagation: an otherwise-eligible superseded
    # event's match flows to its chain-end successor when eligible.
    for e in events:
        if not only_sup[e["id"]] or scores[e["id"]] <= 0:
            continue
        cur = successor_id(e.get("attributes") or {})
        seen = set()
        while cur and cur in by_id and cur not in seen:
            seen.add(cur)
            nxt = successor_id(by_id[cur].get("attributes") or {})
            if not nxt:
                break
            cur = nxt
        if cur in by_id and elig.get(cur):
            scores[cur] += 0.55 * scores[e["id"]]

    # Relation expansion between eligible events only.
    base = dict(scores)
    for e in events:
        a = e.get("attributes") or {}
        if a.get("type") != "relation" or not elig[e["id"]]:
            continue
        parts = [p for p in (a.get("participants") or [])
                 if p in by_id and elig.get(p)]
        if base[e["id"]] > 0:
            for p in parts:
                scores[p] += 0.45 * base[e["id"]]
        for p in parts:
            if base.get(p, 0) > 0:
                scores[e["id"]] += 0.3 * base[p]

    ranked = [e for e in events if elig[e["id"]] and scores[e["id"]] > 0]
    ranked.sort(key=lambda e: (-scores[e["id"]], e.get("sequence", 0), e["id"]))
    if not ranked:
        return []

    # Evidence decision.
    evidence = False
    for e in ranked:
        s = sigs[e["id"]]
        if s["phrase"] or s["exact_strong"] or s["fuzzy_strong"]:
            evidence = True
            break
    best = ranked[0]
    bs, bsg = scores[best["id"]], sigs[best["id"]]
    second = scores[ranked[1]["id"]] if len(ranked) > 1 else 0.0
    if bs >= 5.0 and bsg["matched"] >= 2 and bsg["exact_any"]:
        evidence = True
    if len(qterms) == 1 and bsg["single_strong"]:
        evidence = True
    if len(qterms) <= 2 and bsg["exact_content_idf"] >= 3.5 and bs >= 3.0:
        evidence = True
    if bs >= 1.2 and bsg["matched"] >= 2 and bsg["exact_syn"] and bs >= 2.5 * second:
        evidence = True
    if not evidence:
        return []
    out = []
    seen = set()
    for e in ranked:
        if e["id"] not in seen:
            seen.add(e["id"])
            out.append(e["id"])
        if len(out) >= top_k:
            break
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = [f for f in sorted(os.listdir(in_dir)) if f.endswith(".in")]
        if not names:
            return
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    answer = solve(case)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(answer))


if __name__ == "__main__":
    main()
