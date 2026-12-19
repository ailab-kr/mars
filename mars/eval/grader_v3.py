"""Grader v3 (12-13, diag_ladder_plan.md §1): objective grading for TYPED single-value answers only.
  scope(gold)  -> "typed_num" (gold core has a digit: number / amount / date / time / code, <= 20 chars, <= 3 words) |
                  "typed_name" (short term / name) | "free" (out of scope: use v2 + judge, not for ladder verdicts)
  grade(q, gold, ans) -> dict(pass_, diag, scope): v2.2 decision, then the v3 rule on typed_num:
     HEDGE  the answer gives two or more distinct quantities of the gold's kind, or a range ("5~10", "3일에서 7일") where the gold
            has one value -> wrong (diag "hedge").
  diag labels: correct | hedge | wrong | refuse (no value, refusal words) | empty
Deterministic; no model calls. Imports grader_v2, edits nothing."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import re
import grader_v2 as GV

REFUSE = re.compile(r"(알 수 없|없습니다|확인할 수 없|나와 있지 않|제시되지 않|모르)")
RANGE = re.compile(r"\d\s*(~|∼|–|-|에서)\s*\d|\d[^\d\s]{0,3}\s*(에서|부터)\s*\d[^\n]{0,6}(까지|사이)")


def core(g):
    return re.sub(r"(입니다|이다|예요|이에요)?[.\s]*$", "", str(g).strip())


def scope(gold):
    c = core(gold)
    if len(c) > 20 or len(c.split()) > 3:
        return "free"
    return "typed_num" if re.search(r"\d", c) else "typed_name"


def qset(text):
    return {(k, u, v) for k, v, u, *_ in GV.quantities(text) if isinstance(v, (int, float))}


def grade(q, gold, ans, ev=""):
    sc = scope(gold); a = str(ans or "").strip()
    if not a:
        return dict(pass_=False, diag="empty", scope=sc)
    g = GV.grade(q, gold, a, ev); ok = bool(g["pass_"])
    if sc == "typed_num":
        G, A = qset(core(gold)), qset(a) - qset(q)
        kinds = {(k, u) for k, u, _ in G}          # same kind AND same unit as the gold value
        same = {x for x in A if (x[0], x[1]) in kinds}
        if len(G) == 1 and (len(same) >= 2 or RANGE.search(a)):
            return dict(pass_=False, diag="hedge", scope=sc)
        if not ok and not A and REFUSE.search(a):
            return dict(pass_=False, diag="refuse", scope=sc)
    return dict(pass_=ok, diag="correct" if ok else "wrong", scope=sc)
