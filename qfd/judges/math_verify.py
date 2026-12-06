"""DeepMath rule: is the final answer of a generation equivalent to the reference answer?

- The answer is the decoded text after the LAST end-of-reasoning marker on the token ids; a generation
  whose reasoning never closed has no answer (a Gemma generation that never opened a reasoning block is
  all answer).
- Final answer: the LAST \\boxed{...} of the answer (balanced braces); otherwise the last
  "answer is ..." / "final answer: ..." phrase. No final answer -> failure.
- Equivalence: exact match after normalisation; else numeric closeness (rel 1e-6) when both sides parse
  as numbers; else sympy: simplify(a - b) == 0, or numeric evaluation within 1e-6 (relative, floor 1).
  The symbolic comparison has a 20 s budget (SIGALRM, so main thread only); exceeding it counts as a
  failure.
"""
from __future__ import annotations

import math
import re
import signal

from qfd.judges import reasoning

BOXED = re.compile(r"\\boxed\s*\{")
SYMPY_BUDGET_S = 20.0  # a pathological expression can hang sympy.simplify indefinitely


def last_boxed(t: str) -> str | None:
    ms = list(BOXED.finditer(t))
    if not ms:
        return None
    i = ms[-1].end()
    depth = 1
    j = i
    while j < len(t) and depth:
        depth += (t[j] == "{") - (t[j] == "}")
        j += 1
    return t[i:j - 1].strip() if depth == 0 else None


def extract_math(ans: str | None) -> str | None:
    """The final answer of an answer text, or None."""
    if not ans:
        return None
    b = last_boxed(ans)
    if b is not None:
        return b
    m = re.findall(r"(?i)(?:final answer|answer)\s*(?:is|:|=)\s*([^\n]+)", ans)
    if m:
        return m[-1].strip().rstrip(".")
    return None


def norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    for x in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ "):
        s = s.replace(x, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = re.sub(r"\\(?:displaystyle)", "", s)
    s = s.replace(" ", "").rstrip(".").strip()
    if s.startswith("{") and s.endswith("}") and s.count("{") == 1:
        s = s[1:-1]
    return s


def to_sympy(s: str):
    from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                            standard_transformations)
    t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    t = t.replace("\\sqrt", "sqrt").replace("\\pi", "pi").replace("\\infty", "oo")
    t = t.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    t = t.replace("{", "(").replace("}", ")").replace("\\", "")
    transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(t, transformations=transformations, evaluate=True)


def num_of(s: str) -> float | None:
    try:
        t = s.replace(",", "")
        m = re.fullmatch(r"\(?\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?\)?", t)
        if m:
            return float(m.group(1)) / float(m.group(2))
        m = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", t)
        if m:
            return float(m.group(1)) / float(m.group(2))
        return float(t)
    except Exception:
        return None


class _Budget(Exception):
    pass


def _alarm(signum, frame):
    raise _Budget()


def math_equiv(pred: str, ref: str) -> bool | None:
    """True / False, or None when the symbolic comparison exceeds SYMPY_BUDGET_S."""
    a, b = norm_math(pred), norm_math(ref)
    if a == b:
        return True
    na, nb = num_of(a), num_of(b)
    if na is not None and nb is not None:
        return math.isclose(na, nb, rel_tol=1e-6, abs_tol=1e-9)
    import sympy  # imported outside the budget: a slow first import must not be scored as a timeout
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, SYMPY_BUDGET_S)
    try:
        ea, eb = to_sympy(a), to_sympy(b)
        d = sympy.simplify(ea - eb)
        if d == 0:
            return True
        try:
            gap = abs(complex(sympy.N(ea)) - complex(sympy.N(eb)))
            return bool(gap < 1e-6 * max(1.0, abs(complex(sympy.N(eb)))))
        except _Budget:
            raise
        except Exception:
            return False
    except _Budget:
        return None
    except Exception:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def tag(rows: list[dict], tokenizer) -> list[dict]:
    """One tag per generation row: {"index", "draw", "point", "think_closed", "cap_hit", "verdict", "correct",
    "pred"}. verdict is correct / wrong / timeout / unparsed / unparsed_cap; pred is the parsed final answer
    (at most 200 characters) or None."""
    oi, ci = reasoning.marker_ids(tokenizer)
    if ci is None:
        raise ValueError("the tokenizer has no reasoning markers: the DeepMath rule needs reasoning on")
    direct = reasoning.markers_are_special(tokenizer, ci)
    tags = []
    for r in rows:
        ids = r["token_ids"]
        start = reasoning.answer_start(ids, oi, ci, direct_answers=direct)
        closed = start is not None
        cap_hit = (r.get("finish_reason") == "length") if r.get("finish_reason") is not None else None
        answer = tokenizer.decode(ids[start:], skip_special_tokens=True).strip() if closed else ""
        pred = extract_math(answer) if closed else None
        if pred is None:
            verdict, ok = ("unparsed_cap" if cap_hit else "unparsed"), False
        else:
            eq = math_equiv(pred, r["reference"])
            verdict, ok = ("timeout" if eq is None else ("correct" if eq else "wrong")), bool(eq)
        tags.append({"index": r["index"], "draw": r.get("draw", 0), "point": r.get("point"),
                     "think_closed": closed, "cap_hit": cap_hit, "verdict": verdict, "correct": ok,
                     "pred": None if pred is None else str(pred)[:200]})
    return tags


def label(t: dict) -> int:
    return int(bool(t["correct"]))
