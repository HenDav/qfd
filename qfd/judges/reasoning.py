"""The boundary between a model's reasoning and its answer, on generated token ids.

The answer starts after the LAST end-of-reasoning marker. With reasoning on, a generation without that
marker has no answer (the chat template may prefill the opening marker into the prompt, so its absence
proves nothing).

Marker tokens per family: Qwen and Nemotron use `<think>` / `</think>`; Gemma uses `<|channel>` /
`<channel|>`, which are special tokens and therefore vanish from decoded text.
"""
from __future__ import annotations

MARKERS = {"qwen": ("<think>", "</think>"), "gemma": ("<|channel>", "<channel|>")}


def marker_ids(tokenizer) -> tuple[int | None, int | None]:
    """(open_id, close_id) of the tokenizer's reasoning markers, or (None, None) when it has none."""
    unk = getattr(tokenizer, "unk_token_id", None)
    for open_text, close_text in MARKERS.values():
        oi, ci = tokenizer.convert_tokens_to_ids(open_text), tokenizer.convert_tokens_to_ids(close_text)
        missing = (None, unk, -1)
        if isinstance(oi, int) and isinstance(ci, int) and ci not in missing and oi not in missing:
            return oi, ci
    return None, None


def boundary(ids, open_id, close_id, thinking_on: bool = True) -> dict:
    """{"answer_start", "closed", "opened"}: answer_start is the index after the last close marker, None
    when the reasoning never closed. With reasoning off, a sequence without markers is all answer."""
    ids = list(ids)
    last_close = max((i for i, t in enumerate(ids) if t == close_id), default=None)
    opened = any(t == open_id for t in ids)
    if last_close is not None:
        return {"answer_start": last_close + 1, "closed": True, "opened": True}
    if opened or thinking_on:
        return {"answer_start": None, "closed": False, "opened": opened}
    return {"answer_start": 0, "closed": True, "opened": False}


def split_ids(ids, tokenizer, thinking_on: bool = True) -> tuple[list, list, bool]:
    """(answer_ids, reasoning_ids, closed). A tokenizer without markers returns everything as answer."""
    oi, ci = marker_ids(tokenizer)
    if ci is None:
        return list(ids), [], True
    b = boundary(ids, oi, ci, thinking_on)
    if b["answer_start"] is None:
        return [], list(ids), False
    return list(ids)[b["answer_start"]:], list(ids)[:b["answer_start"]], True


def markers_are_special(tokenizer, close_id) -> bool:
    """True when the close marker vanishes from decoded text (Gemma), so only the token ids can locate it."""
    return close_id is not None and not tokenizer.decode([close_id], skip_special_tokens=True).strip()


def answered_directly(ids, open_id, close_id) -> bool:
    """Neither marker occurs. For Gemma, which opens its own reasoning block and sometimes skips it, such a
    generation is all answer. Do not use for models whose template prefills the opening marker."""
    return open_id not in ids and close_id not in ids


def answer_start(ids, open_id, close_id, direct_answers: bool) -> int | None:
    """Index of the first answer token with reasoning on, None when the reasoning never closed.
    direct_answers: treat a generation without any marker as all answer (Gemma)."""
    if direct_answers and answered_directly(ids, open_id, close_id):
        return 0
    return boundary(ids, open_id, close_id, True)["answer_start"]
