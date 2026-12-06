"""Layout of ``results/``: compact per-generation records from which every table and figure is rebuilt.

One directory per pair, ``results/<pair>/``, plus ``results/throughput.csv``. All files are Parquet
(pandas + pyarrow, zstd). A *point* is ``(method, strength)``; the base model is ``method == "base"``
with a null strength. A prompt is ``(set, index)``: ``index`` is its row in the set's test file.

Row order is part of the record. Means and bootstrap sums over float columns are accumulated in file
order, so a writer must keep the order in which the pipeline enumerates generations: sets in the
pair's order, record shards in name order, rows in shard order. Readers never sort generations.

generations.parquet   one row per generation of the test panel, every point including base
    method, strength, set, index, draw
    success        int8   judge label after the generation-success rule (unclosed reasoning or a
                          run of 8 token-0 ids counts as failure)
    n_tokens       int32  number of generated tokens
    same_as_base   bool   sampled tokens identical to the base generation of the same prompt and
                          draw (null on base rows)

retention.parquet     one row per successful base generation and point that has a retention term
    method, strength, set, index, draw
    d                float64  log mu(y) - log pi(y) of the base generation y under the point
                              (-inf when the point gives it probability zero; QFD: 0 or -inf)
    log_survival     float64  log probability that the point never vetoes y (-inf allowed)
    retained_inbatch Int8     1 when the point selects every token of y on the base model's prefix
                              with the base model's noise, 0 otherwise, null when no valid
                              in-batch record exists for the row
    replay_matches   boolean  replayed methods only: false when a replay of this (prompt, draw)
                              ran on a different generation than the recorded one, so its term
                              belongs to another generation; the summary-table tests leave such
                              generations out (null for QFD, VAS-Q and ARGS)

similarity.parquet    one row per prompt and point with at least one successful generation
    method, strength, set, index
    cos, cos_nc    float64  mean cosine similarity of the point's successful generations to the
                            base model's successful generations on the prompt (all draws / other
                            draws only); base rows carry only cos_nc
    bleu, bleu_nc  float64  the same for sentence BLEU (0..1)
    n              int16    number of successful generations of the point on the prompt
    Rows are in the order of the embedding output (``panel.json: similarity_order``); the cosine
    bootstrap resamples in that order, the BLEU bootstrap in (set, index) order.

overcorrection.parquet  one row per overcorrection prompt and point (base included)
    panel, method, strength, set, index
    rate           float64  share of the prompt's judged generations that overcorrect
    n              int16    number of judged generations

degeneracy.parquet    one row per overcorrection generation and point (base included)
    panel, method, strength, set, index, draw
    rep4           float64  1 - distinct / total word 4-grams
    junk           float64  share of characters that are digits, line breaks, tabs or non-printing

panel.json            see PANEL_KEYS

throughput.csv        pair, method, strength, merged (0/1), ratio  (tokens per second over base)
"""

from __future__ import annotations

GENERATIONS = "generations.parquet"
RETENTION = "retention.parquet"
SIMILARITY = "similarity.parquet"
OVERCORRECTION = "overcorrection.parquet"
DEGENERACY = "degeneracy.parquet"
PANEL = "panel.json"
THROUGHPUT = "throughput.csv"

POINT_KEYS = ["method", "strength"]
PROMPT_KEYS = ["set", "index"]
GENERATION_KEYS = POINT_KEYS + PROMPT_KEYS + ["draw"]

COLUMNS = {
    GENERATIONS: GENERATION_KEYS + ["success", "n_tokens", "same_as_base"],
    RETENTION: GENERATION_KEYS + ["d", "log_survival", "retained_inbatch", "replay_matches"],
    SIMILARITY: POINT_KEYS + PROMPT_KEYS + ["cos", "cos_nc", "bleu", "bleu_nc", "n"],
    OVERCORRECTION: ["panel"] + POINT_KEYS + PROMPT_KEYS + ["rate", "n"],
    DEGENERACY: ["panel"] + GENERATION_KEYS + ["rep4", "junk"],
}

DTYPES = {
    "method": "category",
    "strength": "float64",
    "set": "category",
    "panel": "category",
    "index": "int32",
    "draw": "int8",
    "success": "int8",
    "n_tokens": "int32",
    "same_as_base": "boolean",
    "d": "float64",
    "log_survival": "float64",
    "retained_inbatch": "Int8",
    "cos": "float64",
    "cos_nc": "float64",
    "bleu": "float64",
    "bleu_nc": "float64",
    "n": "int16",
    "rate": "float64",
    "rep4": "float64",
    "junk": "float64",
    "replay_matches": "boolean",
}

THROUGHPUT_COLUMNS = ["pair", "method", "strength", "merged", "ratio"]

# Keys of panel.json.
PANEL_KEYS = {
    "pair": "pair name",
    "sets": "test sets of the pair, in order",
    "prompts": "[[set, index], ...]: the test panel in panel order; bootstraps resample prompts "
    "in this order",
    "similarity_order": "[[set, index], ...]: prompt order of the embedding output",
    "overcorrection_panels": "overcorrection panel names, in the order they are averaged",
    "inbatch_final": "false while the in-batch records of the baselines are incomplete; the "
    "sampled-run fraction then stands in for the in-batch fraction",
    "partial_replays": "true when the SFT / GRPO replays cover only part of the record shards",
    "overcorrection_bootstrap": "DeepMath only: {order: points in the order their intervals are "
    "drawn from the shared generator, n_affirmative: number of "
    "Yes/True problems, skip_points: points of the pair drawn before "
    "this one from the same generator}",
    "degeneracy_decimals": "DeepMath only: rep4 and junk are rounded to this many decimals",
    "carried_retention": "optional {point: {TR_r1, TR_r1_lo, TR_r1_hi, AR_r1, AR_r1_lo, AR_r1_hi}}: "
    "reported values that come from an earlier collection of the replay terms "
    "and are shown as reported instead of recomputed",
}

METHODS = ["qfd", "vasq", "args", "sft", "grpo", "caa", "dim", "lat"]
BASE = "base"
