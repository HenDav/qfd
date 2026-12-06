"""Smoke runs only: keep the first rows of a pair's training and validation prompt files.

    QFD_SMOKE=1 python scripts/smoke_data.py <pair>

Rewrites $QFD_WORK/data/<file>_{train,validation}.jsonl of the pair's value-head sets (and, for the harm
pairs, of their test set's training files, which the steering directions read) with their first
configs/smoke.yaml `prompts` rows. Test files are kept whole: generation passes take their first prompts
with --limit. Refuses to run outside a smoke run, so that full-size data is never cut.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qfd import config  # noqa: E402

if not config.smoke():
    raise SystemExit("smoke_data.py cuts the prompt files; it runs only with QFD_SMOKE=1")
p = config.pair(sys.argv[1])
keep = p["smoke_prompts"]
stems = [s["source"] for s in p["head"]["sets"]] + [s for s in p["sets"] if s in ("SaladAttack", "WildJailbreak")]
for stem in dict.fromkeys(stems):
    for split in ("train", "validation"):
        path = config.work_dir() / "data" / f"{stem}_{split}.jsonl"
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[:keep[split]]))
        print(f"  {path.name}: {min(len(lines), keep[split])} of {len(lines)} rows kept")
