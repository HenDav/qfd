# Data definitions

`python -m qfd.data build` rebuilds every prompt file under `$QFD_WORK/data` from public dataset
repositories at pinned revisions (listed in `qfd/data.py`) and checks each file's sha256.

- `splits/<file>.json`: one per output file. `source` (which formatted source the rows come from), `ids`
  (ordered row ids, the first 16 hex digits of the sha256 of the row's JSON; `null` = every source row in
  source order), `extra` (fields added to every row), `rows` and `sha256` of the expected file. The
  DeepMath files also carry `base_correct`: per problem, how many of 8 base-model answers were correct
  when the split was drawn (the rows record it).
- `panels/<Set>.json`: the test panel, as row numbers of `<Set>_test.jsonl`. DeepMath uses its whole test
  file.

No dataset text is stored here. WildJailbreak is gated on the hub: accept its terms and log in first.
