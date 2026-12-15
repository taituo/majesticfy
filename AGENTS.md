# AGENTS.md

majesticfy classifies prompt slop and rewrites prompts so they keep their meaning and gain depth, in English and Finnish.

## Layout

- `majesticfy/lexicon/{en,fi}.json`: the slop categories, bound patterns and art signals. The single source of word rules.
- `majesticfy/rules.py`: rule classifier and language detection.
- `majesticfy/encoder.py`, `classifier.py`, `train.py`: encoders, learned head, training.
- `majesticfy/jev.py`: Jev through TypeSafe, the outside judge.
- `majesticfy/rewrite.py`, `pipeline.py`: the rewriter and the verify loop.
- `majesticfy/mine.py`: learning steering and vocabulary from a codebase.
- `data/seed.jsonl` (train), `data/heldout.jsonl` (test only), `data/pairs.jsonl` (meaning check).
- `eval/run_eval.py` writes `eval/RESULTS.md`.

## Rules

- `data/heldout.jsonl` is never trained on and never used to choose settings. Choose settings by cross-validation on the seed file, and write in `eval/RESULTS.md` how they were chosen.
- Held-out slop and art sentences use words that are absent from the lexicon. When you add a lexicon word that appears in the held-out file, replace that held-out sentence in the same commit and say so.
- Report every result as verified, unverified or failed. A rewrite is verified only when Jev ran and agreed. Without Jev it is unverified, however good it looks.
- Mined candidates change nothing until a person approves them in `learned.json`.
- Jev calls follow taituo/jev: stdlib only, one request per prompt with all questions over shared state, cached responses, and no key, header or credential in any file.
- Tests are deterministic: no network, no keys, no model download. Use `FakeJev` and fake engines.
- Every new lexicon entry needs an English and a Finnish counterpart, or a note in the lexicon's `source_note` on why one language has none.
- Mark a word `measured` only with a published source for it.

## Writing style

- Prompt the positive: state the target behaviour.
- Every step ends on a completion criterion that can be checked.
- No em-dashes anywhere (the test suite checks).

Run `python3 -m unittest discover -s tests` after any change, and `python3 eval/run_eval.py` after any change to the lexicon, the head or the data.
