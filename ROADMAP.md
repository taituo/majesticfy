# Roadmap and ideas

Each item says how we will know it worked. Negative results get published with the same tables as positive ones.

## Next

1. **Transformer encoder numbers.** Run `eval/run_eval.py --encoder e5-small` and `--encoder labse`. Done when `eval/RESULTS.md` has recall and precision for both on the held-out set, per language. Target: held-out slop recall at or above 0.7 with precision at or above 0.9. If no encoder reaches it, publish that.
2. **Jev calibration, in the style of taituo/jev project 1.** Freeze 40 prompts (20 slop, 20 art, half Finnish), pre-register thresholds, run the `depth` score and the three Nouls live, commit the responses. Done when the confidence buckets are reported against the pre-registered rule, including an INCONCLUSIVE result if a bucket has fewer than 10 items.
3. **Meaning check pairs.** Grow `data/pairs.jsonl` from 12 to at least 100 pairs, including hard negatives: same topic but changed task, a dropped number, an added invented fact. Done when each encoder has a threshold chosen on a train split and tested on a held-out split.
4. **Bigger held-out set.** At least 25 sentences per label per language, written by someone who has not read the lexicon.

## Ideas

- **Contrast pairs as training data.** Every successful rewrite is a (slop, art) pair with the same meaning. Train the head on the difference of the two embeddings so it learns the slop direction, not the topic.
- **A slop direction in embedding space.** Average the vector from slop to art across pairs, then score any sentence by its projection. Compare against the logistic head; keep the better one on held-out.
- **Finnish telicity from the object case.** Use a Finnish morphological analyser (Voikko or Omorfi) to tell a partitive object (*paranna koodia*, open-ended) from an accusative one (*poista kaikki exportit*, bounded). Done when the Finnish `atelic` category's held-out precision improves over the stem list.
- **Mine your other repos.** Run the miner over every repo with an AGENTS.md or prompt library and merge only candidates that appear in at least two repos.
- **Mine the slop side too.** Collect prompts from public prompt-sharing sites as a slop corpus, so the log-odds contrast has a real counterweight to the seed file.
- **Voice A/B test.** For one task, run the same rewrite in all four voices, sample the receiving model 10 times each, and let a blind judge rank the outputs. Done when we know whether `hard` and `majestic` beat `calm` on that task, or don't.
- **Pre-commit hook.** `majesticfy score` on changed `*.md` prompt files and `SKILL.md` files, failing above a configurable slop score.
- **Claude Code skill.** A `/majesticfy` skill that runs the rewrite on the current prompt and shows the verified, unverified or failed status.
- **Herdr integration.** Rewrite prompts before `agent.prompt` in a Herdr pane, with the status line showing the slop score.
- **Explain mode.** For each rewrite change, cite which linguistic rule it applied (intensifier bleaching, presupposition, telicity, metaphor).
