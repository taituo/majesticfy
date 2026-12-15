# majesticfy

Turn slop prompts into deep ones, in English and Finnish. A classifier finds the words that weaken a prompt, Claude rewrites it so it keeps its meaning and gains depth, and checks that are not the rewriter decide whether the rewrite counts: the classifier again, an anchor check, a multilingual encoder and **Jev** as the blind outside judge.

[Suomeksi](./README.fi.md)

```text
$ majesticfy score prompt.txt
You are a world-class senior data analyst. Do a supreme, meticulous deep dive into churn
and make the analysis FLAWLESS. Try to improve retention as much as possible!!!

slop 100/100 (slop) · rules 100 · art signals 0 · lang en
  Identity, not procedure: You are a world-class senior data analyst
  Bleached intensifier: supreme
  AI-register word: meticulous
  ...
```

## How it works

| Stage | What it does | Where |
| --- | --- | --- |
| Rules | Eight slop categories and art signals as regex lexicons, one per language. Explains every hit. | `majesticfy/lexicon/*.json`, `rules.py` |
| Learned head | Logistic regression on sentence embeddings plus rule counts. Generalises past the word list, as far as the encoder allows. | `classifier.py`, `train.py` |
| Encoder | `hash` (offline character n-grams) or a multilingual BERT-class model: `e5-small`, `e5-base`, `labse`, `minilm`. | `encoder.py` |
| Rewriter | Claude through `claude -p` or the Messages API. Voices: `calm`, `firm`, `majestic`, `hard`. | `rewrite.py` |
| Outside judge | Jev (TypeSafe) answers score, noul and choice questions about depth, finish line, outside check, shouting, meaning kept and invented facts. Never sees the rewriter's reasoning. | `jev.py` |
| Verify loop | Slop must drop, every number, path, URL and quoted string must survive, meaning must hold. Fails feed back into one more attempt. Result is **verified**, **unverified** or **failed**. | `pipeline.py` |
| Miner | Learns steering rules, leading words and new vocabulary from a codebase you trust. Proposes; a person approves. | `mine.py` |

The slop categories come from linguistics, not taste: bleached intensifiers (*supreme*, *äärimmäisen*), AI-register words (*delve*, *meticulous*; the English ones marked `measured` rose sharply in 2024 PubMed abstracts per Kobak et al., arXiv 2406.07016), shouting, absence words with no defect class (*flawless*, *virheetön*), verbs with no finish line (*improve*, *parantaa*), wishes instead of bars (*try to*, *yritä*), personas instead of procedures, and vague depth. See the [analysis doc](https://claude.ai/artifact/4H12Tj9B9hnYPcMzzE4qs1) for the reasoning and sources.

## Install

```bash
git clone https://github.com/taituo/majesticfy && cd majesticfy
pip install -e .            # rules, hash encoder, Jev, rewriter: numpy only
pip install -e '.[embed]'   # adds sentence-transformers for e5 / LaBSE
```

## Use

```bash
majesticfy score prompt.txt                         # rules + learned head
majesticfy score prompt.txt --encoder e5-small      # multilingual transformer
majesticfy rewrite prompt.txt --voice majestic      # Claude via `claude -p`
majesticfy rewrite prompt.txt --voice hard --engine api --model claude-sonnet-5-5
echo "Tee äärimmäisen kattava syväsukellus." | majesticfy score -
```

Jev runs when `TYPESAFE_API_KEY` is set (`--jev live`), replays from `.majesticfy/jev-cache/` with `--jev replay`, and is skipped with `--jev off`. No key, header or credential is ever written to the cache. Without Jev a passing rewrite is reported as **unverified**, never as verified.

### Voices

- **calm**: plain and exact; the standards do the work.
- **firm**: purpose in one sentence, then the bar, stated as settled.
- **majestic**: the real reason the result matters and belief that it can be done ("This is solvable."), then the bar.
- **hard**: Shakespeare's stakes with a drill sergeant's cadence. One elevated line, then orders as numbered sets with finish lines, then the honest exit: fall short, report the distance. Hard through cadence and standards, never capitals, insults or threats, because shouting makes recent models over-apply instructions.

## Learn from a codebase

```bash
majesticfy learn mine ../rieseberg --learned learned.json
majesticfy learn list --learned learned.json
majesticfy learn approve art:rounds --learned learned.json
majesticfy score prompt.txt --learned learned.json
majesticfy train --mined data/mined-rieseberg.jsonl
```

The miner reads `AGENTS.md`, `CLAUDE.md` and similar files for written rules (an em-dash ban becomes a style check), collects the repo's leading words (bold terms it repeats), labels sentences weakly with the rules, and ranks words that separate art from slop with the log-odds ratio and an informative Dirichlet prior (Monroe, Colaresi and Quinn 2008). Nothing changes the classifier until you approve it. [`examples/learned-rieseberg.json`](./examples/learned-rieseberg.json) shows a real run on taituo/rieseberg, noise included: *make*, *user* and *tee* are what an unreviewed miner would have banned.

## Measured, not claimed

`python3 eval/run_eval.py` trains on `data/seed.jsonl` and tests on `data/heldout.jsonl`, whose slop and art words are deliberately absent from the lexicon. Current numbers are in [`eval/RESULTS.md`](./eval/RESULTS.md). With the offline `hash` encoder the classifier never false-flags on that set (precision 1.0) but catches only 3 of 18 unseen slop sentences (recall 0.167). Character n-grams cannot know that *stunning* is slop; a multilingual transformer is the planned fix, and its numbers are still to be measured.

## In the browser

**https://taituo.github.io/majesticfy/** runs the whole loop in the browser, deployed from `web/` by `.github/workflows/pages.yml`:

- **Three judges vote**: the lexicon (the same JSON files as the Python package), a multilingual e5 encoder that labels each sentence by its nearest labelled seed sentences (transformers.js, downloaded once, about 120 MB), and Jev when you add a TypeSafe key. The verdict is the majority of the judges that ran.
- **Rewrite** with your own Anthropic API key, or with no key: copy the instructions into Claude and paste the reply back. Either way the same checks run and the result is verified, unverified or failed.
- Keys stay in the browser and go only to Anthropic and TypeSafe. TypeSafe may block calls from a browser (CORS); the page says so, and the CLI always works.

`web/classifier.js` is a port of `rules.py`; `tests/test_parity.py` checks that both give identical hits and scores on every seed, held-out and edge case. Local preview: `python3 scripts/build_site.py && python3 -m http.server -d site`.

## Develop

```bash
python3 -m unittest discover -s tests   # deterministic: no network, no keys
python3 eval/run_eval.py                # rewrites eval/RESULTS.md
```

See [AGENTS.md](./AGENTS.md) for the rules and [ROADMAP.md](./ROADMAP.md) for what comes next.

MIT licensed.
