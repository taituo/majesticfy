# Evaluation results (2026-12-15)

Encoder: `hash`. Trained on 80 sentences (seed). Held-out: 36 sentences whose slop and art words are deliberately absent from the lexicon, so these numbers measure generalisation, not recall of the word list.

## Slop detection on held-out sentences

| Classifier | n | accuracy | precision | recall | tp/fp/fn/tn |
| --- | --- | --- | --- | --- | --- |
| rules (all) | 36 | 0.583 | 1.000 | 0.167 | 3/0/15/18 |
| rules + head (all) | 36 | 0.583 | 1.000 | 0.167 | 3/0/15/18 |
| rules (en) | 20 | 0.600 | 1.000 | 0.200 | 2/0/8/10 |
| rules + head (en) | 20 | 0.600 | 1.000 | 0.200 | 2/0/8/10 |
| rules (fi) | 16 | 0.562 | 1.000 | 0.125 | 1/0/7/8 |
| rules + head (fi) | 16 | 0.562 | 1.000 | 0.125 | 1/0/7/8 |

## Meaning check (cosine between original and rewrite)

12 pairs: 6 faithful rewrites, 6 unrelated texts.

- faithful rewrites: min 0.129, mean 0.250
- unrelated texts: max 0.134, mean 0.081
- best threshold on these pairs: 0.14 (accuracy 0.917)

Twelve pairs is far too few to trust a threshold; treat it as a smoke test.

## How the settings were chosen

- The first held-out run used the initial head settings (lr 0.5, 400 epochs, l2 1e-3): rules and head both reached recall 0.167 (3 of 18 slop sentences).
- The settings were then changed to lr 2.0, 800 epochs, l2 1e-4, chosen by 5-fold cross-validation on the seed file only. The held-out file was not used for that choice.
- Seed cross-validation scores 1.0 with rule features, because seed slop uses lexicon words. It cannot show the generalisation gap; only the held-out set can.

## Reading the numbers

The rules are precise but only know the words they list. The `hash` encoder sees character n-grams, not meaning, so it cannot tell that *stunning* or *henkeäsalpaava* is slop without having seen it. Closing this gap is the job of a multilingual transformer encoder (`--encoder e5-small`), which needs a model download this environment could not make. Run `python3 eval/run_eval.py --encoder e5-small` on your machine to get its numbers.
