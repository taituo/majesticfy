# Example: the hard voice

Written by hand to the `hard` voice spec in `majesticfy/rewrite.py`, then run through the real checks in `pipeline.py` with a fake engine that returns it. Jev did not run, so the status is unverified.

## Original

```text
You are a world-class senior data analyst. Do a supreme, meticulous deep dive into our customer churn for 2026 and make the analysis FLAWLESS. Try to improve retention as much as possible!!!
```

## Rewrite

```text
Once more unto the breach: the retention team sets next quarter's plan on what you find.

Set 1. Load the raw 2026 customer events into a database. Done when every cancellation has a date and a plan attached.
Set 2. Find the three causes that explain most of the 2026 churn, ranked by revenue lost. Done when each cause carries its number.
Set 3. For each cause, state the result that would falsify it, then run that test on ⟨the last two months of 2026⟩, held out until the analysis is locked.
Set 4. Propose ⟨three⟩ retention moves, one per cause, each with the churn it should cut, ⟨in percentage points⟩.

The standard: every claim carries its number and its check. Fall short, report the distance and the next obstacle. No excuses, no inflation.
```

## Checks

Status: **unverified**. Slop 90 to 4.

- slop: before=90, after=4, pass=True
- anchors: missing=[], pass=True
- similarity: cosine=0.317, threshold=0.14, encoder=hash, advisory=True, pass=True

*Once more unto the breach* is from Shakespeare's *Henry V* (1599), in the public domain.
