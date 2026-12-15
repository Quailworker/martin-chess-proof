# Provenance: how the engine's evaluation weights were made

This folder is the track record showing that the evaluation weights of the Rust engine **v9**, and of the C++
submission `cpp/quail.cpp`, were produced by our own tuner on our own machine, from a public training set. They
were not copied from someone else's published weights.

## What the evidence is

1. **The result can be reproduced exactly (the strongest proof).** `tools/tune.py` is a deterministic Texel tuner:
   full-batch Adam, a fixed held-out split, no random numbers. Its only inputs are our engine's feature extractor
   (git), the starting weights, and the public Zurichess `quiet-labeled.v7` positions. `reproduce_v7.sh` rebuilds the
   engine at commit `357b45a` and re-runs the tune. It gives back **the same 1,056 numbers that ship in v9**
   (`engine/src/params.rs`). Anyone with the repo can run it on their own computer and check.
   **Result 2026-12-14 18:42 (ledger #6, `logs/20261214-182613_*`): IDENTICAL, 0 of 1,056 weights differ.** The
   loss went 0.054223 → 0.053009 (iteration 100) → 0.052960, the same as the original `data_tune/tune_v7.log`, line
   for line. The original run used `--l2 0`; today's `tune.py` defaults to `1e-7`. The first full re-run (#4)
   used the new default and came out different. `probe_settings.py` (#5) then found the original setting by
   testing six candidates. Only `l2 = 0` matched the original log. Those failed attempts are kept in the ledger.
2. **Ledger** `ledger.jsonl`, append-only and hash-chained. Each entry stores the SHA-256 of the files used and
   produced, the machine fingerprint (CPU, RAM, GPU, hashed machine-id), the git commits, the CPU time and the
   peak memory. Each entry also includes the hash of the entry before it. Editing or deleting an old entry breaks
   the chain: `python tools/prov.py verify` checks it.
3. **Run logs** `logs/`: the full output of every logged run, with the loss going down iteration by iteration.
   Copied weights do not produce that.
4. **Git history** in `engine/` (13 commits, 2026-12-14 03:22 → 07:19) and `cpp/`. Each eval version is a commit
   ("features added with weight 0" → "tuned weights") with the validation error in the message.
5. **Match results** `results/match_*.txt`: every version was kept only after it won a self-play match (v5 +55,
   v6 +63, v7 +41 Elo, ...).

## Where the starting point came from (be upfront about this)

- **Rust v5–v9:** the first tune (v5) started from the **PeSTO** piece-square tables, a well-known public set of
  values, plus our own extra terms. Tuning then moved every number: 0 of the 768 table entries are still equal to
  PeSTO, and the average change is 19 cp. The shape correlation with PeSTO (0.64) is about the same as for a tune
  started from scratch (0.58), which shows that tuning, not the start, determines the shape. The other 144 v7
  terms (threats, outposts, king attack, ...) are our own features and started at 0.
- **C++ submission (`cpp/quail.cpp`, commit `e4dcd93`):** retuned **from plain material values only**
  (pawn 100, ...; no PeSTO), log `data_tune/tune_scratch.log`, val MSE 0.0661 → 0.0530. It scored +27 Elo against
  the PeSTO-started weights over 400 games. **This is the eval we submit, and its chain has no outside weights in
  it.**

## Limits (what this does not prove)

- Timestamps in the ledger, the logs and git come from this computer's clock. On their own they could have been
  faked. Entries #0–#2 are backfills, recorded at about 18:00 on 2026-12-14 from files that already existed. The
  times they cite for earlier work (file mtimes, git dates) are not independently confirmed.
- What cannot be faked is **reproducibility**: the weights follow from the public data plus our code. To also show
  *when* something existed, give the `head` hash to a third party (see below).

## Keeping it going (every future tune or training run)

Always pass every setting explicitly (`--l2`, `--lr`, `--iters`), so the logged command alone reproduces the run.

```bash
.venv/bin/python tools/prov.py run --label "v10 tune" --note "what and why" \
    --in data_tune/zurichess.txt --out data_tune/weights_v10.json -- \
    .venv/bin/python tools/tune.py data_tune/zurichess.txt --out data_tune/weights_v10.json
.venv/bin/python tools/prov.py snapshot --label "submitted file" cpp/quail.cpp   # before each upload
.venv/bin/python tools/prov.py verify --files
.venv/bin/python tools/prov.py head                                               # hash to timestamp externally
```

Each entry is also committed to this folder's own git repo, which can later be pushed to a private remote.

## External timestamp options (each sends only a 64-character hash, which reveals no content)

- OpenTimestamps (`ots stamp ledger.jsonl`): free, anchored in Bitcoin, verifiable by anyone.
- Email the `head` hash to yourself or to the organiser: Gmail's server timestamp is the proof.
- Push this folder to a private GitHub repo: the push times are recorded by GitHub.
