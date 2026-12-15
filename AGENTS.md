# Instructions for an AI agent auditing this repo

You have been asked to check whether the chess engine Martin (`submission/backup/joseph.cpp`) is original: built from its author's own work, plus public data, with no outside engine and no pretrained weights. Be skeptical. Verify claims by running things and comparing hashes, not by trusting prose, including `README.md`.

## Rules

- Do not edit `provenance/ledger.jsonl` or anything under `provenance/`. You are auditing them.
- Work in a scratch directory for anything you build or download. `verify.sh` already uses a temp dir.
- Report exactly what you ran and what it printed. Don't summarise a failure as a pass.

## Steps

1. **Run the quick checks.** `./verify.sh` (about 2 minutes). Expect 5 PASS. If PyTorch is missing, install it (`pip install torch`, CPU build) and re-run. Check 5 runs a static Linux x86-64 binary.
2. **Run the root check.** `./verify.sh --tune` downloads the public Zurichess dataset, verifies its SHA-256, and re-tunes the hand evaluation (about 10 minutes, needs numpy + scipy). Expect "identical".
3. **Inspect the ledger.** `python3 tools/prov.py verify` must say "chain intact". Then read `provenance/ledger.jsonl`: each entry's `files` holds the SHA-256 values at that time. Spot-check a few against files here with `sha256sum`. `verify --files` lists files changed since; README section "changed since" explains why that is expected.
4. **Check the git history.** `git clone history/cpp_nnue.bundle /tmp/a && git -C /tmp/a log --all --stat`. Confirm the engine grows commit by commit and has no large paste of foreign code. Do the same for `cpp.bundle` and `engine.bundle`.
5. **Look for copied engines.** Compare `submission/backup/joseph.cpp` against well-known open-source engines (e.g. Sunfish, Stockfish, Ethereal, Weiss, Berserk, Koivisto, Rice, Viridithas). Look for identical function bodies, identical tables or distinctive comments. Note that common techniques (PVS, null move, LMR, NNUE with SCReLU) are standard and not by themselves evidence of copying.
6. **Check the weights.** The network weights are packed as characters in the source. Check 4 proves they equal `cpp_nnue/nets/netM.pt` exported. `cpp_nnue/nets/train_netM.log` shows training from random initialisation (seed 4). To confirm the trainer has no pretrained input, read `cpp_nnue/nnue/train_m.py`: it should load only the `.bin` data files passed on the command line.
7. **Optional, slow: full data and training reproduction.** Regenerating the training data needs 64 cores × 1 hour per job (scripts in `m3/nnue/`; seeds 1001-1064 and 2001-2064). Training needs a CUDA GPU (about 17 min; command in `data_nnue/train_netM.cmd`). Compare the results with the hashes in README.

## Report

For each step: the command, the key output line, and PASS, FAIL or NOT RUN. Then a one-paragraph conclusion that separates what you **verified** from what you **took on trust** (for example: the network training run, which needs the 5 GB of data and a GPU to repeat, so you rely on its logs and ledger entry #19).
