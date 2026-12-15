# Martin: proof of originality

Martin is my entry to the Antler × MDN chess bot tournament (submissions locked 15 December 2026, 3 pm). It is one C++20 file of 63,136 bytes, standard library only. It has two parts:

- **Search:** alpha-beta (principal variation search) with a transposition table and the usual pruning.
- **Evaluation:** a small neural network, (768 → 32) × 2 → 8 output buckets, with about 24,000 weights.

This repo shows where every number in that file came from. It contains no outside engine and no pretrained weights. Every weight was produced on my own hardware, from one public dataset plus the engine's own self-play games. Most steps can be re-run, and they give byte-identical results.

**Quick check (about 2 minutes):**

```bash
git clone <this repo> && cd <repo>
./verify.sh            # checks 1-5 below
./verify.sh --tune     # also check 6: downloads the public dataset and re-tunes (~10 min)
```

It needs `git`, `g++` (C++20), `python3`, and PyTorch (`pip install torch`; the CPU build is fine) for check 4. Check 6 also needs `numpy` and `scipy`. Linux x86-64: the data-generator binary in check 5 is a static Linux build.

## The chain, from public data to the uploaded file

```
 Zurichess quiet-labeled.v7 (public dataset, 1.43M labelled positions)
   │  tools/tune.py, starting from plain material values (pawn = 100, everything else 0)   ── check 6: identical
   ▼
 hand-written evaluation (528 tuned numbers) inside the data generator m3/nnue/quail_gen
   │  self-play on Monash M3, 64 cores × 60 min, seeds 1001-1064                         ── check 5: identical
   ▼
 m3_1: 77,095,683 positions ──► net1 ──► self-play ──► m3_2: 63,282,123 positions
   │  nnue/train_m.py on an RTX 3080, seed 4, 20 epochs, on m3_1 + m3_2                   ── retrained: identical
   ▼
 netM.pt (25,896 parameters)
   │  nnue/export.py + make_submission.py into the engine source (git branch 'mirror')     ── check 4: identical
   ▼
 upload #1  submission/joseph.cpp.bak       (netM, hand-set search settings)
   │  17 search settings tuned by SPSA self-play (8,850 game pairs)                        ── check 3: identical
   ▼
 upload #2  submission/backup/joseph.cpp    (Martin, the file in the tournament)            ── check 2: builds and plays
```

## What each check proves

| # | Check | What it shows |
|---|---|---|
| 1 | `tools/prov.py verify` | The provenance ledger (`provenance/ledger.jsonl`) is intact. Each entry stores file hashes, the machine, and the hash of the previous entry, so no entry can be edited, removed or reordered without breaking the chain |
| 2 | Build and run | The uploaded file compiles with `g++ -std=c++20 -O2` and answers UCI as Martin |
| 3 | Upload #2 from upload #1 | The only differences are two lines of tuned search settings, taken from the SPSA log's final line, plus the name |
| 4 | Upload #1 from `netM.pt` | The weights inside the uploaded file are exactly the trained network, exported into the engine source from git history |
| 5 | Data from a seed | The generator binary that ran on M3, given seed 1001, produces exactly the same games, byte for byte, as M3 job 64380672 did |
| 6 | Hand eval from public data | Re-tuning from plain material values gives exactly the hand-written evaluation the data generator used |

The training step is not in `verify.sh`, because it needs the 5 GB of training data (regenerating it takes 64 cores for an hour). It was re-run on 15 December on the original GPU and gave identical weights: all 20 epoch losses identical, 0 of 25,896 parameters different (ledger entry #19).

## Hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `submission/backup/joseph.cpp` (upload #2, Martin) | `3ab193dead708716ca8374516af08a234d3fe2f3488b537b4716a22bda67c803` |
| `submission/joseph.cpp.bak` (upload #1) | `bf09f5425cca50bcce4cde1111c75bab3752e8a698f6c8b3468ff9b515b6a449` |
| `cpp_nnue/nets/netM.pt` | `d38d8977a7c1b6e327a35a00eebe9b4db0897cb57a4f0f4b8c0667ca80c0efb8` |
| `cpp_nnue/nnue/train_m.py` | `6a932be8173e7e6cedd934ca690315a90890f64d3efe9f206b9f3eec6a81882e` |
| `m3/nnue/quail_gen` (data generator, hand eval) | `1dc7caf1e0b24e6d3e84811d29d858e142269abe82a99956d7d2f5dcf67e1c1d` |
| `data_tune/weights_scratch.json` (tuned hand eval) | `dc3959cb08c839d07d6db46581e22174db708a33282106df685407ddbe9ae659` |
| Zurichess `quiet-labeled.v7.epd.gz` (public) | `174a3d090e3cd5e29f4b312b19ae0d7876dd66e3c7aeb621a00eb5f594336667` |

Training data. It is too large for this repo and regenerates from the seeds above:

| File | Bytes | SHA-256 |
|---|---|---|
| `data_64380672.txt.gz` (M3 output → m3_1) | 1,195,723,938 | `c43c1578d7e6185ac7ec6371d52e5357b03d42ab61f9edc5bb0828ffd43942d2` |
| `m3_1.bin` | 2,775,444,588 | `5522e8ffdb074eb64ced2555f97e92bac263e344ecb8d851c112642a126850fc` |
| `m3_2.bin` | 2,278,156,428 | `8fad045858f4f4fb5d0808280cc08e6532cf4c21a8b66b24402b54900225f01c` |
| `data_64391403.txt.gz` (→ m3_3) | 1,112,555,551 | `20a22361f7f5e3182f6e544f4bf19797a1e728e01c605b5bccdf8dabd622342a` |
| `m3_3.bin` | 2,542,007,016 | `23d9f6c1978b8eacacb26cabdb3bcc507db745b39278c2e0c740afe7a962f630` |

## What is deterministic, and what is not

| Step | Reproducible? | Notes |
|---|---|---|
| Hand-eval tune | **Bit-exact** | Full-batch Adam, fixed validation split, no randomness |
| Data generation | **Bit-exact per seed** | Search is node-limited (5,000 nodes per move), not time-limited, so a seed always gives the same games. *How many* games you get depends on the time limit and the CPU. M3 concatenated the 64 per-seed files in locale order, so seed 1001's games start at line 12,044,047 of the job's output |
| Network training | **Bit-exact on the same GPU and software** (RTX 3080, same PyTorch) | Re-run 15 Dec: identical. On a different GPU or PyTorch version, floating-point sums may run in a different order, so expect the same accuracy and strength but not necessarily identical bytes. Not yet tested on other hardware |
| Export into C++ | **Bit-exact** | Check 4 |
| SPSA search tuning | **Not bit-exact** | It learns from game results, and games at a real clock depend on timing. The run's full log and state are in `provenance/repro/spsa_anna_nnue/`, and its final values are exactly the ones in Martin (check 3) |
| Match results and ratings | **Statistical** | Timing-dependent; error bars are given with every result |

**Timestamps.** Ledger entries #0–#2 were written at 17:58 on 14 Dec, partly from file modification times. Git commit dates are self-reported. The independent timestamps are the tournament's own upload records. The ledger's head hash can be timestamped externally at any time with `python3 tools/prov.py head`.

**"changed since" notes.** `python3 tools/prov.py verify --files` reports a few files as changed or missing. That's expected: the ledger records each file's hash *at that moment*, and some files (e.g. `cpp_nnue/quail.cpp`) kept being developed afterwards. Every earlier version is in the git history under `history/`. The Zurichess files are missing on purpose, because check 6 downloads them. The three Slurm job scripts in `m3/nnue/` show as changed because my cluster username was replaced with `<user>` in them; nothing else in them changed.

## Strength (all measured, all logs in `results/`)

| Version | Rating vs Stockfish 19 (limited strength) | Head-to-head |
|---|---|---|
| Hand-written eval | ~2722 | |
| net1 | ~2742 | |
| net4 (more data) | | +37.5 vs net1 (400 games) |
| netM (mirroring + 8 output buckets) | 2862 (2819–2906) | +36.6 vs net4 (400 games) |
| **Martin** (netM + SPSA settings) | **2894 (2850–2938)** | **+75.0 vs netM** (400 games, 0 time losses) |

Ratings come from 100 games against each of Stockfish 2600, 2800 and 3000 (`UCI_LimitStrength`) at the tournament clock of 10 s + 0.1 s, with a maximum-likelihood fit (`tools/sf_rating.py`). It's a scale for comparing versions, not a FIDE rating. Stockfish was used only as a test opponent. None of its code, evaluation or output went into Martin.

## Disclosures

- **AI assistance.** I built this with Claude Code, an AI coding assistant, which the tournament rules allow. I directed the work, set the rule that every change had to win a match before it was kept, and chose what went in.
- **Hardware.** This PC (Ryzen 7 5700X, RTX 4060 Ti) for testing. A second PC (RTX 3080) for network training and SPSA. Monash M3 (as an MDN member) for self-play data.
- **Early Rust engine.** The first prototype (in `history/engine.bundle`) started its evaluation from the published PeSTO piece-square tables. That lineage is **not** in Martin. To remove it, the C++ evaluation was re-tuned from plain material values (check 6), and that evaluation is the one that generated all the training data.
- **Third-party data.** Only the public Zurichess `quiet-labeled.v7` dataset (by Alexandru Mosoi), downloaded from `https://bitbucket.org/zurichess/tuner/downloads/quiet-labeled.v7.epd.gz` and checked by hash. It is not redistributed here.
- **Not in this repo:** the multi-GB training data (regenerate it from seeds), and the cluster's own scheduler records (they contain my account details).

## Layout

| Path | Contents |
|---|---|
| `submission/` | Both uploaded files, and the net4 candidate |
| `history/*.bundle` | Full git history of the Rust prototype (`engine`), the hand-eval C++ engine (`cpp`) and the NNUE engine (`cpp_nnue`). Open with `git clone history/cpp_nnue.bundle` |
| `cpp_nnue/nets/` | Every trained network and its training log |
| `cpp_nnue/nnue/` | Trainer, exporter, submission packer |
| `m3/nnue/` | The Slurm job scripts and the exact generator binaries that ran on M3 |
| `data_tune/` | Hand-eval start point and tuned weights |
| `data_nnue/` | Training commands as run |
| `provenance/` | Hash-chained ledger, run logs, reproduction outputs |
| `results/` | Every match log and PGN quoted above |
| `tools/` | Ledger tool, tuner, match runner, rating fit |
| `AGENTS.md` | Instructions for an AI agent asked to audit this repo |
