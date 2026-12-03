# ling-fast

A faster engine for **Ling-3.2-air Maya-L IQ3_S** on one AMD Strix Halo (gfx1151, ROCm 7.2.4 HIP).
It is a fork of [Project Maya](https://github.com/mw00/project-maya)'s `maya-ling` engine (v1.1.89, MIT) and
uses the published weights file unchanged (`peasantsmith/Ling-3.2-air-Maya-GGUF`, no requantising).
The engine changes live in the normal source tree (`src/ling`, `src/kernels/cuda/glm_batch.cu`,
`src/hy4/hy4_kernels.cu`); everything specific to this fork is in this folder.

## Measured (2026-12-03, one Strix Halo 128 GB, model alone on the machine, temperature 0, thinking off)

| | stock maya-ling | ling-fast |
|---|---|---|
| answer speed, code (tok/s) | 71.4 | 92.8 |
| answer speed, prose (tok/s) | 52.2 | 59 - 61 |
| prompt reading, cold, 4k (tok/s) | 400 | 1008 - 1069 |
| prompt reading, cold, 16k (tok/s) | 358 | 1027 - 1034 |
| prompt reading, cold, 32k (tok/s) | 303 | 910 - 913 |

Quality against stock on a fixed 20-prompt set (code, prose, tool call, long context, one picture):

- Prompts under 512 tokens take the stock arithmetic path: output numbers are bit-identical (16 of 19 text prompts).
- Longer prompts use the fast paths and differ in the last digits (KL 1e-3 .. 6e-3); 18 of 20 greedy answers are
  the same text, the 13.5k and 30k prompts differ in wording with the same correct answer.
- Tool calls, pictures, thinking, restore points and a 246,563-token prompt all work.

Prompt reading is bounded by the chip: at 16k the dense products alone take 3.7 s at ~24 TFLOPS and the
expert layers 5.6 s. See `notes/PROGRESS.md` for every change, its measured gain and whether it was kept.

## What changed

Each item has a `LINGFAST_*` environment switch to turn it off.

- Dense products on hipBLASLt instead of hipBLAS (`LINGFAST_LT`, `LINGFAST_LTB`), chunks of 512 tokens and up (`LINGFAST_MIN_T`).
- One-pass fused attention kernel for prompt reading (`LINGFAST_FLASH`).
- Wide helpers around the recurrent-layer scan (`LINGFAST_KDA_WIDE`) and a parallel expert sort (`LINGFAST_SORT`).
- Server restore points taken inside one prompt pass instead of one pass per point (`LINGFAST_CUTS`).
- Draft head catch-up computes keys/values only (`LINGFAST_MTP_CATCHUP`); deeper draft policy (`LINGFAST_DRAFT_POLICY`, `LINGFAST_LOOKUP_GATE`).
- Draft head over a short vocabulary: a seed list by frequency plus the conversation's own tokens, full head again when the text is not covered (`LINGFAST_DRAFT_VOCAB`, seed list built by `tools/mkvocab.py`).
- Run with `--prefill-chunk 16384`.
- Profilers: `LINGFAST_PROF=1` (prompt reading), `LINGFAST_PROFD=1` with `--no-graph` (answering), `LINGFAST_STAT=1` (per request).

## Build and run

    cmake -S . -B build-fast -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
    cmake --build build-fast --target maya-ling -j 16
    cp ling-fast/deploy/ling-fast.example.json ling-fast/deploy/ling-fast.json   # then set the paths
    ling-fast/deploy/launch-ling-fast.sh start

## Folder

- `deploy/` launcher, example server config, and the draft head's seed token list.
- `tools/` scripts used during development; they assume the repo is at `~/ling-fast/engine` and a test port 18190: test server (`run.sh`), quality set (`qset.py`, `qrun.sh`, `qcmp.py`, `qtextcmp.py`), draft sweep, restore-point and feature checks.
- `qset/logits-compare.txt` the number comparison between both engines on the 20-prompt set.
- `notes/PROGRESS.md` every change, its measured gain, and the limits found.
