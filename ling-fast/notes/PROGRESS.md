# ling-fast progress log

Measured on one AMD Strix Halo (gfx1151, 128 GB), temperature 0, thinking off, model alone on the machine.
Columns: answer speed (tok/s) on code and prose, cold prompt reading (tok/s) at 4k / 16k / 32k tokens.


| date | change | code | prose | pf 4k | pf 16k | pf 32k | kept |
|---|---|---|---|---|---|---|---|
| 12-03 01:50 | baseline: stock maya-ling c9f55601 (+vision patch), fork copy, port 18190 | 71.4 | 52.2 | 400 | 358 | 303 | - |
| 12-03 02:35 | dense products on hipBLASLt measured-fastest kernel (ds4_lt) + saved picks + FP16 rows for expert gate/up | 72.6 | 52.2 | 730 | 593 | 459 | yes |

Tried, not kept as defaults: --prefill-chunk 8192 (experts ~5-20% faster but dense/scan slower: net slower); K/V tile reuse on APU (no measurable gain; left on, harmless).
Profile @14k after these (20.3 s): experts 7.8 s (gate/up 4.2, down 1.8), attention 6.4 s (score 2.4 + PV 2.5 on hipBLAS batched ~3 TFLOPS), KDA scan 3.6 s, dense GEMM 2.9 s.
| 12-03 02:50 | attention: batched hipBLASLt products, then a fused matrix-core kernel (scores never written to memory; checked by LINGFAST_FLASH_CHECK: output equals the tiled path to ~1e-6..1e-5 relative) | n/a | n/a | ~800 @14k probe (timers on) | | | yes |

Quality findings (5-prompt quick set, engine command line, no drafting, greedy):
- stock is bit-repeatable run to run; the fork with every LINGFAST_* switch off is bit-identical to stock.
- stock chunked prompt path vs stock token-by-token path (both shipped): first-step KL 2.3e-2 / 2.8e-3 / 1.3e-5, greedy text diverges after 14 / 28 tokens on 2 of 3 prompts. So stock itself is not self-consistent at "same text" level.
- fork vs stock: KL 2.5e-2 / 1.2e-3 / 2.4e-5, greedy diverges after 14 / 17 tokens on the same 2 prompts: the same size as stocks own spread.
| 12-03 02:50 | attention: batched hipBLASLt products, then a fused matrix-core kernel (scores never written to memory; checked with LINGFAST_FLASH_CHECK: output equals the tiled path to ~1e-6..1e-5 relative) | n/a | n/a | ~800 @14k probe (timers on) | | | yes |

Quality findings (5-prompt quick set, engine command line, no drafting, greedy):
- stock is bit-repeatable run to run; the fork with every LINGFAST_* switch off is bit-identical to stock.
- stock chunked prompt path vs stock token-by-token path (both shipped): first-step KL 2.3e-2 / 2.8e-3 / 1.3e-5, greedy text diverges after 14 / 28 tokens on 2 of 3 prompts. Stock is not self-consistent at "same text" level.
- fork vs stock: KL 2.5e-2 / 1.2e-3 / 2.4e-5, greedy diverges after 14 / 17 tokens on the same 2 prompts: the same size as the spread between stock paths.
- so "greedy answers are the same text" cannot hold for ANY reordering of the sums (only bit-identical code passes); the fork sits inside the stock engine own numerical spread.
| 12-03 03:40 | recurrent scan helpers: the two per-row kernels ran as 65K tiny blocks (prep 1.6 s + out 0.6 s per 14k prompt, the serial scan itself only 0.86 s); now a wave per row in few blocks (0.22 + 0.10 s). Differs from stock in the last bit on ~4% of rows (cause not found), so used only on chunks >= 512 tokens | 72.2 | 53.9 | 841 | 796 | 732 | yes |
| 12-03 03:40 | LINGFAST_MIN_T=512: every re-ordered fast path (hipBLASLt, fused attention, wide scan helpers) only on chunks >= 512 tokens; shorter prompts are bit-identical to stock (verified, 3 prompts) | | | | | | yes |
| 12-03 04:30 | expert-route sort: its two ordering passes moved from one 1024-thread block to the whole GPU (400 ms -> 40 ms per 14k prompt; bit-identical, checked) | | | | | | yes |
| 12-03 04:30 | prompt chunk 16384 instead of 2048 (launch flag --prefill-chunk 16384): expert weights decoded once per chunk, so fewer decodes (experts 6.0 s -> 4.6 s per 14k). Only possible after the sort fix (old sort grew with rows^2) | 71.7 | 52.0 | 963 | 960 | 878 | yes |
| 12-03 05:40 | draft head catch-up: skipped positions are replayed for their K/V row only (was a full step incl. the 400 MB vocabulary head, ~2.5 ms each, ~15 ms per draft round after a multi-token accept). Same drafts, same greedy text (4 prompts x 250 tokens: text hashes and accept counts identical with it on/off) | 82.8 | 52.6 | | | | yes |

Answer-speed measurements (12-03): plain step 24 ms (41 tok/s); verify windows W2 28 ms, W3 31 ms, W4 34.6 ms. Step split: recurrent-layer matvecs 9.4 ms (at memory speed, 250 GB/s), experts 9 ms (ideal ~5), head 1.9, attention 1.6. Captured graphs make no difference (--no-graph same speed).
| 12-03 06:20 | draft policy (speed only, every draft is verified): draft head may go 3 deep, +1 without waiting for a streak, +2 after one full accept, confidence floor 0.7; lookup paused 32 rounds when its accept average drops under 0.5; lookup rounds no longer feed the draft head's streak/pause. Swept 12 settings (83.7/53.8 stock rule -> 88-90/57-58). LINGFAST_DRAFT_POLICY=stock restores the old rule. Greedy text hashes unchanged | 89.4 | 57.4 | 940 | 962 | 888 | yes |
| 12-03 07:10 | restore points inside one prompt pass: the server's cuts (tail -512, user turns, every 16K) used to end a pass each, and a short pass costs ~1 s (all 512 experts decoded for a few rows). Now one pass; the recurrent scan is split at the cut and its state copied out. Checked: answers equal the single pass without cuts; follow-up turn restores from the staged point (same cached_tokens, same text as cold). LINGFAST_CUTS=0 reverts; not used with pictures | 89.1 | 55.8 | 1069 | 1034 | 913 | yes |

## Prompt reading: why 1700+ tok/s is out of reach (12-03)
A 1730 tok/s target at 16k means 9.5 s for 16,365 tokens. Measured single-chunk profile of that prompt (15.5 s, 1050 tok/s):
- dense products (recurrent-layer projections, Q8_0 weights -> FP16 matrix cores): 3.7 s. 47% of the model's 9.34 GFLOP per token; runs at ~24 TFLOPS, the fastest hipBLASLt kernel measured on this chip. Cannot shrink without another chip or other weights.
- experts (IQ3 decode fused with matrix cores): gate/up 3.8 s + down 1.8 s. Decode-bound (~140 G weights/s) and padded to 64-row tiles; even at the dense rate this part would be ~2.7 s.
- recurrent scan: 1.3 s (serial by nature, ~2 us per token per layer) + output product 0.8 s.
- attention: 2.0 s at 16k, grows with length squared (about 30% of the time at 32k).
- router 0.8 s, sort/combine/convert 0.6 s.
Even with experts at the dense-product rate and the router free: 3.7 + 2.7 + 2.1 + 2.0 + 0.6 = 11.1 s -> ~1470 tok/s, still under that target. Reaching 1730+ needs every part ~1.6x faster than the chip's measured matrix-core rate allows.
Larger chunks (32768, 65536) measured: no further gain (1080/1077/905 and 1063/1067/940).
Not done (would not change the verdict): router product on hipBLASLt FP32 (~0.6 s), skipping empty 16-row expert tiles (estimate 0.45-1.0 s at 2048-token chunks, less at 16384), expert kernel with fused mixed gate/up.

## Final state (12-03 05:10), model alone on the machine
| | code | prose | read 4k | read 16k | read 32k |
|---|---|---|---|---|---|
| stock maya-ling | 71.4 | 52.2 | 400 | 358 | 303 |
| ling-fast | 89.1 | 55.8 | 1069 | 1034 | 913 |
Quality: output numbers bit-identical to stock on 16 of 19 text prompts (all under 512 tokens: 8 code, 5 prose, 3 tool call); the 4.5k / 13.5k / 30k prompts differ by KL 1.2e-3 / 8.8e-4 / 6.0e-3 on the first step (stock chunked vs stock token-by-token: 2.3e-2 .. 1.3e-5). Greedy text same on 18 of 20 incl. the picture; 13.5k and 30k prompts same correct answer, other wording. So "same text on every prompt" is not met for long prompts and cannot be for any re-ordered arithmetic.
Features on ling-fast: tool calls ok (3/3 same calls as stock), picture ok (same text as stock), thinking ok, 246,563-token prompt at max-context 262144 ok (716 s, 350 tok/s at that length), restore points ok.
| 12-03 05:40 | router product on hipBLASLt FP32 (measured kernel): 22 ms a layer vs sgemm ~20 ms, total 1.0-1.2 s vs 0.8 s | | | | | | no (left behind LINGFAST_ROUTER_LT=1) |
| 12-03 08:40 | staged restore points capped at the rolling cache size (newest max_snaps; none when restore points are off) so one request with many turns cannot hold unbounded memory | no speed change; cuts.py still serves follow-ups from cache (6318 / 19818 cached tokens) | kept |
| 12-03 09:20 | draft head over a short vocabulary (LINGFAST_DRAFT_VOCAB=16384,deploy/draft-vocab-ids.txt; on in the launcher): 12288 seed tokens by frequency over local code and prose (tools/mkvocab.py) + every token of the conversation; the head reads 45 MB instead of 427 MB per draft step. Drafts are still verified, so answers are the same (4 fixed prompts: same text hashes; restore points ok). When recent answer tokens are not in the list (>15%, e.g. Chinese) the full head takes over: Chinese prompts 53.3 -> 53.3-53.9 tok/s | code 89.3 -> 92.6 (3 reps each), through the launcher 92.8 / 92.9; prose 59-61; draft 4.5 -> 3.3 ms per round | kept |

Answer speed 100+ - measured, not reachable with the same output:
- A verify step (W3, 30.6 ms) is 82% of the time and runs at memory speed: recurrent-layer products 9.2 ms for 2.2 GB (240 GB/s), expert gate/up 6-7 ms and down 4-4.5 ms for the 16-32 experts a window touches (170-235 GB/s), head 1.9 ms for 0.43 GB.
- Launch overhead is not the slack: 8 extra empty launches per layer (336 per step) cost +1.1 ms (3.3 us each); a duplicated real small kernel per layer costs 3-5 us (the profiler's 25 us per small scope is its own sync).
- What is left outside memory speed is about 2-3 ms per step spread over router, recurrent-state update and attention: at most ~1 ms (3%) each for a kernel rewrite.
- A perfect drafter at the current depth would give ~108 tok/s; the real one accepts 77% of offered tokens (2.67 tokens per round). Deeper windows do not pay: a 4th draft would be accepted ~29% of the time, break-even.
- Ceiling estimate for code with identical output: about 95.
