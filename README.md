# Quantization vs. Carbon in Small Language Models

An independent research log. Not a publication.

**Question:** when you compress a small LLM (4-bit / 8-bit) so it fits on cheap hardware, do you also save energy and carbon, or does it cost more?

Models: **Qwen-2.5-1.5B-Instruct** and **LLaMA-3.2-1B-Instruct**. Tasks: **GSM8K** (math reasoning) and **MBPP** (Python code, Pass@1). Hardware: Google Colab **Tesla T4**. Emissions are measured with [CodeCarbon](https://codecarbon.io) and reported for a clean grid (Norway, hydro, similar to Nepal) and a mixed grid (Germany).

---

## The process

### Phase 1: FP16 vs 4-bit NF4 (`carbon.ipynb`)
Plan: run every model × task in FP16 and in bitsandbytes 4-bit NF4, and log accuracy, throughput, peak VRAM and emissions.

Preliminary results (single runs; GSM8K n=100, MBPP n=50):

| Model | Precision | Task | Acc. % | tok/s | Peak VRAM MB | g CO₂eq (NOR) | g CO₂eq (DEU) |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B | FP16 | GSM8K | 48 | 26.9 | 2967 | 0.546 | 7.51 |
| Qwen-1.5B | NF4 | GSM8K | 45 | 14.2 | 1149 | 0.672 | 9.24 |
| Qwen-1.5B | FP16 | MBPP | 62 | 25.0 | 2968 | 0.073 | 1.01 |
| Qwen-1.5B | NF4 | MBPP | 52 | 12.9 | 1150 | 0.112 | 1.53 |
| LLaMA-1B | FP16 | GSM8K | 37 | 44.0 | 2383 | 0.243 | 3.34 |
| LLaMA-1B | NF4 | GSM8K | 31 | 22.2 | 1038 | 0.312 | 4.29 |
| LLaMA-1B | FP16 | MBPP | 30 | 41.4 | 2385 | 0.036 | 0.50 |
| LLaMA-1B | NF4 | MBPP | 34 | 20.7 | 1039 | 0.052 | 0.71 |

**What it looked like:** NF4 cuts peak VRAM by about 56–61%. But on the T4, which has no native 4-bit tensor cores, the weights must be dequantized at runtime, so throughput roughly halves and emissions **rise by 26–52%**. We called this the *dequantization carbon paradox*: saving memory costs energy.

**What went wrong (found when reviewing):**
- Every configuration ran only once, so there are no error bars.
- Several results were pasted by hand, without a saved cell output.
- GSM8K answers were compared as strings (`"18.00" ≠ "18"`), so accuracy was under-counted.
- `carbon.orig.ipynb` is the untouched original. `carbon.ipynb` is the same notebook with review annotations (🔴 broken, 🟠 malformed, 🟡 unverified, 🟣 method caveat).

### Phase 1 redo: repeats (`carbon_phase1_repeats.ipynb`, `bench.py`) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liahs/llm-quantization-carbon/blob/main/carbon_phase1_repeats.ipynb)
Fixes the problems above:
- Each config runs in its own process (`bench.py`), with a warmup and then several repeated passes.
- Progress is checkpointed after every repeat, so a Colab disconnect loses at most the repeat in progress. Rerunning the notebook continues from there.
- GSM8K answers are compared numerically.
- Confidence intervals: t-intervals for speed and energy, Wilson intervals for accuracy.
- Comparisons use carbon **per token** as well as per run.
- Validity checks flag any number that shouldn't be quoted.
- GSM8K's `max_new_tokens` was raised from 256 to **512**. In the smoke test (2026-12-12), 50–60% of Qwen's GSM8K answers hit 256 tokens and were cut off before the final number. The original Phase 1 runs used 256, so their GSM8K accuracy is likely understated.

**Status:** GSM8K half done (2026-12-13). MBPP half still to run.

#### GSM8K results (Kaggle T4, n=250, 3 repeats, max_new_tokens=512)

One uninterrupted 8.3 h background run on Kaggle; the validity checks flagged nothing. Raw records: [`data/phase1_gsm8k_kaggle_t4_2026-12-13.jsonl`](data/phase1_gsm8k_kaggle_t4_2026-12-13.jsonl), summary: [`data/phase1_gsm8k_summary.csv`](data/phase1_gsm8k_summary.csv). Grams are per run of 250 questions.

| Model | Precision | Acc. % (95% CI) | Cut off % | tok/s (±95%) | Peak VRAM MB | kWh / run | g CO₂eq NOR | g CO₂eq DEU | mg CO₂eq/token (DEU) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen-1.5B | FP16 | 67.2 (61.2–72.7) | 1.2 | 23.9 ± 0.0 | 2984 | 0.0679 | 1.91 | 22.4 | 0.340 |
| Qwen-1.5B | NF4 | 64.0 (57.9–69.7) | 4.4 | 15.3 ± 0.1 | 1151 | 0.0753 | 2.12 | 24.8 | 0.369 |
| LLaMA-1B | FP16 | 37.2 (31.4–43.3) | 2.8 | 40.8 ± 0.3 | 2408 | 0.0265 | 0.74 | 8.7 | 0.201 |
| LLaMA-1B | NF4 | 39.2 (33.4–45.4) | 0.4 | 26.1 ± 0.8 | 1039 | 0.0286 | 0.80 | 9.4 | 0.226 |

NF4 relative to FP16, same model:

| Model | Speed | Peak VRAM | Accuracy (pts) | Accuracy CIs overlap? | Energy / run | Carbon / token |
|---|---|---|---|---|---|---|
| Qwen-1.5B | −36% | −61% | −3.2 | yes | +11% | +9% |
| LLaMA-1B | −36% | −57% | +2.0 | yes | +8% | +12% |

**What changed compared with the one-shot Phase 1:**
- **The paradox holds, but it is smaller.** NF4 still saves ~60% VRAM and still costs more energy, because it is ~36% slower on the T4. The carbon penalty is **+8–12%**, not +23–28% (old GSM8K rows) or +26–52% (all old rows).
- **No measurable accuracy loss.** Both differences are inside the overlapping 95% intervals.
- **Accuracy was under-counted before.** Qwen FP16 went from 48% to 67%, mostly because the 256-token limit was cutting answers off (now 1–4% are cut off) and because of the string-compare bug. LLaMA FP16 barely changed (37% → 37%).
- **Repeats are very stable.** Greedy decoding gives identical accuracy on every repeat, and speed varies by under 3%. More questions, not more repeats, is what would tighten the accuracy intervals.

**Platform note: compare only within one platform.** Qwen FP16 GSM8K was also completed on a Colab T4 before that session ran out ([`data/phase1_gsm8k_colab_t4_2026-12-12.jsonl`](data/phase1_gsm8k_colab_t4_2026-12-12.jsonl)). Accuracy matched (66.8% vs 67.2%), but the Kaggle T4 was ~15% slower (23.9 vs 28.2 tok/s) and used ~30% more energy (0.068 vs 0.052 kWh). The same "T4" can differ this much between providers (clocks, power limits, host CPU), so absolute grams are platform-specific; the NF4-vs-FP16 ratios above all come from one machine in one run.

### Phase 2: can integer kernels remove the penalty? (`carbon_phase2.ipynb`)
Hypothesis: AWQ (fused 4-bit kernels) or INT8 (the T4 *does* have INT8 tensor cores) should recover the speed, and so the carbon, that NF4 loses.

What happened so far:
- **Only complete 4-way MBPP run (n=257):** FP16 55.3%, NF4 47.5%, **AWQ 57.6%**, INT8 53.7%. AWQ ran at about 22 tok/s. Energy fields are missing, because this run used an older `bench.py`.
- The AWQ GSM8K cell crashed (torch was uninstalled mid-session), so those numbers are invalid.
- The "INT8" test used bitsandbytes `load_in_8bit` (LLM.int8() outlier decomposition), not a true INT8 GEMM. It ran at 5.9 tok/s, so it does **not** test the hypothesis yet.
- The repeat run was interrupted, and only FP16 finished.

**Open:** a proper W8A8 / SmoothQuant INT8 run, AWQ on GSM8K, and an energy-tracked rerun of the 4-way comparison.

---

## Files
| Path | What |
|---|---|
| `bench.py` | Benchmark runner (fp16 / nf4 / int8 / awq; mbpp / gsm8k; NOR + DEU trackers) |
| `carbon.orig.ipynb` → `carbon.ipynb` | Phase 1, original and annotated |
| `carbon_phase1_repeats.ipynb` | Phase 1 redo with repeats |
| `carbon_phase2.ipynb` | Phase 2: AWQ and INT8 |
| `data/` | Raw CodeCarbon logs; Phase 1 redo result records (`phase1_gsm8k_*.jsonl`) and summary (`phase1_gsm8k_summary.csv`) |
| `Dockerfile`, `docker-compose.yml`, `requirements.txt` | Reproducible GPU environment |

## Running
**Colab (T4):** open a notebook, select a T4 GPU, and run the Setup cell.
**Docker (local NVIDIA GPU):** `HF_TOKEN=... docker compose up --build`, which opens JupyterLab on port 8888.
**One benchmark:**
```bash
python bench.py --model Qwen/Qwen2.5-1.5B-Instruct --quant nf4 --task mbpp --n 50 --repeats 3 --out results.jsonl
```
> MBPP runs execute model-generated code. Run them inside the container, not on your host.

## License
[MIT](LICENSE)
