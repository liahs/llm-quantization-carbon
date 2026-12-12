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

**Status:** smoke test passed on a Colab T4 (2026-12-12); the full run (n=250/257, 3 repeats) is in progress.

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
| `data/` | Raw CodeCarbon logs |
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
