"""Benchmark runner (reconstructed; the original only lived on the Colab disk) with repeats.
One process = one model load; it does a warmup, then --repeats full passes.
Each pass has its own NOR + DEU CodeCarbon trackers running over the same measured energy.

Usage: python bench.py --model Qwen/Qwen2.5-1.5B-Instruct --quant {fp16,nf4,int8,awq} \
         --task {mbpp,gsm8k} --n 50 --repeats 3 [--out results.jsonl]
"""
import argparse, json, os, re, time, warnings
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from codecarbon import OfflineEmissionsTracker

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--quant", choices=["fp16", "nf4", "int8", "awq"], default="fp16")
ap.add_argument("--awq_id")
ap.add_argument("--task", choices=["mbpp", "gsm8k"], default="mbpp")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--warmup", type=int, default=2, help="untimed generations before measuring")
ap.add_argument("--max_new_tokens", type=int)
ap.add_argument("--country", default="NOR")
ap.add_argument("--country2", default="DEU")
ap.add_argument("--out", help="append the result JSON line to this file")
args = ap.parse_args()
MAXTOK = args.max_new_tokens or (300 if args.task == "mbpp" else 512)  # 256 cut off 50-60% of GSM8K answers

cuda = torch.cuda.is_available()
if args.quant != "fp16" and not cuda:
    raise SystemExit("nf4/int8/awq need an NVIDIA GPU (CUDA).")
dtype = torch.float16 if cuda else torch.float32  # CPU fallback: fp32 baseline only

mid = args.awq_id if args.quant == "awq" else args.model
tok = AutoTokenizer.from_pretrained(mid)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id

if args.quant == "awq":
    from awq import AutoAWQForCausalLM
    model = AutoAWQForCausalLM.from_quantized(mid, fuse_layers=False, safetensors=True)
elif args.quant == "nf4":
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=cfg, device_map="auto")
elif args.quant == "int8":
    model = AutoModelForCausalLM.from_pretrained(
        mid, quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0),
        torch_dtype=torch.float16, device_map="auto")
else:
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype, device_map="auto" if cuda else None)
device = "cuda" if cuda else "cpu"

def code_of(text):
    m = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()

def passes(code, tests):
    scope = {}
    try:  # WARNING: exec() of model output is unsandboxed - run inside the Docker container
        exec(code, scope)
        for t in tests:
            exec(t, scope)
        return True
    except Exception:
        return False

def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None

if args.task == "mbpp":
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=f"test[:{args.n}]")
else:
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n}]")
ds = list(ds)
args.n = len(ds)  # the split may be shorter than requested

def build(s):
    if args.task == "mbpp":
        user = (f"Task: {s['prompt']}\nYour code must satisfy assertions like: {s['test_list'][0]}\n"
                "Write only the self-contained function.")
        sys_ = ("You are an expert Python programmer. Write a clean Python function. Return ONLY "
                "executable Python code inside ```python and ``` blocks without commentary.")
    else:
        user, sys_ = s["question"], ("You are a helpful assistant. Solve the math problem step by step. "
                                     "Conclude your response with the final number.")
    return tok.apply_chat_template([{"role": "system", "content": sys_}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)

def generate(s):
    inputs = tok(build(s), return_tensors="pt").to(device)
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAXTOK, do_sample=False, pad_token_id=tok.pad_token_id)
    if cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen = out[0][inputs.input_ids.shape[-1]:]
    return gen, tok.decode(gen, skip_special_tokens=True), dt

def correct(s, text):
    if args.task == "mbpp":
        return passes(code_of(text), ([s["test_setup_code"]] if s.get("test_setup_code") else []) + s["test_list"])
    truth = num(re.search(r"####\s*(-?[\d,\.]+)", s["answer"]).group(1))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return bool(nums) and num(nums[-1]) == truth  # numeric (not string) comparison

for s in ds[: args.warmup]:  # untimed: CUDA init, kernel autotune, caches
    generate(s)

def energy_of(t):
    d = getattr(t, "final_emissions_data", None)
    return getattr(d, "energy_consumed", None)

# Checkpoint after every repeat, so a disconnect loses at most the repeat in progress.
# The partial file sits next to --out and is keyed on everything that makes repeats comparable.
partial = None
runs = []
if args.out:
    from pathlib import Path
    slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{args.model}_{args.quant}_{args.task}_n{args.n}_tok{MAXTOK}")
    partial = Path(args.out).parent / f".partial_{slug}.json"
    if partial.exists():
        runs = json.loads(partial.read_text())[: args.repeats]
        print(f"resuming: {len(runs)}/{args.repeats} repeats already done ({partial.name})", flush=True)

def checkpoint():
    if partial:
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(runs))
        os.replace(tmp, partial)

for r in range(len(runs), args.repeats):
    t1 = OfflineEmissionsTracker(country_iso_code=args.country, log_level="error", save_to_file=False,
                                 allow_multiple_runs=True)
    t2 = OfflineEmissionsTracker(country_iso_code=args.country2, log_level="error", save_to_file=False,
                                 allow_multiple_runs=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t1.start(); t2.start()
    ok = ntok = trunc = 0
    secs = 0.0
    for i, s in enumerate(ds):
        gen, text, dt = generate(s)
        secs += dt
        ntok += len(gen)
        trunc += int(len(gen) >= MAXTOK)  # hit the cap -> answer may be cut off
        ok += bool(correct(s, text))
        if (i + 1) % 25 == 0:
            print(f"rep {r+1}/{args.repeats} {i+1}/{args.n} acc={ok/(i+1):.3f} tok/s={ntok/secs:.2f}", flush=True)
    e1, e2 = t1.stop(), t2.stop()
    runs.append({"accuracy": ok / args.n, "correct": ok, "tok_per_s": ntok / secs, "gen_tokens": ntok,
                 "gen_seconds": secs, "truncated": trunc,
                 "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
                 "energy_kwh": energy_of(t1),
                 f"emissions_g_{args.country}": e1 * 1000, f"emissions_g_{args.country2}": e2 * 1000,
                 "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    checkpoint()
    print(f"saved repeat {r+1}/{args.repeats}", flush=True)

mean = lambda k: sum(x[k] for x in runs) / len(runs)
result = {"model": args.model, "quant": args.quant, "task": args.task, "n": args.n, "repeats": args.repeats,
          "max_new_tokens": MAXTOK, "runs": runs, "accuracy": mean("accuracy"), "tok_per_s": mean("tok_per_s"),
          "peak_vram_mb": runs[-1]["peak_vram_mb"], "emissions_g": mean(f"emissions_g_{args.country}"),
          "country": args.country, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu"}
print(json.dumps(result))
if args.out:
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
    if partial and partial.exists():
        partial.unlink()  # the config is complete; its checkpoint is no longer needed
