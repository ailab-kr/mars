<div align="center">

# MARS

### Memory-Augmented Reasoning & Search

**A local LLM that studies an organisation's documents — then searches smarter, knows when the evidence is enough, and answers with citations.**

[한국어](README.ko.md) · [Status](docs/STATUS.md) · [Results](docs/RESULTS.md) · [Experience log](docs/EXPERIENCE.md) · [Lessons](docs/LESSONS.md)

![status](https://img.shields.io/badge/status-paused%20(2026--12--12)-orange)
![model](https://img.shields.io/badge/base-Qwen4--35B--A3B-blue)
![hardware](https://img.shields.io/badge/hardware-2×%20RTX%205070%20Ti%2016GB-76B900)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

</div>

---

## Why MARS?

Retrieval-augmented generation (RAG) is unavoidable in practice: values change, documents get revised, and answers must be traceable.
But a plain RAG pipeline is *naive* about the organisation it serves — it does not know the vocabulary, where things live, or when it has found enough.

MARS explores **"advanced RAG + α"**: the model first *studies* an organisation's documents with self-generated, self-verified training data (QLoRA),
and that internal knowledge is then used to make retrieval better — not to replace it.

| Component | What the studied model contributes |
|---|---|
| **α1 Organisation map** | Knows which document holds what, the internal vocabulary, the structure |
| **α2 Memory-guided queries** | Rewrites vague questions into the organisation's own terms |
| **α3 Draft + verify** | Drafts from memory, then checks against retrieved text (retrieved text always wins) |
| **α4 Evidence selection** | Picks the passages that actually support the answer |
| **α5 Stop & confidence** | Decides: answer / search more / not in the documents — and how sure it is |

```mermaid
flowchart LR
    D[Org documents] --> S[Self-study<br/>generate · verify · QLoRA]
    S --> M[(Studied model<br/>map · vocabulary)]
    Q[Question] --> M
    M -->|better queries| R[Retriever<br/>BM25 / dense]
    R --> E[Evidence]
    E --> J{Judge<br/>enough?}
    J -->|search more| M
    J -->|not found| N[“Not in the documents”]
    J -->|answer| A[Answer + citations]
```

## What we have learned so far

All numbers are on **30 fictional organisations** (240 synthetic Korean documents; 15 studied, 15 held-out controls), graded by an audited
automatic grader (v2.2, 92.9 % agreement with 420 human labels). Pre-registered criteria, organisation-pair confidence intervals.

| Finding | Evidence | Confidence |
|---|---|---|
| Self-study **does store facts** in the model | Closed-book accuracy on studied orgs 4.1 % → **17.7 %**; held-out orgs unchanged (3.8 → 3.5 %) | confirmed |
| **More data and coverage help** | P7 (19,912 items, 3 epochs) vs previous best: **+5.4 pp [2.3, 8.5]** — passed its pre-registered bar | confirmed |
| Accuracy is **not saturated at 3 epochs**; drift comes in the last epoch | 7.4 → 13.8 → 17.7 %; out-of-domain drift concentrated in epoch 3 (+1.1 % total) | confirmed |
| **Swapping formats at equal budget does not help** | 4 independent screens (paraphrase, explain/link, both…) — all ≤ 0 | confirmed |
| **"Why" understanding barely moves** | why-type questions +0.7 pp | confirmed |
| Self-generated items: **values are right, reasons are often invented** | 260-item audit: 0 value errors; strict accuracy of reasons 32–70 % | audited sample |

**Honest limits.** Absolute closed-book accuracy is low (17.7 %) — which is exactly why MARS targets *retrieval support* rather than
memorisation. Synthetic organisations only; one seed; the confirmation set was re-used. The retrieval (R0) and stop-judgment (R1)
experiments are built and pre-registered but **have not been run yet**. Details: [docs/RESULTS.md](docs/RESULTS.md).

## Training a 35B MoE on two 16 GB consumer GPUs

| | |
|---|---|
| Model | Qwen4-35B-A3B (MoE, ~3B active), QLoRA r16 / α32, NF4 experts + bf16 dense |
| Hardware | 2× RTX 5070 Ti 16 GB (layer split, no NVLink), 64 GB RAM, Windows 11 + WSL2 |
| Throughput | ~5.3 s/step (mb 8, bs 16) → 20k items × 3 epochs in **5.5–7 h**, peak ~14 GiB per card |
| Biggest wins | transformers 5.24 → 5.27 vectorised QSA indexer (**11.9×**), sorted grouped-GEMM experts (**2.6×**), cached KL anchor (54 → 91 tok/s) |
| Safety | 20-step preflight on the longest batch, 15.0 GiB cap, 15,872 MiB watchdog, per-epoch checkpoints |
| One GPU? | Experts offloaded to pinned RAM: 2.3–2.7× slower, identical loss curve |

Full write-up: [docs/EXPERIENCE.md](docs/EXPERIENCE.md) · hardware guide: [docs/HARDWARE.md](docs/HARDWARE.md).

## Quick start

```bash
git clone https://github.com/ailab-kr/mars.git && cd mars
source setup/env.sh                 # paths via MARS_ROOT / MARS_RUNS / MARS_MODELS (defaults work on the original box)
python setup/check_env.py           # versions, paths, models, disk
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py   # CPU smoke tests — no GPU needed
```

Requirements for training: NVIDIA GPU(s) with ≥ 16 GB each (2 recommended), 64 GB RAM, CUDA 12.8+/13, Python 3.12+,
`transformers 5.27`, `causal-conv1d 1.7.0`, `flash-linear-attention 0.6.0` — exact pins in [setup/](setup/).

```bash
# train (two GPUs, layer split)
mpy q4_lora.py train --dense_bf16 --mb 8 --bs 16 --anchor_cache 32 --no_pad_mask \
    --preflight 20 --preflight_mb_fallback 4 --save_epochs --data <items.jsonl> --tag <name>
```

Long runs are chained with watchdog/HOLD/DONE templates in [runs/](runs/).

## Repository layout

```
mars/train/       35B QLoRA trainer & loader (q4_lora.py), preflight, stage drivers (P6–P8)
mars/data/        self-study item generation & verification (facts, paraphrase, explain/link, update/trap)
mars/eval/        grader v2.2, closed-book eval, R1 stop/sufficiency set + runner
mars/retrieval/   R0 query/draft → evidence (custom BM25), memory-map experiments
data/synth/       240 synthetic organisation documents + generator (no test questions or answers)
runs/             GPU chain templates (watchdog, preflight, HOLD/DONE)
setup/            exact environment, env.sh, check_env.py
tests/            CPU smoke tests
tools/            Basalt inference-engine benchmark (service-side, prepared)
docs/             status, results, experience, lessons, pre-registrations, strategy (mostly Korean)
```

## Roadmap

- [x] P3–P7 Self-study pipeline, grader audit, scale-up (+5.4 pp)
- [x] P8 Epochs (keep 3), same-budget formats (no winner)
- [ ] P8 Additive fusion F vs volume control F-vol — *stopped mid-training*
- [ ] **P9 R0** — does a studied model retrieve better? (pre-registered: passage Recall@5 +3 pp)
- [ ] **P9 R1** — stop/sufficiency judgment on 600 situations (sufficient · partial · missed · unanswerable · stale conflict)
- [ ] MARS week 1 — train the judgment (α5); week 2 — organisation map + search loop vs. a strong RAG baseline
- [ ] Real documents (with approval), continual study, unattended self-study

Restart guide: [docs/STATUS.md](docs/STATUS.md).

## Research principles

- **Pre-register** every experiment before seeing results; decide only by the registered rule.
- **Audit the grader first** — a wrong scorer silently invents results (our first grader was replaced after a human-label audit).
- **Sealed evaluation data never enters the repo**, the generator, or any external service.
- Every training text must be synthetic or cleared for release (see [docs/DATA.md](docs/DATA.md)).

## Citation

```bibtex
@misc{mars2026,
  title  = {MARS: Memory-Augmented Reasoning and Search for Organisation-Aware RAG},
  author = {unamedkr and AI Lab (ailab-kr)},
  year   = {2026},
  url    = {https://github.com/ailab-kr/mars}
}
```

## License

Code and documentation are released under the [Apache License 2.0](LICENSE).

Base model weights (Qwen4-35B-A3B) are not included and are subject to their own license.
The synthetic corpus in `data/synth/` was generated for this project and contains no real organisations.

## Acknowledgements

Built on Qwen4, Hugging Face Transformers, bitsandbytes, flash-linear-attention, causal-conv1d, vLLM and llama.cpp.
Upstream fixes from this work: [LLVM #246644](https://github.com/llvm/llvm-project/pull/246644), [unsloth-zoo #3378](https://github.com/unslothai/unsloth-zoo/pull/3378).
