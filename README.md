<div align="center">

# Scanning

### Teach a language model *where* information lives, not just what it says.

**Scan → Map → Fetch** — a local model keeps skimming your documents, records and company knowledge,
maintains its own map of what is where, and answers by fetching the source.

[한국어](README.ko.md) · [Status](docs/STATUS.md) · [Results](docs/RESULTS.md) · [Pre-registrations](docs/PREREGISTRATIONS.md) · [Lessons](docs/LESSONS.md) · [Inference engine: Hexa](https://github.com/ailab-kr/hexa)

![stage](https://img.shields.io/badge/stage-research%20preview-8A2BE2)
![model](https://img.shields.io/badge/base-Qwen4--35B--A3B-blue)
![hardware](https://img.shields.io/badge/runs%20on-2×%2016GB%20consumer%20GPUs-76B900)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

</div>

---

## The idea in one paragraph

A good colleague does not memorise every number in every document. They know **which document, which section, which team, and which
version** holds the answer — and they go and look. *Scanning* (named after the reading skill: skimming a text to locate the information
you need) is a learning method that gives a language model the same habit. The model continuously scans a changing body of material,
keeps a **self-organised, inspectable map** of where things are, and at question time uses that map to fetch the source and answer
with citations — or to say plainly that the material does not contain the answer.

## Why not just RAG, long context, or fine-tuning?

| Approach | What the model knows | Weakness |
|---|---|---|
| Plain RAG | Nothing about your organisation; it searches blind | Vague questions miss; internal names and jargon are unknown; no sense of "enough evidence" |
| Long context | Whatever fits in the window this time | Cost grows with every question; does not scale to years of records |
| Fine-tuning on facts | Fact values, frozen at training time | Values go stale; recall is unreliable; the model confidently invents |
| **Scanning** | **Where things are** — documents, sections, owners, as-of dates, internal vocabulary | The map must be kept fresh — which is exactly what the method is about |

Locations change far more slowly than values, are cheap to verify (open the document and check), and a wrong location is
recoverable while a wrong value is silently wrong. **The source of truth always stays outside the model.**

## How it works

```mermaid
flowchart LR
    subgraph Scan["① Scan — continuous"]
      S1[New / changed / removed<br/>documents & records]
    end
    subgraph Map["② Map — self-organised"]
      M1[(Location map<br/>doc · section · owner · as-of · aliases)]
      M2[Model studies the map<br/>short idle-time updates]
    end
    subgraph Fetch["③ Fetch — at question time"]
      F1[Question] --> F2[Model: where should I look?]
      F2 --> F3[Retrieve source passages]
      F3 --> F4{Enough evidence?}
      F4 -->|yes| F5[Answer + citations]
      F4 -->|no| F2
      F4 -->|not in the material| F6["Not found — say so"]
    end
    S1 --> M1 --> M2 --> F2
```

| Stage | What happens | Output |
|---|---|---|
| **Scan** | Detects additions, edits and deletions across documents, notes, records and systems; only the delta is processed | Change set |
| **Map** | The model writes and maintains a location map: what each document covers, where inside it, who owns it, as of when, and what people call it. The map is a readable artefact — humans can inspect and correct it | Versioned map + a lightweight adapter that has studied it |
| **Fetch** | The model turns a question into "where to look", retrieves the source, checks sufficiency, and answers with citations — or abstains | Grounded answer |

### Design principles

1. **Locations over values.** The model learns *where*, the documents supply *what*.
2. **Source wins.** Retrieved text always overrides the model's memory.
3. **Inspectable map.** The map is data you can read, diff and fix — not only weights.
4. **Incremental by default.** Material changes daily; the method re-scans deltas instead of retraining from scratch.
5. **Knows when to stop.** Answering, searching further and saying "not in the material" are first-class outcomes.
6. **Local and private.** Runs on consumer GPUs; organisational data never has to leave the machine.
7. **Objective grading first.** Every claim is measured by a pre-registered, audited, mostly exact-match grader.

## Evaluation: small problems, exact graders

Scanning is evaluated as a ladder of narrow abilities, each with an objective grader, so that a failure points to a single cause.

| Test | Question asked | Grading |
|---|---|---|
| **Where** | Which document (and section) holds this? | Exact document / section ID |
| **Fresh** | After the material changed, is the location still right? | Exact ID against the new version |
| **Fetch** | Does the model's search find the supporting passage? | Recall@k on gold passages |
| **Ground** | Is the answer supported by the fetched source? | Typed value match + citation check |
| **Abstain** | Does it say "not in the material" when that is true? | Exact outcome label |
| **Stop** | Does it stop searching at the right time — not too early, not too late? | Outcome label per evidence state |

## Results so far

Synthetic benchmark of **30 fictional organisations** (240 Korean documents; 15 studied, 15 held-out controls). All criteria were
pre-registered; intervals are organisation-paired bootstrap 95 % CIs.

| Finding | Evidence | Status |
|---|---|---|
| A studied model **writes better search queries** for its organisation | Passage Recall@5 **+5.6 pp [+3.6, +7.8]** over the same model unstudied (bar: +3 pp) | ✅ pre-registered success |
| Memorising **fact values is unreliable** | Strict recall on studied facts 31.4 %; 34.8 % confidently wrong. On unstudied orgs 92.8 % invented, 0 % abstentions | ✅ measured — motivates *Scanning* |
| Fact-studying **does not teach when to stop** | Premature-stop rate +65 pp, task success −27.2 pp vs. baseline | ❌ pre-registered criterion not met |
| Training can be **2.4× faster at equal quality** | Unsloth NVFP4 path: 1.9 s/step; quality −0.4 pp [−2.8, +1.9] vs. QLoRA | ✅ adopted as default |
| Studied model **transfers to a fast engine** without loss | Hexa/Basalt pack: −0.8 pp [−2.4, +0.8]; ~220 tok/s on one 16 GB GPU | ✅ |
| Our numeric grader is **trustworthy** | Grader v3 agrees with human labels on 98.5 % of 136 rows | ✅ audited |

**Honest limits.** Synthetic organisations only, single seed, Korean only. The *Where* / *Fresh* tests — the core of Scanning — are the
next experiments and have no results yet. Full details: [docs/RESULTS.md](docs/RESULTS.md).

## Roadmap

- [x] Self-study pipeline, audited graders, 35B training on 2× 16 GB GPUs
- [x] Retrieval support (R0) — passed · Stop judgment (R1) — failed, diagnosed
- [x] Fast training path (Unsloth NVFP4) and fast serving path ([Hexa](https://github.com/ailab-kr/hexa)), with deterministic decoding for reproducible evals
- [ ] **Where** — location recall baseline vs. studied model
- [ ] **Map** — model-written, human-readable location map; study the map instead of the facts
- [ ] **Fresh** — incremental re-scan after document edits; measure staleness and update cost
- [ ] **Abstain / Stop** — train "not in the material" and sufficiency as separate, small targets
- [ ] Personal-records track (notes, mail, files) alongside the organisation track
- [ ] Public benchmark release: synthetic organisations with versioned edits and exact location labels

## Quick start

```bash
git clone https://github.com/ailab-kr/scanning.git && cd scanning
source setup/env.sh                 # paths via MARS_ROOT / MARS_RUNS / MARS_MODELS
python setup/check_env.py           # versions, paths, models, disk
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py   # CPU smoke tests — no GPU needed
```

Training needs NVIDIA GPU(s) with ≥ 16 GB each (2 recommended), 64 GB RAM, CUDA 12.8+/13 and Python 3.12+.
Exact pins are in [setup/](setup/); long runs use the watchdog / HOLD / DONE templates in [runs/](runs/).
Hardware and speed notes: [docs/HARDWARE.md](docs/HARDWARE.md) · [docs/EXPERIENCE.md](docs/EXPERIENCE.md).

> The Python package and environment variables still use the project's former name (`mars/`, `MARS_*`); they will be renamed in a
> separate, compatibility-preserving change.

## Repository layout

```
mars/train/       35B LoRA trainers (QLoRA, Unsloth NVFP4), preflight, stage drivers
mars/data/        item generation & verification from documents
mars/eval/        graders (v2.2 free text, v3 typed numeric), closed-book, stop/sufficiency runners
mars/retrieval/   query → evidence (custom BM25), map experiments
data/synth/       240 synthetic organisation documents + generator (no test questions or answers)
runs/             GPU chain templates (watchdog, preflight, HOLD/DONE)
setup/            exact environment, env.sh, check_env.py
tests/            CPU smoke tests
docs/             status, results, lessons, pre-registrations, strategy (mostly Korean)
```

## Research principles

- **Pre-register** every experiment; decide only by the registered rule.
- **Audit the grader before trusting a result** — our first grader was replaced after a human-label audit.
- **Sealed evaluation data never enters the repo**, the generators, or any external service.
- Every training text must be synthetic or cleared for release ([docs/DATA.md](docs/DATA.md)).
- Every result, including failures, is recorded in a public training ledger.

## Citation

```bibtex
@misc{scanning2026,
  title  = {Scanning: Teaching Language Models Where Information Lives},
  author = {unamedkr and AI Lab (ailab-kr)},
  year   = {2026},
  url    = {https://github.com/ailab-kr/scanning}
}
```

## License

Code and documentation: [Apache License 2.0](LICENSE). Base model weights (Qwen4-35B-A3B) are not included and follow their own license.
The synthetic corpus in `data/synth/` contains no real organisations.

## Acknowledgements

Built on Qwen4, Hugging Face Transformers, Unsloth, bitsandbytes, flash-linear-attention, causal-conv1d and the Basalt inference engine.
Upstream fixes from this work: [LLVM #246644](https://github.com/llvm/llvm-project/pull/246644),
[unsloth-zoo #3378](https://github.com/unslothai/unsloth-zoo/pull/3378), [unsloth #23149](https://github.com/unslothai/unsloth/pull/23149).
