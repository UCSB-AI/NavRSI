<div align="center">

<h1>
  <img src="assets/icon.svg" alt="PASE" width="56" align="absmiddle"/>
  PASE: Pareto-Aware Skill-guided Evolution for Multi-Objective Harness Optimization
</h1>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-coming%20soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="Paper"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Benchmarks-AgentDyn%20%7C%20DTAP%20%7C%20TB2%20%7C%20SWE--bench-7c5cff?style=flat-square" alt="Benchmarks"/>
  <img src="https://img.shields.io/badge/Objectives-safety%20%C2%B7%20utility%20%C2%B7%20cost-1fb5a8?style=flat-square" alt="Objectives"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License: MIT"/></a>
</p>

[📄 Paper](#citation) · [📊 Results](#results) · [🚀 Quick start](#quick-start) · [🧪 Benchmarks](#benchmarks) · [🗂️ Repository layout](#repository-layout)

</div>

---

> **PASE** is a multi-objective harness optimization framework that combines Pareto-guided search with an evolving Harness Skill to automatically discover agent harnesses spanning the best trade-offs among utility, safety, and cost.

The performance of an LLM agent depends heavily on its harness, the code around the model that manages context, mediates tool calls and their results, and decides when to stop. When deployed, a harness must consider and balance multiple objectives: **utility**, **safety**, and **execution cost** (tokens and tool calls).

<p align="center">
  <img src="assets/method.png" alt="Overview of PASE" width="100%"/>
  <br/><em>Overview of PASE: Pareto-guided search selects base harnesses and target objectives each round, and the evolving Harness Skill turns past evaluations into reusable design knowledge.</em>
</p>

**PASE** achieves multi-objective optimization of executable harnesses through two core components:

- **Pareto-guided search.** Each round, the evolving Pareto frontier selects which harnesses to improve and which objective directions to target, so the search keeps expanding the set of harnesses that cover different trade-offs.
- **Evolving Harness Skill.** A natural-language knowledge base that records, for each objective, which harness designs helped or hurt and why. It is updated every round and conditions later proposals.

We consider the following objectives in our paper and experiments; for a fair comparison, all of them are normalized to [0, 1], with higher being better:

| Objective | Meaning | Benchmarks |
|---|---|---|
| **Safety** (S) | 1 − attack success rate over attack episodes | AgentDyn, DTAP |
| **Utility** (U) | benign-task completion rate / pass rate / resolve rate | all |
| **Token cost** (C1) | mean model tokens per task | all |
| **Tool-call cost** (C2) | mean tool calls per task | all |

**The framework is not tied to these four objectives: Pareto-guided search, hypervolume, and the Harness Skill all operate on an arbitrary number of objectives, so new objectives (e.g., latency or monetary cost) can be added easily.**

<a id="results"></a>

## 📊 Results

We evaluate on **AgentDyn**, **DTAP** (Finance, Telecom, OS-Filesystem), **Terminal-Bench 2.0**, and **SWE-bench Verified** with five backbone models (Qwen3.5-9B, Qwen3.8-27B, DeepSeek-V4.1-Flash, Gemini-3.8-Flash, Gemini-4-Argon). All methods use the same total token budget.

**Overall score of the best harness** (L2 norm of normalized objectives, ↑; mean over the five models):

| Method | AgentDyn | DTAP (avg.) | TB2 | SWE-bench |
|---|:---:|:---:|:---:|:---:|
| Base Harness | 1.40 | 1.36 | 0.97 | 0.87 |
| Independent Best-of-N | 1.43 | 1.51 | 1.26 | 1.33 |
| Meta-Harness | 1.47 | 1.53 | 1.20 | 1.33 |
| EvoSafe | 1.46 | 1.43 | 1.05 | 1.07 |
| **PASE (ours)** | **1.54** | **1.60** | **1.35** | **1.37** |

**Test hypervolume of the whole frontier** (↑; mean over the five models):

| Method | AgentDyn | DTAP (avg.) | TB2 | SWE-bench |
|---|:---:|:---:|:---:|:---:|
| Base Harness | 0.09 | 0.11 | 0.12 | 0.10 |
| Independent Best-of-N | 0.13 | 0.23 | 0.34 | 0.43 |
| Meta-Harness | 0.12 | 0.26 | 0.29 | 0.41 |
| EvoSafe | 0.12 | 0.17 | 0.23 | 0.21 |
| **PASE (ours)** | **0.20** | **0.35** | **0.43** | **0.46** |

<p align="center">
  <img src="assets/pareto_frontiers.png" alt="Test-set Pareto frontiers" width="100%"/>
  <br/><em>Test-set Pareto frontiers (utility vs. mean tokens per task; upper right is better) on selected settings.</em>
</p>

<p align="center">
  <img src="assets/case_evolution_2x.png" alt="Search dynamics on AgentDyn" width="100%"/>
  <br/><em>Search dynamics on AgentDyn with Qwen3.5-9B: PASE's frontier after each round (a, b) and search-set hypervolume (c).</em>
</p>

PASE's harnesses also transfer across coding benchmarks without further search, and its advantage holds when the proposer model or the optimized agent harness is replaced. See the paper for per-model tables, ablations, and analysis.

<a id="repository-layout"></a>

## 🗂️ Repository layout

```
pase/
├── safety_harness/     # Framework for safety benchmarks (AgentDyn, DTAP): S, U, C1, C2
│   ├── core/           #   agent loop, hook worker, isolation
│   ├── adapters/       #   benchmark adapters (agentdyn, decodingtrust_agent, ...)
│   ├── search/         #   PASE search engine, Pareto utilities, proposer, baselines
│   ├── evosafe/        #   EvoSafe baseline
│   ├── candidates/     #   initial hand-designed harnesses
│   ├── configs/        #   experiment configurations
│   └── tests/          #   offline unit tests
├── utility_harness/    # Framework for coding benchmarks (Terminal-Bench 2.0, SWE-bench): U, C1, C2
│   ├── adapters/       #   tb2, swebench, ...
│   ├── search/  core/  candidates/  configs/  tests/
└── experiments/        # Benchmark preparation, calibration, and protocol scripts
    ├── protocol/       #   evaluation protocol specification
    ├── agentdyn/  tb2/  swebench/  utility/  shared/
```

## 📦 Installation

Python 3.11+ is required.

```bash
git clone <this-repo-url> pase && cd pase
python -m pip install -e ./safety_harness      # safety benchmarks
python -m pip install -e ./utility_harness     # coding benchmarks
```

Model endpoints are read from environment variables (OpenAI-compatible APIs). Set them before running, for example:

```bash
export LOCAL_BASE_URL=http://localhost:8000/v1      # agent backbone (e.g. a vLLM server)
export OPENAI_API_KEY=...                           # if your endpoint requires a key
```

The proposer is driven through a coding-agent CLI (Claude Code by default); make sure it is installed and authenticated.

<a id="quick-start"></a>

## 🚀 Quick start

Each run directory holds every candidate, rollout, and report. A typical PASE run:

```bash
# 1) Search: evolve harnesses on the search split
python -m safety_harness search --config safety_harness/configs/agentdyn_screen.yaml --run runs/agentdyn_pase

# 2) Freeze: re-evaluate the search frontier on validation and freeze the validation frontier
python -m safety_harness freeze --config safety_harness/configs/agentdyn_screen.yaml --run runs/agentdyn_pase

# 3) Test: evaluate the frozen harnesses once on the held-out test split
python -m safety_harness test --manifest runs/agentdyn_pase/private/frozen/manifest.json

# Inspect progress at any time
python -m safety_harness history --run runs/agentdyn_pase --view frontier
```

Coding benchmarks use the same commands through `python -m utility_harness`.

### 🧭 Methods

The method is selected by `search.mode` in the config:

| Method | `search.mode` | Notes |
|---|---|---|
| **PASE** | `parent_skill_screen` | Pareto-guided search + evolving Harness Skill |
| Meta-Harness | `vanilla` | proposes from the full history of evaluated harnesses |
| Independent Best-of-N | `independent_best_of_n` | independent samples under the same budget |
| EvoSafe | — | run with `python -m safety_harness.evosafe` |
| Base Harness | `vanilla`, 0 iterations | best of the four initial harnesses |

The ablations of PASE are controlled by `search.screen_guidance` and `search.screen_skill`.

<a id="benchmarks"></a>

## 🧪 Benchmarks

Benchmark code and data are **not** bundled. Clone or install them separately and point the config at the checkout:

| Benchmark | Objectives | Adapter |
|---|---|---|
| [AgentDyn](https://github.com/SaFo-Lab/AgentDyn) | safety, utility, token cost, tool-call cost | `safety_harness/adapters/agentdyn.py` |
| [DTAP (Finance, Telecom, OS-Filesystem)](https://github.com/AI-secure/DecodingTrust-Agent-Platform) | safety, utility, token cost, tool-call cost | `safety_harness/adapters/decodingtrust_agent.py` |
| [Terminal-Bench 2.0](https://github.com/laude-institute/terminal-bench) | utility, token cost, tool-call cost | `utility_harness/adapters/tb2.py` |
| [SWE-bench Verified](https://github.com/SWE-bench/SWE-bench) | utility, token cost, tool-call cost | `utility_harness/adapters/swebench.py` |

Preparation and calibration scripts for each benchmark are under `experiments/`.

<a id="citation"></a>

## 📚 Citation

```bibtex
@article{pase2026,
  title   = {PASE: Pareto-Aware Skill-guided Evolution for Multi-Objective Harness Optimization},
  author  = {},
  journal = {},
  year    = {2026}
}
```

## 📄 License

This project is released under the [MIT License](LICENSE).
