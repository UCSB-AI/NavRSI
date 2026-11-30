<div align="center">

<img src="assets/logo.svg" alt="PASE logo" width="460"/>

### Multi-objective harness optimization for LLM agents

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-coming%20soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="Paper"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Benchmarks-AgentDyn%20%7C%20DTAP%20%7C%20TB2%20%7C%20SWE--bench-7c5cff?style=flat-square" alt="Benchmarks"/>
  <img src="https://img.shields.io/badge/Objectives-safety%20%C2%B7%20utility%20%C2%B7%20cost-1fb5a8?style=flat-square" alt="Objectives"/>
  <img src="https://img.shields.io/badge/License-TBD-lightgrey?style=flat-square" alt="License"/>
</p>

[📄 Paper](#citation) · [🚀 Quick start](#quick-start) · [🧪 Benchmarks](#benchmarks) · [🗂️ Repository layout](#repository-layout)

</div>

---

The performance of an LLM agent depends heavily on its **harness**, the code around the model that manages context, mediates tool calls and their results, and decides when to stop. A good harness must balance competing objectives such as **utility**, **safety**, and **execution cost** (tokens and tool calls).

**PASE** optimizes executable harnesses for a fixed model with two components:

- **Pareto-guided search.** Each round, the evolving Pareto frontier selects which harnesses to improve and which objective directions to target, so the search keeps expanding the set of harnesses that cover different trade-offs.
- **Evolving Harness Skill.** A natural-language knowledge base that records, for each objective, which harness designs helped or hurt and why. It is updated every round and conditions later proposals.

All methods in this repository share the same initial harnesses and the same **total optimization token budget**, and are evaluated with the same search → validation → frozen test protocol.

## ✨ Highlights

- Optimizes harness **code** (hooks around the agent loop), not just prompts.
- Supports 3–4 objectives per benchmark: safety, utility, token cost, tool-call cost.
- Includes baselines under the same budget: **Meta-Harness**, **EvoSafe**, **Independent Best-of-N**, and the hand-designed **Base Harness**.
- Strict protocol: search on the search split, filter on validation, test the frozen frontier once on held-out data.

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
| AgentDyn | S, U, C1, C2 | `safety_harness/adapters/agentdyn.py` |
| DTAP (Finance, Telecom, OS-Filesystem) | S, U, C1, C2 | `safety_harness/adapters/decodingtrust_agent.py` |
| Terminal-Bench 2.0 | U, C1, C2 | `utility_harness/adapters/tb2.py` |
| SWE-bench Verified | U, C1, C2 | `utility_harness/adapters/swebench.py` |

Preparation and calibration scripts for each benchmark are under `experiments/`.

## ✅ Tests

```bash
python -m unittest discover -s safety_harness/tests
python -m unittest discover -s utility_harness/tests
```

Tests are offline (scripted models, temporary directories). A few tests are skipped or fail unless a benchmark checkout (e.g. AgentDyn) is available locally.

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

TBD.
