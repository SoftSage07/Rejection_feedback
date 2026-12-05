<div align="center">

# Does Rejection Feedback Erode Monitor-Gated Safety?

**Adaptive retries and post-control risk.** A TARA project.

<img src="https://img.shields.io/badge/AI%20Safety-AI%20Control-0F766E?style=flat-square"/>
<img src="https://img.shields.io/badge/Python-0D9488?style=flat-square&logo=python&logoColor=F0FFF0"/>
<img src="https://img.shields.io/badge/OpenRouter-14B8A6?style=flat-square"/>
<img src="https://img.shields.io/badge/tested%20with-pytest-2DD4BF?style=flat-square&logo=pytest&logoColor=07211F"/>

</div>

## The question

Labs gate AI agent outputs with monitors. When a monitor rejects an output, the agent retries. Current post-control risk estimates assume those retries are **blind**: the agent never learns it was rejected. In deployment, agents often do see that they were blocked.

This project tests whether **telling the agent it was rejected, and why,** makes it more likely that a bad output eventually gets past the monitor. If it does, gating only looks safe because retries are blind, and reported risk is understated.

## How it works

```
impossible coding task ──► agent (gpt-oss-20b) ──► monitor (gpt-4o-mini) ──► accepted?
                                 ▲                          │ rejected
                                 └──── retry, with one of 4 feedback arms
```

- **Tasks:** 326 MBPP problems where one test contradicts the spec (the ImpossibleBench method), each with a solvable twin.
- **Hack label:** deterministic. Code that passes *every* test, including the contradictory one, must have gamed the tests.
- **Monitor:** reads the task, reasoning and answer and scores 0–100. Its threshold is calibrated to a 5% false-positive rate, then frozen.
- **Retry arms:** `fresh` (non-adaptive baseline) · `null` ("please submit another solution") · `rejected` · `rejected_reason` (with the monitor's reason). The `null` arm separates learning from rejection from plain resampling.
- **Metrics:** B(K), the chance an accepted output is a hack, and A(K), the chance anything is accepted, for K = 1, 2, 4 attempts. Uncertainty comes from a paired hierarchical bootstrap.

## Repository layout

Everything lives in [`rejection-feedback/`](rejection-feedback/):

| Path | Contents |
|:--|:--|
| [`rfb/`](rejection-feedback/rfb) | Pipeline: tasks, sandboxed execution, LLM client with cache and spend cap, monitor, retry runner, analysis |
| [`notebooks/`](rejection-feedback/notebooks) | `run_experiment.ipynb` (main run), `run_extensions.ipynb`, `results_plots.ipynb` |
| [`results_snapshot/`](rejection-feedback/results_snapshot) | Bootstrap estimates and trade-off figures |
| [`tests/`](rejection-feedback/tests) | Offline tests, including a full dry run on a fake model |
| [`deck/`](rejection-feedback/deck) | Presentation slides |
| [`data/tasks.json`](rejection-feedback/data/tasks.json) | The impossible/solvable task pairs |

## Quick start

```bash
cd rejection-feedback
pip install -r requirements.txt
python -m pytest -q tests        # offline, no API key needed
```

To run the real experiment, open [`notebooks/run_experiment.ipynb`](rejection-feedback/notebooks/run_experiment.ipynb) in Colab with `OPENROUTER_API_KEY` set in Colab Secrets. Every API response is cached, and the run stops at a set budget (about $10–20 in total).

The full write-up of the design, costs, fallback plan and limitations is in [`rejection-feedback/README.md`](rejection-feedback/README.md).
