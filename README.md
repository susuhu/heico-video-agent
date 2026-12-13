# HeiCo QA Agent

Can a vision-language model choose more useful surgical video frames after seeing its first evidence? This repository contains the M5 agent used to test that question on HeiCo-FOCUS. **Segment** questions concern a bounded video interval. **Procedure** questions can span an entire operation. The answering model is Qwen with a LoRA adapter trained on frame-level question answering.

M5 plans a search, reads the returned frames, chooses whether to look again, then answers from the accumulated frames. The reference implementation is the December 7, 2026 freeze with the explicit profile `m5-temporal-grammar-v1`. On the full test, the 27B agent scored **39.075% Segment and 20.45% Procedure**. Greedy Uniform-64 scored **48.525% and 21.20%** with the same checkpoint. The research question remains open. [Results and comparison conditions](docs/results.md)

## First ten minutes

From this repository's root, use Python 3.12. The example supplies a synthetic timeline and scripted model replies. It executes the M5 controller and trace verifier on CPU.

```bash
python3.12 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r requirements/cpu.txt
python -m examples.walkthrough runs/first-look
python -m unittest discover -s tests -v
python -m vlm_reasoning.dashboard runs/first-look
```

Open the local address printed by the dashboard. Select `marker-demo`, follow the two retrievals, and inspect the final call. Expected output is `00:00:13 | frames [4, 12] | voluntary_finish`. The trace contains six scripted model calls, two distinct frame IDs, five image presentations and 21 events. Synthetic frame IDs have no corresponding video thumbnails. Use a fresh output directory each time.

## Working with the real agent

1. Read the [architecture walkthrough](docs/architecture.md) to follow the data through one question.
2. Follow [asset provisioning and the one-question quickstart](docs/setup.md) to run M5, Uniform-64 and AKS-64 on the same development request. The score command joins references after inference.
3. Use [HANDOFF.md](HANDOFF.md) for the first investigation, experiment constraints and the archive identifiers. [Source provenance](provenance/README.md) identifies the exact frozen files.

The supported entry point is `python -m handoff --help`. Launch from the repository root. Model runs and scores require separately provisioned assets. The CPU walkthrough is self-contained apart from its two Python dependencies.

[Verification record and remaining checks](docs/verification.md)
