# Verified Numerics from Natural Language

Code and data for *Verified Numerics from Natural Language: Teaching a Small Language Model to Write
Groundwater-Flow Solvers* (B. Guo and H. Du, University of Minnesota), submitted.

![From an English problem statement to a verified finite-volume solver](docs/figures/example.png)

*A training problem in plain English (a), the start of its programmatically rendered solver (b), the head field it
computes (c), and the two-grid check (d). The correct scheme converges at order 2.00 and is kept; arithmetic face
averaging (order 1.00) and a flipped source sign (order 0.00, error 2.7) are rejected.*

A small open model learns to write correct solvers from plain-English problem statements when it is trained on
cheap, programmatically generated and numerically verified data. For two-dimensional steady Darcy flow with
heterogeneous and anisotropic conductivity, wells and mixed boundary conditions, a generator produces problems with
second-order finite-volume solvers, and a convergence verifier runs every solver on two grids and checks its error
and observed order. On 2000 correct and 1857 mutant runs the verifier rejects no correct solver and accepts 0.5% of
mutants, where execution and mass-balance checks accept over 94%. Qwen3-8B fine-tuned on 2000 verified solvers
passes 99.7% of in-distribution and 99.8% of held-out-combination test problems, level with GPT-6.2 Sol, in one
local pass of about 1000 tokens. Minimal pairs that change one physical fact in the wording (PSGB) show what the
trained model still misreads: it solves both problems of 45% of pairs. Replacing a quarter of the training problems
by paraphrases and minimal pairs raises this to 87% with no loss of test accuracy. Corrupted training targets show
which generator errors the verifier must catch.

## Results

Strict pass@1 (%) on test-ID and test-OOD (200 problems each; OOD problems combine features never seen together in
training), paraphrased OOD (154) and 30 hand-written problems, with mean generated tokens on test-ID. ID and OOD of
the fine-tuned code model are the mean over three seeds; the other fine-tuned entries are seed 0.

| Model | Setting | ID | OOD | Paraphrased OOD | Hand-written | Tokens |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | code, 0-shot | 0.0 | 0.0 | 0.0 | – | 2585 |
| Qwen3-8B | code, 2-shot | 73.5 | 66.5 | 39.6 | 43.3 | 1194 |
| Qwen3-32B | code, 2-shot | 75.5 | 66.5 | 57.8 | 63.3 | 1184 |
| GPT-6.2 Sol | code, 2-shot | 100.0 | 99.5 | 99.4 | 93.3 | 1110 |
| Qwen3-8B | code, fine-tuned on 2000 verified solvers | 99.7 | 99.8 | 94.8 | 70.0 | 1039 |
| Qwen3-8B | + paraphrases and minimal pairs | 99.5 | 100.0 | 97.4 | 66.7 | 1139 |

Acceptance rates of the verifier and of common checks on 2000 correct runs and 1857 runs of single-bug mutants:

| Acceptance rule | Correct runs rejected (%) | Mutants accepted (%) |
|---|---:|---:|
| Program runs | 0.0 | 100.0 |
| Residual of the reference operator | 0.0 | 97.0 |
| Global mass balance | 0.0 | 94.2 |
| Fixed error tolerance 1e-2 | 0.6 | 10.3 |
| Two grids, error and observed order (this work) | 0.0 | 0.5 |

PSGB, 350 minimal pairs in seven categories: percentage of pairs where the model solves both the original and the
edited problem (CC), seed 0.

| Training data | Sign | Flux | BC type | Units | Spatial | Math | Compose | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verified solvers | 4 | 4 | 98 | 24 | 38 | 96 | 58 | 46 |
| + paraphrases | 80 | 84 | 100 | 26 | 70 | 96 | 82 | 77 |
| + paraphrases and minimal pairs | 96 | 78 | 100 | 72 | 72 | 96 | 96 | 87 |
| GPT-6.2 Sol, 2-shot specification | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

## Figures

![Pipeline](docs/figures/pipeline.png)

*Problems are generated on five axes and rendered as English prompts. The model either writes a Python solver or a
JSON specification that a verified solver executes, and every answer goes through the two-grid verifier.*

![Conductivity fields, boundary conditions and reference heads](docs/figures/domains.png)

*Conductivity (top) and reference head with Darcy streamlines (bottom) for two in-distribution and two
out-of-distribution test problems.*

![Grid convergence of correct and mutant schemes](docs/figures/convergence.png)

*Error against grid size on one layered test problem. The correct scheme converges at second order, three
discretisation mutants at first order, and the flipped source sign converges to a solution 41% away from the truth.*

![PSGB minimal pairs](docs/figures/psgb_pairs.png)

*Three PSGB pairs. For each edit, the reference head of the original and edited problem and the solution of the
model fine-tuned on verified solvers alone. Its solver for the edited statement reproduces the original problem.*

![Corrupted training targets](docs/figures/corrupted_targets.png)

*pass@1 after replacing part of the 4000 training targets by failing solvers. Mixed errors (top) barely move the
result; one systematic error repeated across targets (bottom) is learned.*

The repository contains:

- a generator of 2D steady Darcy-flow problems, $-\nabla\cdot(K\nabla h)=f$, with heterogeneous and anisotropic
  conductivity, wells, recharge and mixed boundary conditions, rendered as English prompts;
- a cell-centred finite-volume reference solver and a convergence verifier that checks error magnitude and observed
  order on two grids;
- PSGB (Physical Semantic Grounding Benchmark): 350 problems, each with a reworded variant (same physics) and a
  minimally edited variant (different physics);
- scripts to build the SFT sets (verified solvers, JSON specifications, paraphrase/counterfactual augmentation,
  corrupted targets), train LoRA adapters, generate with vLLM, run closed-model baselines and verify every answer;
- per-problem verification results of every reported run, and the scripts that turn them into the tables and
  figures of the paper.

## Layout

```
src/physllm/
  pde/            problem definition, reference FV solver, truth computation and verifier criteria
  dataset/        problem families, prompt rendering, reference solver codes and mutants, PSGB, paraphrasing
  training/       SFT set construction and LoRA training
  inference/      vLLM generation, execute-and-repair loop, thinking-budget generation
  evaluation/     code extraction, sandboxed execution, verification, pass@k
data/problems/    train (2000), val, test_id (200), test_ood (200), paraphrased tests, test_hand (30), psgb (350)
data/             few-shot exemplars
configs/          closed-model API configuration
scripts/          dataset builders, verifier calibration, baselines, analysis and figures
results/          verification results of every run (runs/, api/), calibration runs, derived tables
tests/            unit tests
```

## Installation

```bash
pip install -e ".[dev]"          # problems, solver, verifier, analysis, figures (CPU only)
pip install -e ".[gpu,dev]"      # adds vLLM, transformers, TRL and PEFT for generation and training
pytest
```

Python 3.10 or newer. Training and generation were run on single NVIDIA A100 GPUs; everything else runs on a CPU.

## Reproducing the paper

All released results can be re-analysed without a GPU:

```bash
python scripts/analysis.py        # results/runs, results/api -> results/tables.json
python scripts/make_numbers.py    # -> results/numbers.tex (every number quoted in the paper)
python scripts/make_figures.py    # pipeline, PSGB and corrupted-target figures -> figures/
python scripts/domain_figures.py  # conductivity/head panels, PSGB pairs, grid convergence -> figures/
```

`domain_figures.py` re-executes the saved code-SFT generations on PSGB in the sandbox; it does not need the model.

### 1. Problems and benchmark

```bash
python -m physllm.dataset.generate --out data/problems          # train/val/test_id/test_ood + manifest
python scripts/make_handwritten.py                              # data/problems/test_hand.jsonl
python scripts/validate_hand.py data/problems/test_hand.jsonl --out results/hand_validation.json
python scripts/build_psgb.py --truth-cache truth --out data/problems/psgb.jsonl --workers 32
```

The generated files are included under `data/problems/` with SHA-1 hashes in `manifest.json`. Building PSGB solves
every candidate on several grids; use a multi-core machine.

### 2. Verifier calibration

```bash
python scripts/calibrate_verifier.py --out results/calibration   # correct implementations and single-bug mutants
python scripts/verifier_ablation.py       # alternative acceptance rules -> results/verifier_ablation/table.json
```

The two held-out calibration sets (`results/calibration_heldout*`) are further draws with other `--seed` and `--n`
values; `verifier_ablation.py` pools all three.

### 3. Training sets

```bash
# code SFT: 2000 train problems x 2 verified reference styles = 4000 targets
python -m physllm.training.build_sft --problems data/problems/train.jsonl \
    --programmatic 1.0 --prog-styles 2 --out data/sft/prog2.jsonl
python scripts/build_spec_sft.py --problems data/problems/train.jsonl --out data/sft/spec.jsonl
python scripts/build_cf_sft.py --base data/sft/prog2.jsonl --truth-cache truth --out-dir data/sft
python scripts/build_corrupt_sft.py --base data/sft/prog2.jsonl --problems data/problems/train.jsonl \
    --truth-cache truth --levels 5 10 25 50 --out-dir data/sft
```

### 4. Training

```bash
python -m physllm.training.train_lora --model Qwen/Qwen3-8B --data data/sft/prog2.jsonl \
    --out ckpt/code_sft --rank 16 --lr 2e-4 --epochs 1 --batch 4 --grad-accum 4 --seed 0
```

One epoch over 4000 targets is 250 optimizer steps. All SFT arms (specification, augmented, corrupted) use the
same settings; add `--task spec` for specification targets.

### 5. Generation and verification

```bash
export PHYSLLM_ROOT=$PWD/work
bash scripts/run_gen_eval.sh code_sft data/problems/test_id.jsonl data/problems/test_ood.jsonl -- \
    --model Qwen/Qwen3-8B --lora ckpt/code_sft --greedy
```

This writes `$PHYSLLM_ROOT/runs/code_sft/{gens.jsonl,eval/}`. Few-shot runs add
`--fewshot data/fewshot_robust_code.jsonl` (or `--task spec --fewshot data/fewshot_robust_spec.jsonl`). Copy
`eval/summary.json` and `eval/results.jsonl` into `results/runs/<run>/eval/` to include a run in the tables.

### 6. Closed-model baselines

```bash
export OPENAI_API_KEY=...
python scripts/api_baselines.py gen --model luna --setting spec2 --sets id ood hand psgb
```

Model identifiers and prices are in `configs/api_models.json`. Every call is logged with its cost, and the script
stops at a configurable spend cap. Generations are verified with `physllm.evaluation.evaluate` like the open models.

## Citation

B. Guo and H. Du. Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow
Solvers. Submitted.

```bibtex
@unpublished{guo2027verifiednumerics,
  title  = {Verified Numerics from Natural Language: Teaching a Small Language Model to Write
            Groundwater-Flow Solvers},
  author = {Guo, Binyao and Du, Honghui},
  note   = {Submitted},
  year   = {2027}
}
```

## License

MIT, see `LICENSE`.
