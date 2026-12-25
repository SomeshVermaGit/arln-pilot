# Adaptive Recursive Liquid Network (ARLN): paper and pilot code

Paper: "Adaptive Recursive Liquid Architecture: A Proposal for Adaptive-Depth, Self-Consolidating Language Models" by Somesh.
DOI: [10.5281/zenodo.25412042](https://doi.org/10.5281/zenodo.25412042)

## What is here
- `code/arln.py`: the models (dense baselines, looped core, liquid gate, chunk-causal memory, Delta basis update, FiLM and per-pass LoRA baselines).
- `code/train.py`: trains one model on one task and writes a JSON result.
- `code/analyze.py`: turns all results into hypothesis verdicts.
- `code/jobs.txt`: the 54 runs (9 models x 3 seeds x 2 tasks).
- `results/`: one JSON per run, plus `verdicts.json` and `summary.md`.

## Reproduce (CPU only, about 2 to 3 hours on 4 cores)
    pip install torch
    cat code/jobs.txt | xargs -P 4 -L 1 sh -c 'python3 code/train.py --task $0 --model $1 --seed $2 --steps $3 --out results'
    cd results/.. && python3 code/analyze.py results

The code-modelling task trains on the top-level Python 3.13 standard library sources (`/usr/lib/python3.13/*.py`), split by file (every 10th file held out). The parity task is generated.

## Scale
This is a pilot at about 1M parameters (width 96), not the 55M configuration the paper proposes. Results test the direction of each hypothesis, not its size at scale.

## License
Code: MIT. Paper text: CC BY 4.0.
