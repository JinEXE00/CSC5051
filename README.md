# CSC5051: Inference-Time Scaling

An evaluation of math-reasoning strategies M0–M6 across accuracy, API cost, and end-to-end latency. The experiment compares candidate sampling, pointwise verification, reflection, and adaptive self-consistency on GSM8K, MATH-500, and AIME subsets.

## Results

See [`REPORT.md`](REPORT.md) for the experiment design and full results. Difficulty-stratified metrics and figures are in [`results/full/analysis/`](results/full/analysis/); per-request and per-method records are in [`results/full/`](results/full/).

## Setup

```powershell
python -m pip install -r requirements.txt
```

Set the API key environment variables named in `config.yaml` before running a stage. The `.env` file is ignored by Git and is not part of this repository.

## Run

```powershell
python -m src.experiment preflight
python -m src.experiment smoke
python -m src.experiment pilot
python -m src.experiment full
```

`full` reads the frozen 90-question list from `data/eval_90.jsonl`, writes to `results/full/`, and resumes by skipping completed method records. API requests require configured credentials and budget.

## Data

The frozen evaluation and smoke lists are in `data/`. Their source and sampling details are recorded in `data/source_manifest.json`.
