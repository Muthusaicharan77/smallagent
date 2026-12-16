# Results

One folder per remote run (`results/<run-name>/`) with only small result files (metrics, counts,
plots) and a `RUN.md`:

```
# <run-name>
- Platform: Kaggle | Colab, accelerator, notebook URL and saved version number
- Commit: <hash of github.com/Muthusaicharan77/smallagent the notebook checked out>
- Stage and arguments: `python -m smallagent.cli <stage> <args>`
- Inputs: attached datasets / earlier outputs (name and version)
- Wall time and GPU-hours (provisioned T4s x wall hours)
- Files here: what each file is; SHA-256 from the run's manifest.json
```

Models, checkpoints, traces and raw trajectories stay in private Kaggle outputs and datasets.
