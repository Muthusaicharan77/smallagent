# t3-doctor

- Platform: Kaggle, private notebook arrydauror/smallagent-doctor, version 1, GPU T4 x2, internet on
- Commit: d91434e73f907d77874457ebfdb25db33e71e2b2
- Stage: `doctor --target kaggle --compile-locks; .gpu/bin/python -m smallagent.cli selftest`
- Started with `python -m smallagent.kaggle_push run --slug smallagent-doctor ...` (2026-12-16)
- Files: doctor.json (environment, packages, GPUs, CUDA op), selftest.txt (13 tests, OK),
  manifest.json (SHA-256 of every output file), run.log (Kaggle log)
- The compiled locks were copied to deps/gpu.lock and deps/export.lock.
- GPU time: about 5 minutes (this run), plus about 10 minutes of interactive debugging runs.
