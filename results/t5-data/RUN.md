# t5-data

## ToolACE selection
- Platform: Kaggle CPU, private notebook arrydauror/smallagent-data-toolace, version 2, 2026-12-17
- Stage: `selftest; data --source toolace`
- File: toolace-counts.json. The selected rows stay in the private Kaggle output.
- The first 10 selected rows were read by hand in version 1. One final answer was a second call
  written as text in ToolACE's bracket format; version 2 rejects such rows (`followup_call_as_text`).
