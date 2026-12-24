# t5-data, teacher conversations, second session (guided)

- Platform: Kaggle, private notebook arrydauror/smallagent-teacher-guided, version 1, GPU T4 x2
- Commit: 74f0dbc12c52047aa1f0a419595d1799d707541a, 2026-12-24, input: smallagent-teacher (session 1 ledger)
- 3.0 hours wall time = 5.99 GPU-hours, 212 attempts, one at a time, teacher with working instructions
- Accepted in this session: retail train 17, retail holdout 1, telecom train 9, telecom holdout 4, airline 0
- Totals after both sessions: retail 40 train + 8 holdout, telecom 14 train + 8 holdout, airline 0 + 0
- Airline, guided (112 attempts): no confirmation 44, wrong writes 37, wrong final state 31
- Trace budget used: 12.19 of 12 GPU-hours
- counts.json: attempts, acceptance and rejection reasons per domain. Conversations stay private.
