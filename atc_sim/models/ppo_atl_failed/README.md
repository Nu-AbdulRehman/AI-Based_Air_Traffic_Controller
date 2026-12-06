# Failed PPO retrain on ATL-only data (2026-12-05) - not installed

Retrained with `python -m atc.rl.train --all-stages --install --seed 1 --stage-steps 300000,300000,600000,800000`
on the new XGBoost regression table (ATL only). Kept for reference; `models/ppo/` still holds the previous model.

| Stage | Validation crash rate | Incident rate |
|---|---|---|
| 0 (after auto rerun) | 4.35 % | 7.6 % |
| 1 | 0.00 % | 0.44 % |
| 2 | 0.00 % | 1.14 % |
| 3 (after auto rerun) | 4.65 % | 7.1 % |

Test seeds (500 episodes, 5,043 flights): 4.03 crashes / 100 flights, 6.52 incidents / 100 (see `eval.log`).
The previous model on the same ATL data: 0.30 crashes / 100, 2.36 incidents / 100.
Main failure: fuel exhaustion (the policy keeps planes holding) once a stage adds new complications.
Next step: resume stage 3 from the stage-2 checkpoint with a larger budget, or train with the full config budgets.
