# Source and result linkage

All M1-M7 scripts listed here were run to produce the stored outputs:

- M1: `source/M1/outcome_level_simulations.py` (command in `source/M1/README.md`).
- M2: `run_mechanism_simulations.py` and `run_best_mechanism_repetitions.py`.
- M3: `fit_joint_mechanisms.py`.
- M4: `fit_representation_transform.py`.
- M5: `fit_representation_transform_both_noisy.py`.
- M6: `test_new_models.py`.
- M7: `heldout_mechanism_validation.py`.

M2-M5 use the shared simulator in `source/shared/`. Repetitions, seeds and objectives are listed in
`configs/EFFECTIVE_RUN_SETTINGS.tsv`. For M3-M5 the command-line overrides were not logged; the
values given there are inferred from the size of the stored outputs and are marked as inferred.
M6 and M7 use the settings hard-coded in their scripts.
