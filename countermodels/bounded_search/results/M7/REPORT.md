# Held-out graph-level validation of candidate mechanism simulations

Graphs: 90; repeated 5-fold CV: 20 repeats (100 held-out folds). Candidate selection used training graphs only and a joint normalized loss over reward, success, no-path, invalid-path, and valid-prefix length.

## Main result

- **reward**: selected mechanism held-out MAE 0.256, constant baseline 0.144, affine Numeric→Names baseline 0.113; mechanism held-out R² -2.458.
- **success**: selected mechanism held-out MAE 0.247, constant baseline 0.230, affine Numeric→Names baseline 0.161; mechanism held-out R² -0.911.
- **no_path**: selected mechanism held-out MAE 0.118, constant baseline 0.090, affine Numeric→Names baseline 0.090; mechanism held-out R² -1.536.
- **invalid_path**: selected mechanism held-out MAE 0.158, constant baseline 0.144, affine Numeric→Names baseline 0.124; mechanism held-out R² -0.786.
- **valid_len**: selected mechanism held-out MAE 3.954, constant baseline 2.674, affine Numeric→Names baseline 2.340; mechanism held-out R² -1.157.

## Model-selection stability

- premature_stopping, parameter 2: selected in 92.0% of folds.
- premature_stopping, parameter 1: selected in 8.0% of folds.

## Interpretation

The precomputed candidate simulations do not show strong graph-level generalization. Aggregate compatibility does not translate into reliable prediction of which individual graphs fail under Names. Model selection is also unstable across folds. This strengthens the constructive-sufficiency claim but argues against treating the fitted parameterization as an identified or validated explanation of GPT behavior.

The affine Numeric→Names baseline is an important comparator: where it equals or outperforms the mechanism model, preserved trial ordering plus a condition-wide degradation is sufficient to explain the held-out data without a detailed mechanistic interpretation.