# Dynamic candidate mechanism tests

Tested 24 parameterizations across six new families on 90 graphs, 3 stochastic repetitions each.

## Held-out results

- reward: new mechanism MAE 0.186, constant 0.143, affine Numeric→Names 0.113; new mechanism R² -0.939.
- success: new mechanism MAE 0.201, constant 0.228, affine Numeric→Names 0.160; new mechanism R² -0.293.
- no_path: new mechanism MAE 0.119, constant 0.090, affine Numeric→Names 0.090; new mechanism R² -1.550.
- invalid_path: new mechanism MAE 0.158, constant 0.143, affine Numeric→Names 0.122; new mechanism R² -0.833.
- valid_len: new mechanism MAE 2.785, constant 2.666, affine Numeric→Names 2.341; new mechanism R² -0.033.

## Selection frequency

- dynamic_retrieval parameter 1: 100.0%

## Best aggregate fits

- accumulating_state_drift parameter 3: loss 1.613; reward 0.443, success 0.052, no-path 0.074, invalid 0.148, valid length 11.20.
- accumulating_state_drift parameter 2: loss 2.018; reward 0.452, success 0.044, no-path 0.033, invalid 0.126, valid length 11.59.
- accumulating_state_drift parameter 1: loss 2.178; reward 0.458, success 0.052, no-path 0.044, invalid 0.081, valid length 11.60.
- dynamic_binding parameter 0: loss 2.643; reward 0.422, success 0.037, no-path 0.052, invalid 0.241, valid length 10.94.
- accumulating_state_drift parameter 0: loss 2.874; reward 0.467, success 0.056, no-path 0.030, invalid 0.041, valid length 11.93.
- dynamic_retrieval parameter 3: loss 3.063; reward 0.505, success 0.070, no-path 0.130, invalid 0.000, valid length 13.83.
- dynamic_retrieval parameter 2: loss 3.284; reward 0.504, success 0.048, no-path 0.074, invalid 0.000, valid length 13.66.
- dynamic_retrieval parameter 1: loss 3.342; reward 0.508, success 0.074, no-path 0.037, invalid 0.000, valid length 13.07.

## Computational qualification

This first-pass screen used an 80-expansion cap and a 120-state frontier cap to make the six-family comparison tractable. Consequently, absolute aggregate fit should not be compared directly with the earlier 500-expansion simulations. The held-out comparison is still informative as a within-screen test, but any promising family requires a higher-budget confirmatory run.
