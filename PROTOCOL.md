# Evaluation plan

The primary comparison is a **fixed network of 16 sensors** selected before any test readings. Compare the area-weighted root mean square error of greedy integrated variance reduction to the pooled error of 64 fixed, uniformly sampled layouts. Compute errors on exactly the same 1,971 off-lattice ocean cells. Also compare evenly spaced, farthest-first and high-uncertainty layouts. Show the result for a more flexible design allowed to relocate monthly.

Hold the interpolator fixed for the layout study. For the separate interpolation study, hold each of 64 random layouts fixed across methods. Include a zero-anomaly climatology, inverse-distance weighting, a stationary geographic kernel, empirical modes with independent residuals, the untrained combination and its learned seasonal counterpart. Report budgets of 4, 8, 16, 32 and 48. Select simple baseline hyperparameters on validation weeks only.

- Train on 1982–2009 with four blocked folds. Use 2010–2012 for model selection and 2013–2014 for a diagnostic interval rescaling.
- Use all 417 weekly starts in 2015–2022 for reporting. Simulate independent Gaussian reading noise with a standard deviation of 0.10 °C and share the noise for each site and week across policies.
- Give every week equal weight. Use cosine latitude weights within a map. Aggregate squared errors before the square root.
- Resample test years together for paired 95% intervals, keeping predictions and maps paired. Show individual year results. Eight years offer limited evidence about long-term shifts.
- The experiment reconstructs a historical gridded product with simulated instruments. It does not forecast temperatures or evaluate real hardware.

## Exploratory stress test

After inspecting the primary benchmark, add a single-station failure test at 16 sites. Start two local searches from the same greedy layout. For each, compare all one-for-one swaps for up to 32 iterations. One maximizes mean variance reduction over the twelve calendar months. The other maximizes that reduction after the single most costly site is removed for the entire year. Use training covariance matrices only and stop when no swap improves the objective by more than 1e-8 °C². Evaluate intact performance and every possible fixed outage on the same held-out weeks. This secondary analysis reuses the test period. It is exploratory.

## Training-seed sensitivity

Retain the original deployed seed 19. Repeat the full 3,000-step training and validation procedure with seeds 23, 29, 31 and 37. For each model rebuild the 16-site greedy design, then compare against the same 64 random layouts, noisy readings and held-out dates as in the primary study. Report every fit, including the overlap in chosen sites and error relative to the untrained kernel. This is a sensitivity check on the same task and period, with no model selection on test outcomes.
