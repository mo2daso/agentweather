# Investigating rain probability

The revised rain model improves probability scores on the existing 2025 development comparison. Its Brier score falls from **0.04620 to 0.04274**, about **7.5%** relative to the original classifier. It also beats the training-frequency baseline by about **7.3%**. Rain detection still has a large false-alarm trade-off, and these results do not establish deployment readiness.

## Step 1: keep the question fixed

We predict whether **total precipitation exceeds 0.1 mm during the single hourly interval ending 24 hours after issue time**. This is a proxy for rain: precipitation phase is unavailable. It does not mean rain at any point over the next day. The threshold and +24h target alignment were kept unchanged.

The 8,736 validation examples contain 423 wet and 8,313 dry hours: a wet share of **4.84%**. Predicting dry every time would give 95.16% accuracy and detect no wet hours. This is **class imbalance**, where one outcome is much more common than the other. Accuracy alone hides the problem.

## Step 2: separate probability from a decision

An estimated probability of 0.08 means an 8% chance of the defined event. A **decision cutoff** turns that probability into a yes/no prediction. A cutoff of 0.5 predicts wet only when the estimated probability is at least 50%.

The first model caught 17 of 423 wet hours at 0.5, giving 4.02% recall. This does not mean it had no forecasting information. Its average precision was 0.150, above the prevalence reference of 0.048. The ranking contained information, but the probabilities and decision cutoff needed separate checks.

- **Brier score** averages `(probability - observed outcome)^2`. Lower is better. It checks probabilities without choosing a yes/no cutoff.
- **Log loss** also scores probabilities and penalizes confident mistakes strongly. Lower is better.
- **Precision** asks: of our wet predictions, how many were actually wet?
- **Recall** asks: of all wet hours, how many did we detect?
- **Average precision (AP)** summarizes precision and recall across cutoffs. Higher is better; it is not accuracy or the percentage of wet hours detected.
- The brief's MAE, RMSE, and R-squared are still recorded. For a binary label and probability forecast, RMSE is the square root of Brier score. These are not independent measures of probability quality.

## Step 3: diagnose the original model

The old model's mean forecast probability was **6.53%**, compared with **4.84%** observed wet hours. Its reliability table also shows overestimation in several higher-probability bins. For example, 503 forecasts in the 0.2-0.4 bin averaged 26.87% probability, but only 14.91% were wet.

The original classifier used all 96 features, including pollution and UV history, with many related lag and rolling columns. Our pre-2025 diagnostic comparisons support trying a simpler weather feature design and stronger regularization. They do not prove that any one pollution feature caused the errors.

We also have only a small number of years, dependent hours within rain episodes, and no pressure, cloud-cover, or numerical-weather-forecast inputs. Those are limitations of the experiment. We have not established how much each missing predictor would help.

## Step 4: compare changes before 2025

We used two forward-moving folds. A **fold** is one earlier-training/later-evaluation comparison. The six-month calibration blocks are reserved for candidates that need probability adjustment. Every boundary excludes examples whose +24h labels cross into the following block.

| Fold | Base fitting period | Calibration period | Evaluation period |
| --- | --- | --- | --- |
| 1 | First half of 2023 | Second half of 2023 | First half of 2024 |
| 2 | 2023 | First half of 2024 | Second half of 2024 |

Calendar descriptions above are approximate; exact issue/target boundaries and purged row counts are recoverable from [report.json](forecasting/rain/report.json). For example, base-fitting labels must end before the first calibration issue time. We use no shuffled folds or randomly sampled training/validation split.

Eight selection candidates covered global and monthly frequency baselines, logistic models, gradient-boosted trees, sigmoid calibration, and a fixed calibrated/monthly blend. We chose the lowest pooled, sample-weighted Brier score on the two pre-2025 evaluation blocks. No 2025 scores entered this selection.

The winner was **weather-focused logistic regression with C=0.01**. In logistic regression, a smaller C means stronger regularization: large weights receive a stronger penalty. This helps limit sensitivity to noisy or closely related inputs.

Its feature transformation produces 55 inputs from the shared causal feature table: temperature, humidity, precipitation, wind history, cyclic target hour/month, and a few weather interactions. Precipitation levels use `log1p`, which reduces the numerical dominance of rare large amounts while preserving zeros. Changes remain signed. Wind components use speed times direction sine/cosine and describe where the wind comes from, consistent with the source direction convention.

Two extra diagnostic comparisons were added after the first development result to separate the effects of regularization and the weather feature design. They use only the pre-2025 folds and are **excluded from selection**. The source records this distinction.

| Pre-2025 pooled comparison | Brier score |
| --- | ---: |
| Original feature design, C=1 | 0.07045 |
| Original feature design, C=0.01 (diagnostic) | 0.04687 |
| Weather feature design, C=1 (diagnostic) | 0.04737 |
| Weather feature design, C=0.01 (selected) | 0.04568 |
| Weather boosting | 0.04622 |
| Constant frequency | 0.04888 |

The selected model did not beat the simple constant baseline in the first fold, but did in the second. The improvement is therefore not uniform across seasons. The weather design changes a group of inputs and transformations together; it is not an isolated causal test of one input.

**Calibration** learns a mapping between raw model scores and observed frequencies using a separate later block. Sigmoid-calibrated candidates did not improve the pooled selection score here. More complex trees also did not win. We retained the best candidate under the declared selection rule.

## Step 5: check the selected model on 2025

The final rain estimator fits the first 18 months of history. The second half of 2024 remains reserved for calibration under the shared experiment protocol; the winning uncalibrated candidate does not fit on it. The original comparison model fits all eligible 2023-2024 training rows, as before. This training-window difference is part of the experiment; the improvement cannot be attributed solely to one hyperparameter.

| Measure | Original logistic | Constant frequency | Revised model |
| --- | ---: | ---: | ---: |
| Brier score, lower is better | 0.04620 | 0.04608 | **0.04274** |
| Log loss, lower is better | 0.17906 | 0.19387 | **0.16755** |
| Average precision, higher is better | 0.14965 | 0.04842 | **0.18997** |
| Mean forecast probability | 6.53% | 5.03% | 5.19% |

The revised model is better on these aggregate probability measures. The average probability is closer to the observed 4.84%, but matching the average alone would not prove calibration.

![Rain reliability and probability distributions](forecasting/rain/01_calibration.png)

On the left, the x-axis shows average predicted probability within a bin; the y-axis shows the actual wet fraction in that bin. The diagonal represents perfect agreement. The new model is closer in several well-populated bins. High-probability bins have very few examples, so their extreme observed fractions are uncertain; small-bin counts are labelled. Full counts are in [reliability.csv](forecasting/rain/reliability.csv).

On the right, the histogram shows that most probabilities are low. The vertical axis is logarithmic so small counts remain visible. This is appropriate for rare hourly rain events and explains why a 50% cutoff detects so few of them.

## Step 6: inspect the cutoff trade-off

We chose a **diagnostic** cutoff of **7.5%** using the selected model's pre-2025 out-of-fold probabilities. The objective was F2, which gives missed wet hours more weight than false wet predictions. This is an analysis convention, not a finalized alert policy.

| Model and cutoff | Detected wet hours | Missed wet hours | False wet predictions | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, 50% | 17 | 406 | 44 | 27.87% | 4.02% |
| Revised, 50% | 13 | 410 | 6 | 68.42% | 3.07% |
| Original, 7.5% | 259 | 164 | 2,023 | 11.35% | 61.23% |
| Revised, 7.5% | 238 | 185 | 1,692 | 12.33% | 56.26% |

The revised model's recall at 50% is slightly lower, even though its probability scores are better. At 7.5%, it finds many more wet hours but produces 1,692 false predictions. Only about one in eight wet predictions is correct. This cutoff is unsuitable for claiming reliable public rain alerts without further policy work.

Comparing the revised 7.5% result only with the original 50% result would mix a model change with a cutoff change. Both cutoffs and both models are shown so that distinction stays visible. Lowering a cutoff does not change Brier score or improve the underlying probabilities.

![Precision and recall across probability cutoffs](forecasting/rain/02_precision_recall.png)

Moving across this curve changes the cutoff. Recall is the fraction of wet hours caught; precision is the fraction of wet predictions that are correct. The new model has better aggregate AP, but does not dominate at every recall level. The constant predictor has no ranking ability and is shown as the prevalence reference, without an interpolated diagonal that could suggest useful skill.

## Step 7: check seasons, integration, and requirements

![Rain errors and observed wet hours by target month](forecasting/rain/03_monthly_errors.png)

The upper panel compares monthly Brier scores; the lower panel counts actual wet hours. Wetter months naturally have more opportunities for errors, so compare models within each month. July and August remain difficult. Validation target times are grouped in Pakistan time: the UTC-bounded dataset contributes five boundary hours to January 2026, which are shown explicitly and are not a full month.

The revised rain predictor accepts the same ordered shared feature table as the first model. It is saved together with the existing regressions. A full validation comparison confirms that all seven other outputs, including **US AQI**, are unchanged. Reloaded-model predictions match the pre-save predictions. The newest 24 issue hours remain outside training and produce 24 separate retrospective +24h predictions.

The experiment checks its source fingerprint, finite values, probability bounds, schema order, chronological boundaries, and preservation of other outputs. Synthetic automated tests cover the same failure modes. The GitHub test workflow runs without downloading the historical dataset or requiring API keys. Its remote run status is separate from local test results.

This completes a rain-probability investigation and improvement for the local classical experiment. It does not complete the statistical/LSTM comparisons, source availability rules, separate final test, next-24-hour trajectory, Hopsworks, promotion policy, hazard rules, agents, scheduled ingestion/training, or public dashboard. [REQUIREMENTS.md](REQUIREMENTS.md) tracks those items.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe scripts/improve_rain.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Download/audit the history first if the source CSV is absent. The rain script rebuilds the original model, checks that its Brier score matches the recorded result, and saves the revised composite model under `models/rain_improved_24h/`. Full predictions stay under ignored `data/forecasting/`. Aggregate metrics, split manifests, figures, and input/artifact hashes are under `docs/forecasting/rain/`.

All 2023-2025 history has already been explored. Using pre-2025 folds limits selection leakage but does not make 2025 an untouched test. Publication delays, historical/live source differences, sparse independent rain events, the long dry spell, and modelled-label accuracy remain limitations. We have not established statistical significance or station-level forecast accuracy.

References: [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html), [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), and [decision thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html).
