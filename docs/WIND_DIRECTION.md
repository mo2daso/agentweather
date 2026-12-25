# Faisalabad wind direction, 24 hours ahead

A forecast of 359° when the target is 1° misses by 2°. Angular MAE averages the shortest compass error in degrees. Angular RMSE gives more weight to large misses and is the registry selection metric. Target directions in this check come from the hourly ERA5 archive. Speeds below 0.5 m/s are reported separately because the direction of nearly still air has little practical meaning.

## Where the existing Ridge model misses

| Target wind speed, m/s | 2025 hours | 2025 mean error | Jan-Jun 2026 mean error | Jul-Nov 2026 mean error |
| --- | ---: | ---: | ---: | ---: |
| Below 0.5 | 247 | 72.8° | 83.9° | 74.3° |
| 0.5 to below 2 | 3,733 | 57.0° | 64.9° | 54.1° |
| 2 to below 4 | 4,449 | 46.8° | 57.7° | 37.6° |
| 4 and above | 307 | 51.9° | 60.7° | 32.0° |

The improvement from light to moderate winds appears in all three periods. The fastest band has fewer examples and does not always have the smallest error. These groups use observed speed at the target hour for diagnosis. The forecast itself only gets inputs available at issue time.

| Season of the target hour, Pakistan time | Non-calm hours in 2025 | Mean angular error |
| --- | ---: | ---: |
| Winter (Dec-Feb) | 2,064 | 62.3° |
| Spring (Mar-May) | 2,146 | 57.9° |
| Summer (Jun-Aug) | 2,178 | 37.8° |
| Autumn (Sep-Nov) | 2,101 | 48.5° |

Winter and light winds are priorities for improvement. The archive shows an association. It does not identify a physical cause for a specific bad prediction. The 2026 windows cover different months, and the five December local-time targets at the end of the second window cannot represent winter. The [detailed results](model_comparison/wind_diagnostics.json) include sample counts, season-by-speed groups, MAE, RMSE and the percentage of errors exceeding 90°.

## Models and time split

Both candidates fit on non-calm 2023-2024 target hours. The 24-hour label boundary ends before the 2025 development year. The circular-moment candidate estimates four harmonics of direction and chooses the degree with the smallest estimated squared angular error. The velocity candidate adds speed-weighted compass components, past 6-, 24- and 72-hour averages, and a seasonal interaction to Ridge regression. Both predict direction at +24h. All candidates are scored on identical timestamps per comparison. The 2026 archives were previously examined in this project and provide retrospective comparisons.

Run the comparison from the project directory with `python -m scripts.diagnose_wind` after downloading the documented archives and restoring the original fitted Ridge artifact.

| Retrospective period | Non-calm hours | Existing Ridge RMSE | Circular-moment RMSE | Velocity Ridge RMSE |
| --- | ---: | ---: | ---: | ---: |
| 2025 development | 8,489 | 67.68° | 68.40° | 67.28° |
| Jan-Jun 2026 | 4,208 | 77.20° | 77.34° | 75.79° |
| Jul-Nov 2026 | 3,533 | 62.04° | 61.78° | 61.77° |

The velocity candidate also reduced mean absolute error in every period. In January-June, errors exceeding a quarter turn fell from 24.76% to 23.69%. The margins are modest, particularly in July-November. Consecutive weather hours are correlated, so the counts do not establish statistical significance. Wind speed, wind alerts, and the other seven scalar outputs have their own existing paths. The new candidate competes for wind direction at +24h using the existing validation rule.

The gains varied by group. In 2025 the 2-4 m/s band's RMSE decreased from 62.20° to 61.61°, and the 4+ m/s band's from 70.22° to 63.82°. Light winds moved from 73.49° to 73.71°. Winter worsened from 78.26° to 79.55° in 2025 and from 82.27° to 82.93° in January-February 2026. The candidate improved the pre-existing overall selection metric. A winter-specific improvement would need an independently tested candidate.

## Operational direction comparison

The speed-weighted vector model improved angular RMSE from 47.15° to 46.02° in selection and from 60.10° to 59.60° in confirmation. The second gain was below the 1% promotion threshold. The current direction model remains in service. The hourly pipeline also saves the provider’s original 24-hour wind outlook with its retrieval timestamp. After archived wind becomes available, the daily job compares direction errors by lead on the same non-calm hours. This enables a prospective comparison with an external forecast. [Operational scores](model_comparison/operational_selection.json)
