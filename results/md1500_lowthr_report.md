MAGSAC++ inlier threshold sweep extended below 0.25 px, on a random 500 of the 1500 pairs (same features, same matcher). AUC@5 / @10 / @20 in %.

| config | 0.1 px | 0.15 px | 0.25 px | 0.25 px, same pairs from the main run | 0.5 px, same pairs from the main run |
|---|---|---|---|---|---|
| rootsift+ratio0.8 | 36.0 / 50.8 / 63.5 | 38.0 / 52.9 / 65.6 | 39.1 / 53.7 / 66.6 | 39.1 / 53.7 / 66.6 | 36.3 / 51.7 / 64.7 |
| rootsift+lightglue | 53.6 / 68.7 / 79.7 | 55.3 / 70.2 / 80.8 | 57.5 / 71.8 / 82.2 | 57.5 / 71.8 / 82.2 | 54.7 / 69.9 / 81.1 |
| aliked+ratio0.9 | 52.0 / 66.9 / 78.3 | 53.9 / 68.4 / 79.3 | 55.6 / 70.1 / 80.6 | 55.6 / 70.1 / 80.6 | 54.4 / 69.1 / 79.6 |
| aliked+lightglue | 61.5 / 74.9 / 84.3 | 62.2 / 75.1 / 84.3 | 63.9 / 77.0 / 85.6 | 63.9 / 77.0 / 85.6 | 63.4 / 76.4 / 85.7 |

Reproducibility check: the 0.25 px errors of this run equal the main run's errors on the same pairs for every config: True
