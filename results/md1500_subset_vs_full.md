Same 150 pairs: old run (1024 px, best threshold picked on these pairs) vs the full run restricted to them (1600 px, threshold chosen out of sample), and the full 1500 pairs. AUC@5 / @10 / @20 in %, MAGSAC++.

| config | 1024 px, 150 pairs | 1600 px, same 150 pairs | 1600 px, all 1500 |
|---|---|---|---|
| aliked+lightglue | 61.7 / 76.2 / 85.9 | 66.2 / 78.8 / 87.3 | 63.5 / 76.4 / 85.5 |
| disk+lightglue | 62.2 / 75.2 / 84.1 | 60.8 / 75.0 / 84.0 | 58.3 / 72.0 / 82.1 |
| rootsift+lightglue | 59.0 / 74.0 / 83.6 | 60.6 / 74.2 / 83.0 | 55.9 / 70.3 / 81.0 |
| aliked+ratio0.9 | 53.5 / 69.2 / 79.3 | 55.2 / 70.5 / 81.5 | 54.6 / 68.7 / 79.2 |
| disk+ratio0.8 | 46.9 / 59.0 / 67.8 | 49.8 / 62.0 / 69.4 | 47.4 / 59.2 / 67.9 |
| rootsift+ratio0.8 | 38.3 / 55.0 / 69.7 | 42.7 / 57.7 / 70.9 | 40.8 / 55.4 / 68.0 |
| sift+ratio0.8 | 37.6 / 54.0 / 68.5 | 34.2 / 50.9 / 63.8 | 36.5 / 50.7 / 62.8 |
