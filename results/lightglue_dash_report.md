# MegaDepth-1500
1500 pairs, mean over 3 match orders

| | AUC@5 / 10 / 20 | matches |
|---|---|---|
| dash3d+adalam | 57.0 / 72.0 / 82.7 | 299 |
| aliked+lightglue | 63.1 / 76.2 / 85.5 | 763 |
| dash3d+lightglue small run | 58.3 / 73.3 / 83.8 | 464 |
| dash3d+lightglue gpu best | 57.8 / 73.0 / 83.8 | 419 |

- aliked+lightglue minus dash3d+adalam: +6.1 [+4.9, +7.2]
- dash3d+lightglue small run minus dash3d+adalam: +1.2 [+0.3, +2.1]
- dash3d+lightglue gpu best minus dash3d+adalam: +0.8 [-0.2, +1.7]
- dash3d+lightglue small run minus aliked+lightglue: -4.8 [-5.9, -3.8]
- dash3d+lightglue gpu best minus aliked+lightglue: -5.3 [-6.4, -4.2]
- dash3d+lightglue gpu best minus dash3d+lightglue small run: -0.5 [-1.3, +0.5]

# MegaDepth-1500 without the 300 pairs seen first
1200 pairs, mean over 3 match orders

| | AUC@5 / 10 / 20 | matches |
|---|---|---|
| dash3d+adalam | 56.3 / 71.5 / 82.5 | 299 |
| aliked+lightglue | 62.5 / 75.7 / 85.2 | 764 |
| dash3d+lightglue small run | 57.6 / 72.8 / 83.5 | 463 |
| dash3d+lightglue gpu best | 57.3 / 72.6 / 83.6 | 417 |

- aliked+lightglue minus dash3d+adalam: +6.2 [+4.8, +7.5]
- dash3d+lightglue small run minus dash3d+adalam: +1.2 [+0.2, +2.3]
- dash3d+lightglue gpu best minus dash3d+adalam: +0.9 [-0.2, +2.1]
- dash3d+lightglue small run minus aliked+lightglue: -5.0 [-6.1, -3.8]
- dash3d+lightglue gpu best minus aliked+lightglue: -5.3 [-6.4, -4.0]
- dash3d+lightglue gpu best minus dash3d+lightglue small run: -0.3 [-1.4, +0.8]

# ScanNet-1500
1500 pairs, mean over 3 match orders

| | AUC@5 / 10 / 20 | matches |
|---|---|---|
| dash3d+adalam | 13.8 / 27.7 / 41.9 | 115 |
| aliked+lightglue | 17.2 / 32.8 / 48.2 | 93 |
| dash3d+lightglue small run | 17.5 / 34.1 / 50.0 | 336 |
| dash3d+lightglue gpu best | 18.3 / 35.9 / 52.7 | 276 |
| aliked low threshold+lightglue | 20.0 / 37.7 / 54.3 | 363 |

- aliked+lightglue minus dash3d+adalam: +3.4 [+2.4, +4.6]
- dash3d+lightglue small run minus dash3d+adalam: +3.7 [+2.8, +4.6]
- dash3d+lightglue gpu best minus dash3d+adalam: +4.5 [+3.5, +5.4]
- aliked low threshold+lightglue minus dash3d+adalam: +6.2 [+5.1, +7.3]
- dash3d+lightglue small run minus aliked+lightglue: +0.3 [-0.9, +1.3]
- dash3d+lightglue gpu best minus aliked+lightglue: +1.0 [+0.0, +2.0]
- aliked low threshold+lightglue minus aliked+lightglue: +2.8 [+1.9, +3.6]
- dash3d+lightglue gpu best minus dash3d+lightglue small run: +0.8 [+0.0, +1.5]
- aliked low threshold+lightglue minus dash3d+lightglue small run: +2.5 [+1.5, +3.6]
- aliked low threshold+lightglue minus dash3d+lightglue gpu best: +1.8 [+0.8, +2.7]
