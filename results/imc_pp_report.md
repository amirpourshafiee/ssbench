600 pairs, 3 scenes, 3 match orders

| method | size, threshold | AUC@5 / 10 / 20 | matches |
|---|---|---|---|
| dash_upright_8192, adalam | 1024, 4 px | 63.4 / 75.5 / 83.0 | 741 |
| dash3d_2048, adalam | 1024, 2.5 px | 52.5 / 65.5 / 74.3 | 145 |
| rootsift_2048, ratio0.8 | 1024, 2.5 px | 50.9 / 63.0 / 71.9 | 67 |
| aliked_2048, ratio0.9 | 1600, 2.5 px | 59.2 / 71.4 / 79.4 | 169 |
| xfeat_4096, mnn | 1600, 4 px | 47.9 / 59.8 / 68.9 | 1312 |
| xfeat_star_10000, star | 1600, 4 px | 58.3 / 71.1 / 80.0 | 1282 |
| xfeat_4096, lighterglue | 1600, 4 px | 62.6 / 75.9 / 84.6 | 734 |
| aliked_2048, lightglue | 1600, 4 px | 69.3 / 81.2 / 88.7 | 365 |

DASH (8192) minus the others, AUC@5; interval over pairs, then over whole scenes:

- dash3d_2048, adalam: +10.9 [+8.9, +12.9], [+5.4, +18.2]
- rootsift_2048, ratio0.8: +12.5 [+9.7, +15.3], [+0.3, +24.4]
- aliked_2048, ratio0.9: +4.2 [+2.4, +6.2], [+2.0, +8.1]
- xfeat_4096, mnn: +15.5 [+13.1, +18.1], [+7.4, +27.1]
- xfeat_star_10000, star: +5.2 [+3.2, +7.2], [+1.8, +11.3]
- xfeat_4096, lighterglue: +0.8 [-1.3, +2.9], [-3.6, +7.4]
- aliked_2048, lightglue: -5.9 [-8.0, -3.8], [-8.2, -2.2]

Per scene, AUC@5:

| method | lizard | pond | tree_new |
|---|---|---|---|
| dash_upright_8192, adalam | 61.0 | 56.7 | 73.1 |
| dash3d_2048, adalam | 51.9 | 51.3 | 54.9 |
| rootsift_2048, ratio0.8 | 48.2 | 56.4 | 48.7 |
| aliked_2048, ratio0.9 | 59.0 | 54.1 | 64.9 |
| xfeat_4096, mnn | 49.0 | 49.3 | 46.0 |
| xfeat_star_10000, star | 58.7 | 54.9 | 61.8 |
| xfeat_4096, lighterglue | 62.4 | 60.3 | 65.7 |
| aliked_2048, lightglue | 69.2 | 64.0 | 75.2 |
