1800 pairs, 9 scenes, 3 match orders

| method | size, threshold | AUC@5 / 10 / 20 | matches |
|---|---|---|---|
| dash_upright_8192, adalam | 1600, 2.5 px | 62.5 / 75.0 / 83.5 | 944 |
| dash3d_2048, adalam | 1024, 1.5 px | 57.3 / 70.2 / 79.3 | 295 |
| rootsift_2048, ratio0.8 | 1024, 1 px | 39.8 / 52.9 / 64.6 | 109 |
| aliked_2048, ratio0.9 | 1600, 1.5 px | 59.7 / 72.6 / 81.9 | 381 |
| xfeat_4096, mnn | 1024, 1.5 px | 42.8 / 56.5 / 68.5 | 1254 |
| xfeat_star_10000, star | 1600, 1.5 px | 50.4 / 64.3 / 75.3 | 1632 |
| xfeat_4096, lighterglue | 1600, 2.5 px | 59.6 / 72.4 / 81.8 | 1060 |
| aliked_2048, lightglue | 1024, 1.5 px | 67.2 / 79.0 / 87.3 | 634 |

DASH (8192) minus the others, AUC@5; interval over pairs, then over whole scenes:

- dash3d_2048, adalam: +5.2 [+4.2, +6.2], [+3.5, +7.7]
- rootsift_2048, ratio0.8: +22.7 [+21.1, +24.4], [+18.8, +28.0]
- aliked_2048, ratio0.9: +2.7 [+1.6, +3.9], [-0.2, +6.0]
- xfeat_4096, mnn: +19.7 [+18.2, +21.2], [+16.6, +23.0]
- xfeat_star_10000, star: +12.1 [+10.7, +13.5], [+8.6, +15.9]
- xfeat_4096, lighterglue: +2.9 [+1.6, +4.0], [-1.1, +6.8]
- aliked_2048, lightglue: -4.7 [-5.9, -3.5], [-9.7, -0.2]

Per scene, AUC@5:

| method | british_museum | florence_cathedral_side | lincoln_memorial_statue | london_bridge | milan_cathedral | mount_rushmore | piazza_san_marco | sagrada_familia | st_pauls_cathedral |
|---|---|---|---|---|---|---|---|---|---|
| dash_upright_8192, adalam | 52.0 | 74.9 | 76.8 | 54.9 | 66.2 | 51.5 | 58.1 | 61.9 | 67.9 |
| dash3d_2048, adalam | 49.7 | 72.1 | 73.3 | 50.7 | 62.3 | 47.2 | 43.5 | 55.2 | 63.3 |
| rootsift_2048, ratio0.8 | 35.1 | 57.6 | 53.3 | 32.6 | 42.4 | 29.7 | 15.6 | 45.6 | 47.9 |
| aliked_2048, ratio0.9 | 55.2 | 72.7 | 66.0 | 57.3 | 63.4 | 40.4 | 57.7 | 59.3 | 67.5 |
| xfeat_4096, mnn | 40.4 | 59.9 | 51.9 | 38.4 | 47.6 | 26.7 | 29.9 | 44.0 | 48.3 |
| xfeat_star_10000, star | 45.0 | 69.2 | 60.2 | 49.4 | 55.0 | 36.5 | 33.6 | 48.1 | 58.2 |
| xfeat_4096, lighterglue | 58.6 | 73.6 | 70.0 | 59.4 | 62.2 | 38.1 | 51.6 | 56.2 | 68.7 |
| aliked_2048, lightglue | 60.5 | 77.4 | 75.6 | 65.3 | 64.5 | 45.1 | 78.3 | 66.7 | 73.5 |
