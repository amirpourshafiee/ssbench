#!/usr/bin/env bash
# bash scripts/report_grow.sh > results/grow_report.md      Saddle points and match growing on all four sets, next to the stored results of earlier rounds.
set -euo pipefail
export PYTHONPATH=src
R="python3 -m ssbench.bench_grow --report"
$R results/grow_imc_pt.json --against results/imc_pt_views.json --also "ALIKED + LightGlue=results/imc_pt_test.json=aliked_1024_2048|lightglue|poselib10k 1.5" \
  "XFeat + LighterGlue=results/imc_pt_test.json=xfeat_1600_4096|lighterglue|poselib10k 2.5"
$R results/grow_imc_pp.json --against results/imc_pp_views.json --also "ALIKED + LightGlue=results/imc_pp_test.json=aliked_1600_2048|lightglue|poselib10k 4" \
  "XFeat + LighterGlue=results/imc_pp_test.json=xfeat_1600_4096|lighterglue|poselib10k 4"
$R results/grow_md1500.json --against results/views_md1500.json --also "ALIKED + LightGlue=results/xfeat_md1500.json=aliked_1600_2048|lightglue|poselib 2.5" \
  "XFeat + LighterGlue=results/xfeat_md1500.json=xfeat_1600_4096|lighterglue|poselib 2.5"
$R results/grow_md1500.json --against results/views_md1500.json --estimator "magsac 0.25" --also "ALIKED + LightGlue=results/xfeat_md1500.json=aliked_1600_2048|lightglue|0.25" \
  "XFeat + LighterGlue=results/xfeat_md1500.json=xfeat_1600_4096|lighterglue|0.25"
$R results/grow_scannet.json --against results/views_scannet.json --also "XFeat + LighterGlue=results/xfeat_scannet.json=xfeat_1296_4096|lighterglue|poselib10k 4.5"
