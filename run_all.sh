#!/usr/bin/env bash
# Reproduces all tabular analyses and figures (about 47 minutes on a 2-core CPU).
# The deep-learning benchmark is run separately (see README.md); stage 4 evaluates its stored outputs.
set -euo pipefail
cd "$(dirname "$0")"
python code/stage1_core.py
python code/stage2_secondary.py
python code/stage3_physics.py
python code/stage4_dl.py
python code/stage5_clinical.py
python code/stage5b_tissue_recal.py
python code/stage6_overfitting.py
python code/figures_v3.py
python code/fig8_clinical.py
python code/figS_dl_curves.py
python code/figS_overfitting.py
if command -v dot >/dev/null 2>&1; then dot -Tpng code/fig1_workflow.dot -o figures/fig1_workflow.png; fi
echo "Done. Results in results/, figures in figures/."
