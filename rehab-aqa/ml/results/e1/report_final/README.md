# E1 comparison used in the final report (19 Dec 2026)

Every model of this project under the revised nested CV (leave-one-person-out inner folds,
specificity floor, `results/e1/v7_lopo` for the small trees and `v8_lopo_all` for the rest),
and the three published models re-run with their authors' code and settings on the same
23 released folds (`final_compare`; ST-GCN with the authors' 5 runs per fold).

    python scripts/11_summarise_e1.py --tag report_final --reference small_trees
