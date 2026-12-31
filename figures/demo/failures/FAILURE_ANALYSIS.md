# Failure analysis

Selection: SAM IoU or boundary F-score below threshold; seeded random draws from each proxy's quartile. These are proxy categories, not verified causes. Inspect each image and write the observed cause.

## small_object: annotation 1902825
![Comparison](small_object_1902825.png)

SAM IoU=0.04012259682362775, BF=0.5275997519123423; proxy relative_area=0.004202443504634969.

**Observation:** [Inspect actual mask and error overlay.]

**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]

## thin_structure_proxy: annotation 1688307
![Comparison](thin_structure_proxy_1688307.png)

SAM IoU=0.5156054931335831, BF=0.8437136688257765; proxy thickness=2.304029282819964.

**Observation:** [Inspect actual mask and error overlay.]

**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]

## low_contrast_proxy: annotation 50735
![Comparison](low_contrast_proxy_50735.png)

SAM IoU=0.7637785942870688, BF=0.3266928297521156; proxy contrast=1.3794682811227972.

**Observation:** [Inspect actual mask and error overlay.]

**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]

## complex_boundary: annotation 75473
![Comparison](complex_boundary_75473.png)

SAM IoU=0.6015746360101503, BF=0.3721520473841564; proxy irregularity=39.29281969455209.

**Observation:** [Inspect actual mask and error overlay.]

**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]

## crowding_proxy: annotation 1649608
![Comparison](crowding_proxy_1649608.png)

SAM IoU=0.6704119850187266, BF=0.9591735373000894; proxy crowding=0.26436340770537803.

**Observation:** [Inspect actual mask and error overlay.]

**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]
