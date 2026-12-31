# Failure analysis — full test set

Five distinct images were drawn using seed 42 from the corresponding difficulty quartiles among SAM failures (IoU or boundary F-score < 0.70). The proxy categories are selection rules, not proven causal diagnoses. Images show input, COCO ground truth, GrabCut, SAM, Crop-SAM and SAM error overlay (red = false positives, blue = false negatives). Scores below are from the paired full-test CSV. Proposed fixes are hypotheses; they were not tested.

## 1. Small orange — annotation 1558339, image 441247

![Small orange](../figures/failures/small_object_1558339.png)

| Method | IoU | Boundary F-score |
|---|---:|---:|
| GrabCut | 0.000 | 0.000 |
| SAM | 0.636 | 1.000 |
| Crop-SAM | 0.846 | 1.000 |

The orange is extremely small in the kitchen scene (approximately 0.013% of image area); the full-scene masks are nearly invisible at the displayed scale. SAM includes the target but has excess foreground (precision 0.636, recall 1.000), while Crop-SAM improves localization. A tight, high-resolution crop or a more precise box could improve the separation; the perfect boundary score despite moderate IoU reflects the image-diagonal tolerance being large relative to this tiny object.

## 2. Thin-structure proxy: distant person — annotation 1250365, image 568147

![Partly visible person](../figures/failures/thin_structure_proxy_1250365.png)

| Method | IoU | Boundary F-score |
|---|---:|---:|
| GrabCut | 0.000 | 0.000 |
| SAM | 0.671 | 0.903 |
| Crop-SAM | 0.582 | 0.823 |

The selected instance is the small pedestrian near the upper image edge, not the parking meter dominating the frame; the red and blue discrepancies are concentrated around the pedestrian. Its low mean distance-to-boundary (3.07 px) and partial visibility make individual regions difficult to separate, and cropping reduces both recall and precision. Additional point prompts or a crop retaining enough nearby scene context could help; this is a narrow visible instance rather than proof of a structural failure on an object such as a wire.

## 3. Low-contrast proxy: foreground cow — annotation 74138, image 302165

![Cow](../figures/failures/low_contrast_proxy_74138.png)

| Method | IoU | Boundary F-score |
|---|---:|---:|
| GrabCut | 0.401 | 0.097 |
| SAM | 0.910 | 0.600 |
| Crop-SAM | 0.908 | 0.581 |

SAM covers most of the cow at the lower-left image edge, yet the error overlay exposes a strip of false positives along the image edge and missed pixels along its curved upper contour. Its high IoU masks boundary disagreement: BF is only 0.600, and the contrast proxy is 2.94 grayscale levels. Weak local intensity separation, annotation differences at the truncated border, and nearby background texture could contribute; edge-aware refinement or negative prompts along the contour should be tested.

## 4. Complex boundary: dining chair — annotation 107211, image 578500

![Dining chair](../figures/failures/complex_boundary_107211.png)

| Method | IoU | Boundary F-score |
|---|---:|---:|
| GrabCut | 0.000 | 0.000 |
| SAM | 0.532 | 0.810 |
| Crop-SAM | 0.572 | 0.992 |

The target is a small dining chair visible through the doorway; it has narrow legs, open spaces and nearby furniture. SAM oversegments the chair region (precision 0.542, recall 0.966), while Crop-SAM reduces extraneous foreground but misses more true pixels. More localized negative points in chair gaps and a higher-resolution crop may help preserve fine geometry without merging neighboring furniture.

## 5. Crowding proxy: sandwich — annotation 308854, image 255747

![Sandwich](../figures/failures/crowding_proxy_308854.png)

| Method | IoU | Boundary F-score |
|---|---:|---:|
| GrabCut | 0.832 | 0.494 |
| SAM | 0.421 | 0.243 |
| Crop-SAM | 0.421 | 0.243 |

SAM selects mainly the filling and some lower bread but omits much of the upper and front bread; blue false negatives dominate the error overlay (precision 0.994, recall 0.422). The result is consistent with ambiguity between an entire object and a visually distinct constituent, not simply confusion between overlapping boxes. A multi-mask candidate strategy or positive points on both the bread and filling could address this part–whole ambiguity; cropping alone does not change the result.

## Interpretation and limitations

The five cases are different images and reveal distinct issues: scale, partially visible narrow regions, boundary localization despite high region overlap, intricate object geometry and part–whole ambiguity. Qualitative labels are interpretive; the sampling proxies do not prove causes. The boundary tolerance is image-relative, so small-object scores can be overly forgiving. COCO polygon masks also have imperfect boundary fidelity.

Image source: COCO 2017 validation images (IDs above). COCO annotations CC BY 4.0; original photographs retain their individual licenses. Redistribution and attribution are governed by the image-specific licenses.
