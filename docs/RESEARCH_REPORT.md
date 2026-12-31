# SAM Boundary Lab — experimental report

**ESILV Computer Vision | Final project, Topic 4: SAM Boundary Probing**  
**Authors:** Negin Haghshenas and Seyedhadi Mirabmortazavi

## Abstract

We evaluate prompt-conditioned instance segmentation on a fixed sample of MS COCO 2017. A graph-cut baseline (GrabCut) is compared with pretrained SAM ViT-B and a crop-based variant designed to enlarge objects in the encoder input. On 400 held-out test images containing 1,020 annotated instances, mean IoU is 41.26%, 74.08%, and 70.28% respectively; boundary F-score is 38.50%, 77.33%, and 73.51%. Three controlled ablations show that noisy boxes degrade performance, additional crop context mitigates but does not eliminate the crop penalty, and confidence-based multi-mask selection modestly improves IoU. Five sampled failures reveal scale, visibility, contour, complex geometry and part–whole ambiguity. A paired image-cluster bootstrap and an analysis excluding previously inspected demo images support the primary comparison. The findings demonstrate that local enlargement alone is not a reliable boundary improvement.

## 1. Motivation and task

Segmentation supports pixel-level reasoning about visual objects. Unlike fixed-category segmentation, SAM uses spatial prompts and a pretrained image encoder (Lecture 1 slides 110–111, Lecture 2 slides 74–75). We examine where it fails even when a target box is supplied. Lecture 2 slide 13 introduces intersection over union, and Lecture 1 slide 37 links objects and visual boundaries.

Research questions: (1) Does SAM improve region and contour accuracy relative to classical segmentation? (2) Does encoding a crop containing the target improve segmentation? (3) How does performance change with prompt noise, context, and candidate selection?

## 2. Dataset and reproducibility

COCO 2017 val2017 provides publicly available images, boxes and instance masks. This project creates local, disjoint image-ID splits using seed 42. A box has width and height >=2 pixels; crowd instances are excluded and annotation area must be >=16 pixels. Up to three valid instances are drawn per image. No model is trained locally.

| Split | Images | Instances |
|---|---:|---:|
| Validation | 100 | 260 |
| Test | 400 | 1,020 |
| Total | 500 | 1,280 |

The downloaded instance annotations are CC BY 4.0; original photographs retain individual licenses. Download the data and checkpoint with repository scripts. The exact manifest and recorded environment are in results/main/. A 10-image demo inspected during development is included in the original full test split; the main configuration remained unchanged. A 390-image/994-object sensitivity analysis excludes that subset.

## 3. Methods

- **GrabCut:** five iterations of foreground/background graph-cut segmentation initialized from the expanded annotation box; classical baseline using OpenCV.
- **SAM ViT-B:** image encoder, prompt encoder and mask decoder. Pretrained weights are frozen; one candidate mask is produced for the standard condition.
- **Crop-SAM:** expand the original prompt by another 25% of its width and height on each side, clip to image, encode the crop and translate the prompt to local coordinates. Restore the prediction to original image coordinates. The hypothesis is that local enlargement retains finer detail, at a potential cost of contextual information.

All methods use the same annotation-derived box, initially expanded by 5%. Ground-truth masks are only for evaluation and post-hoc selection/characterization, not for model inference. This is prompt-conditioned segmentation, not automatic detection.

## 4. Metrics and uncertainty

IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN). Boundary F-score uses precision and recall of boundary pixels matched within max(1 px, 0.005 × image diagonal). Boundary pixels are defined by 4-connected erosion. Pixel precision, recall and accuracy are supplementary. Metrics are macro-averaged per object; extra objects in an image count individually.

For paired comparisons, 10,000 resamples of the 400 image IDs preserve the instances within each sampled image. A resample's score difference is the mean over the sampled instances, including multiplicity. We report percentile 95% intervals, seeded with 42. These are exploratory intervals and not multiple-comparison-adjusted hypothesis tests.

## 5. Comparative results

![Full test metrics](../figures/analysis/main_comparison.png)

| Method | Validation IoU | Validation BF | Test IoU | Test Dice | Test BF | Seconds/object |
|---|---:|---:|---:|---:|---:|---:|
| GrabCut | 39.94% | 40.13% | 41.26% | 49.28% | 38.50% | 0.430 |
| SAM | 74.57% | 79.44% | 74.08% | 82.97% | 77.33% | 2.117 |
| Crop-SAM | 69.06% | 75.14% | 70.28% | 80.04% | 73.51% | 2.194 |

SAM adds +32.82 pp IoU [30.27, 35.36] and +38.82 pp boundary F-score [36.16, 41.47] relative to GrabCut. Crop-SAM loses −3.80 pp IoU [−4.69, −2.90] and −3.82 pp BF [−4.56, −3.07] relative to SAM. Crop-SAM improves IoU on 318 of 1,020 instances, ties on 50, and worsens on 652. The slightly positive effect in the pilot does not generalize to this sample. Excluding the 10 demo test images, the IoU effect is −3.90 pp [−4.80, −3.02].

### Difficulty strata (test IoU)

| Stratum | GrabCut | SAM | Crop-SAM |
|---|---:|---:|---:|
| Small | 17.13% | 67.88% | 62.96% |
| Thin proxy | 17.13% | 67.11% | 62.47% |
| Low-contrast proxy | 41.75% | 70.82% | 67.69% |
| Complex geometry | 37.77% | 68.98% | 65.48% |
| Crowding proxy | 42.49% | 66.60% | 62.90% |

Each stratum has 255 instances and strata can overlap. Crop-SAM underperforms the full SAM model on every aggregate stratum shown. Boundary F-score is particularly high for small instances partly because the match tolerance is relative to the full image and is large relative to small object dimensions. These proxies describe associations, not causal mechanisms.

## 6. Ablations

![Ablation results](../figures/analysis/ablation_comparison.png)

### Box perturbation
At 0, 5, 10, and 20% coordinate noise, IoU declines from 74.08 to 73.04, 70.58, and 62.39%. At 20%, the paired difference is −11.69 pp [−13.30, −10.16]. Inaccurate spatial prompts cause substantial segmentation deterioration.

### Context
10%, 25%, 50%, and 100% crop context yield 67.89%, 70.28%, 71.19%, 72.62% IoU respectively. Boundary F-score similarly increases from 70.41 to 75.87%, still below full SAM. The result supports retaining context in this inference design, while not proving a specific transformer mechanism.

### Mask candidate selection
With multiple masks, SAM uses its own quality score, not ground truth, to pick a prediction. IoU improves from 74.08 to 75.39% (+1.31 pp [0.50, 2.12]), while Dice improves 1.29 pp. Recall increases from 83.89 to 88.94%; precision drops from 85.26 to 82.91%. BF increases 0.38 pp [−0.26, 1.01], which is inconclusive. The configuration is a post-hoc comparison, not a separately validated replacement.

## 7. Failure analysis

See [five analyzed full-test examples](FAILURE_CASES.md). The error taxonomy is grounded in the actual masks but selection proxies are not verified causes. Five distinct images were drawn using seed 42 among SAM failures, one per quartile proxy, without picking only dramatic examples. COCO's image-level labels and masks may omit very fine visual details.

## 8. Limitations and future work

The results apply to the selected COCO sample, pretrained SAM ViT-B and a fixed box-prompt protocol. Training-source overlap with COCO is unknown. Ground-truth boxes provide spatial localization and do not test automatic detection accuracy. Crop padding changes context and effective scale jointly; separating these effects would require additional controlled tests. Boundary tolerance favors very small objects. Test ablations were predeclared and should not be used retrospectively to optimize a new model and then claim independent test performance. Future work could validate adaptive crop selection or point-based refinement on a fresh dataset.

## 9. Conclusion

Standard SAM provides a clear improvement over GrabCut in segmentation quality. Crop-SAM does not provide a general improvement, despite successes in particular images. Prompt precision and adequate scene context are important, and confidence-based multi-mask inference provides a modest improvement in region overlap. The project demonstrates that both quantitative and visual analyses are necessary to characterize the limits of foundation models.

## References

- Ruiwen He, Computer Vision Lecture 1 slides 18, 37, 110–111; Lecture 2 slides 13, 74–75.
- Kirillov et al. (2023), Segment Anything, https://arxiv.org/abs/2304.02643; implementation: https://github.com/facebookresearch/segment-anything.
- Rother, Kolmogorov, Blake (2004), GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts, https://doi.org/10.1145/1015706.1015720.
- Lin et al. (2014), Microsoft COCO: Common Objects in Context, https://arxiv.org/abs/1405.0312.

All numeric sources are the reproduced CSV outputs under results/; statistical_analysis.py verifies pair identities and calculates the intervals. Implementation dependencies and development attribution are documented in the repository README.
