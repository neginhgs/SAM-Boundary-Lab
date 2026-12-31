# Experimental protocol

## Dataset and sampling

MS COCO 2017 validation images supply the RGB images, bounding boxes and instance masks. The experimental dataset uses a fixed manifest with seed 42, 100 validation images and 400 disjoint test images. Eligible instances are non-crowd annotations with mask area of at least 16 pixels and box width and height of at least 2 pixels. A maximum of three instances per image is sampled. No local model training or fine-tuning is performed.

## Controlled comparison

The three methods receive the same image, target instance and annotation-derived box expanded by 5%. Ground-truth masks are reserved for evaluation and post-hoc difficulty characterization. The fixed main configurations are GrabCut with five iterations, full-image SAM ViT-B with single-mask output, and Crop-SAM with 25% additional context padding. Masks are evaluated in the original image coordinates.

## Ablations

The three controlled ablations vary one factor at a time: bounding-box perturbation (0%, 5%, 10%, 20%), crop context padding (10%, 25%, 50%, 100%), and single versus multiple mask output. The same 1,020 test instances are used for each condition. Multiple-mask selection uses the model's predicted quality score rather than ground-truth overlap.

## Evaluation and uncertainty

The primary metrics are mean per-instance IoU, Dice and boundary F-score. Pixel precision, recall and accuracy are supplementary. Comparisons use paired instance-level results, and image-cluster bootstrap intervals account for dependence between instances in the same photograph. Runtime is measured on the recorded hardware.

## Failure analysis

Five distinct images are sampled with seed 42 from difficulty-proxy quartiles among SAM failures defined by IoU or boundary F-score below 0.70. The qualitative analysis distinguishes observed errors from plausible explanations. The proxies describe associations rather than established causal mechanisms.

## Limitations

COCO polygon annotations may omit fine detail, dataset categories are not necessarily balanced, and pretrained SAM's overlap with COCO is unknown. The protocol evaluates box-prompted segmentation, not automatic detection. Test ablations characterize fixed experimental conditions rather than providing an independent evaluation of a model selected using the test results.
