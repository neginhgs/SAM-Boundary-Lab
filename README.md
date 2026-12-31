# SAM Boundary Lab: Beyond Segment Anything

**ESILV Computer Vision — Final Project, Topic 4: SAM Boundary Probing**

**Group members:** Negin Haghshenas and Seyedhadi Mirabmortazavi

## 1. Task definition and motivation

We investigate prompt-conditioned binary instance segmentation: given an RGB image and an object bounding box, predict that object's pixel mask. We compare a classical foreground extractor with a pretrained vision foundation model and test a simple object-centric inference variant. Our questions are:

1. How does SAM differ from GrabCut on the same objects and prompts?
2. Which geometric and visual characteristics correlate with segmentation failures?
3. Can cropping around the object improve mask boundaries, and how sensitive is inference to prompt perturbation and context?

The project directly follows Ruiwen He's course:
- Lecture 1, slide 18 (Segmentation): pixel-level output rather than image labels.
- Lecture 1, slide 37 (Key Concept: Edge Detection): boundaries and classical visual features.
- Lecture 1, slides 110–111 (SAM: Segment Anything): foundation-model and promptable segmentation motivation.
- Lecture 2, slide 13 (Metric 1: IoU): overlap evaluation.
- Lecture 2, slides 74–75 (SAM architecture and prompting): ViT image encoder, prompt encoder, mask decoder, and point/box prompts. The slide illustrates ViT-H; this project uses the smaller ViT-B variant. SAM itself accepts spatial prompts, not free text.

## 2. Dataset

**MS COCO 2017**, instance segmentation: https://cocodataset.org/#download

COCO has 80 annotated object categories; train2017 contains 118,287 images and val2017 contains 5,000. We use only val2017 because its ground-truth instance masks are publicly available; the official test annotations are not included. Our **own held-out test split** is separate from the official COCO challenge test split.

| Local split | Images | Purpose |
|---|---:|---|
| Training | 0 | No training: classical and pretrained methods |
| Validation | 100 | Development, checking frozen protocol |
| Test | 400 | Held-out comparisons and predeclared ablations |

Seed 42; sample eligible image IDs without replacement, then sample up to 3 non-crowd instances per image with area >=16 pixels and box width/height >=2 pixels. Exact instance counts depend on the manifest and are reported by evaluation. The demo uses the first 10 images of each fixed split. No image ID may occur in both splits. Ground-truth boxes are the spatial prompts, with a fixed 5% expansion on each side, used for all methods. Ground-truth mask pixels are not model inputs. This is object-conditioned segmentation, not automatic detection or a COCO detection leaderboard submission.

The dataset provides real objects across diverse scales, textures and backgrounds, paired with pixel masks. Annotation quality is a limitation: polygon boundaries can be coarse and omit very fine detail; visibility, transparency and camouflage are not explicitly labeled. We avoid claiming these properties from proxies alone.

**License:** COCO annotations are CC BY 4.0; images retain individual rights and are subject to Flickr terms and image-specific licenses. See https://cocodataset.org/#termsofuse. The repository excludes the dataset and large images. Individual photograph licenses govern redistribution and attribution.

## 3. Methods

- **GrabCut (baseline):** iterated graph-cut foreground/background segmentation initialized by exactly the same box. OpenCV implementation, 5 iterations; no neural network.
- **SAM (comparison):** official pretrained SAM ViT-B. Full image embedding plus bounding-box prompt, returning a binary mask. No fine-tuning.
- **Crop-SAM (our experimental variant):** expand the prompt box by 25% of width and height on each side, clip to image, encode this crop, shift the prompt to crop coordinates, infer the mask, map it back to full image. It increases relative object resolution but may remove useful context. This is an experimental modification, not a claim of a novel published model or guaranteed improvement.

The implementations are in `src/models/`; geometry, dataset loading, evaluation, reports and ablation orchestration are project code. Official SAM and OpenCV are dependencies rather than copied code.

## 4. Installation and reproduction

Python 3.12 recommended. An NVIDIA GPU is recommended. The full experiment was successfully run on Apple Silicon CPU; RTX 4050 GPU inference remains unmeasured. CPU inference is supported and will be slower. Use a clean virtual environment.

```bash
python -m venv .venv
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
# Windows Git Bash:
# source .venv/Scripts/activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
```

For Windows/Linux NVIDIA CUDA 12.1 builds:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

For CPU or macOS: install `torch==2.5.1 torchvision==0.20.1` from the default package index (on Windows/Linux CPU you may use https://download.pytorch.org/whl/cpu), then install requirements. The project selects CUDA when available, otherwise CPU. You can explicitly set `device: cpu` in the YAML.

### Dataset + model weights

Quick demo (20 selected images total, same manifest as the full experiment):

```bash
python -m scripts.download_dataset --demo
python -m scripts.download_weights
python run.py --demo
```

Full experiment (500 selected images total):

```bash
python -m scripts.download_dataset
python -m scripts.download_weights
python run.py
# equivalent: bash run.sh
```

The downloader obtains the official train/validation annotation ZIP but extracts only instances_val2017.json, then downloads the selected images individually from the official COCO image host. It skips files that already exist. Demo and full runs use separate result folders. Dataset images and weights are gitignored.

Manual download URLs if automatic download fails:
- https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip — extract only annotations/instances_val2017.json into data/annotations/.
- https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip — optional full validation image archive; extract val2017/ into data/ (NOT required if downloader works).
- https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth — put in weights/.

If using manual extraction, rerun `python -m scripts.download_dataset` to create the split manifest and check selected paths. Do not download train2017 or test2017.

Baseline-only smoke experiment:
```bash
python -m scripts.download_dataset --demo
python run.py --baseline --demo
```

Core tests: `python -m unittest discover -s tests -v`.

Full CPU inference took approximately 0.43 / 2.12 / 2.19 s per test object for GrabCut/SAM/Crop-SAM, respectively. Total wall-clock time was not instrumented; allow several hours for reproduction, especially the ablations. If CUDA OOM occurs, use CPU or reduce image count only for demo; do not silently change test protocol for one method. A full run writes compressed masks, so allow extra disk space.

## 5. Results

The complete evaluation was executed on an Apple Silicon MacBook Air (CPU, Python 3.12.16; PyTorch 2.5.1). Validation: 100 images, 260 object instances. Test: 400 images, 1,020 object instances. The same annotations and box prompts were used for all methods; the two image splits are disjoint.

| Method | Mean IoU | Mean Dice | Mean boundary F-score | Precision | Recall | Pixel accuracy | Mean seconds/object |
|---|---:|---:|---:|---:|---:|---:|---:|
| GrabCut | 41.26% | 49.28% | 38.50% | 55.24% | 52.07% | 95.90% | 0.430 |
| SAM ViT-B | **74.08%** | **82.97%** | **77.33%** | **85.26%** | **83.89%** | **97.21%** | 2.117 |
| Crop-SAM | 70.28% | 80.04% | 73.51% | 84.32% | 79.71% | 97.19% | 2.194 |

![Full test metrics](figures/analysis/main_comparison.png)

Standard SAM improves IoU by 32.82 percentage points over GrabCut. Our fixed 25% Crop-SAM variant loses 3.80 points of IoU and 3.82 points of boundary F-score compared with standard SAM, although it improves individual cases. Crop-SAM improves IoU on 318 objects, ties on 50, and worsens on 652.

**Paired uncertainty.** We added 10,000 seeded image-cluster bootstrap resamples, preserving object multiplicity within each image, to estimate exploratory percentile 95% confidence intervals for mean paired differences. SAM − GrabCut IoU: +32.82 pp [30.27, 35.36]; Crop-SAM − SAM: −3.80 pp [−4.69, −2.90]. Excluding the 10 previously inspected demo test images leaves 390 images/994 objects and confirms the same direction (SAM 74.00%, Crop-SAM 70.09%). The full test includes the pilot; no main parameters were changed as a result of the pilot. The exclusion is a sensitivity analysis, not a new experiment.

IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN). Boundary F-score uses symmetric matching within max(1 pixel, 0.005 × image diagonal), with boundaries defined by 4-connected binary erosion. Pixel accuracy is supplementary because background can dominate. IoU and Dice overlap mathematically; boundary F-score supplies complementary information. All metrics are macro averages per object, not area-weighted; multiple objects from the same image are correlated. The relative boundary tolerance can be generous for very small masks.

Outputs and provenance: [test summary](results/main/summary.csv), [validation summary](results/validation/summary.csv), [paired data](results/main/per_instance.csv), [manifest](results/main/split_manifest.json), [environment](results/main/environment.json), [bootstrap](results/analysis/paired_bootstrap.csv). Reproduce the post-hoc calculations without model inference using `python -m scripts.statistical_analysis`, and regenerate the polished plots using `python -m scripts.plot_final_results`.

## 6. Ablations

Each condition evaluates the same 1,020 test objects (10,200 condition–object evaluations total). Main settings were fixed in advance; ablation findings do not retroactively redefine the principal method.

| Box coordinate noise | IoU | Dice | Boundary F-score |
|---|---:|---:|---:|
| 0% | 74.08% | 82.97% | 77.33% |
| 5% | 73.04% | 82.05% | 76.44% |
| 10% | 70.58% | 79.65% | 74.39% |
| 20% | 62.39% | 72.18% | 68.29% |

Increasing perturbation degrades region and boundary metrics; the 20% condition loses 11.69 pp IoU relative to the unchanged prompt. Spatial prompt precision matters.

| Crop context | IoU | Dice | Boundary F-score |
|---|---:|---:|---:|
| 10% | 67.89% | 77.77% | 70.41% |
| 25% (main) | 70.28% | 80.04% | 73.51% |
| 50% | 71.19% | 80.67% | 74.78% |
| 100% | 72.62% | 81.82% | 75.87% |

All tested cropping settings underperform full-image SAM. Increasing surrounding context steadily improves the three metrics in this sweep, consistent with context helping recognition, though the experiment does not isolate a causal mechanism.

| Candidate selection | IoU | Dice | Boundary F-score |
|---|---:|---:|---:|
| Single mask | 74.08% | 82.97% | 77.33% |
| Multiple masks | 75.39% | 84.26% | 77.71% |

Confidence-based candidate selection improves IoU by 1.31 pp [0.50, 2.12] and recall by 5.05 pp, while precision falls by 2.36 pp. The boundary change is small (+0.38 pp; interval [−0.26, 1.01]), so the evidence of boundary improvement is inconclusive.

![Ablations](figures/analysis/ablation_comparison.png)

## 7. Failure cases

The [complete analysis](docs/FAILURE_CASES.md) includes five distinct full-test examples with original image, ground-truth mask, predicted masks, error overlay and proposed fixes. The proxy categories are selected with seed 42 from quartile strata among instances where IoU or boundary F-score < 0.70.

| Failure proxy | Target | SAM IoU | Crop-SAM IoU |
|---|---|---:|---:|
| Small object | Orange | 63.64% | 84.62% |
| Thin visible region | Person | 67.15% | 58.19% |
| Low-contrast boundary | Cow | 91.02% | 90.75% |
| Complex geometry | Chair | 53.15% | 57.18% |
| Crowding / part–whole ambiguity | Sandwich | 42.11% | 42.11% |

Each failure is discussed as an observed error plus a hypothesized explanation, not a demonstrated cause. Raw and processed figures remain subject to the original COCO photographs’ image-specific licenses.

## 8. Lessons learned

- Foundation-model embeddings are much more robust than classical foreground extraction in this evaluation, albeit with higher CPU inference cost.
- Enlarging the target via cropping does not guarantee better segmentation; losing context appears detrimental on this sample. Crop-SAM also performs worse on all five quartile proxy subgroups overall.
- Precise prompts matter, and candidate selection can increase recall with a precision trade-off.
- A high pixel accuracy and even a high IoU can conceal boundary errors; multiple complementary metrics and visual inspection are necessary.
- The demo suggested a slight crop benefit that reversed across the full dataset. The sample size and per-image correlation matter. The experiment is prompt-conditioned, uses only COCO, and does not establish zero-shot absence of pretraining overlap.

See [research report](docs/RESEARCH_REPORT.md) for the complete analysis.

## 9. Individual contributions

The project workstreams are divided between Negin Haghshenas (dataset, classical baseline, experimental execution, metrics and statistical analysis) and Seyedhadi Mirabmortazavi (SAM and Crop-SAM method review, ablation pipeline review, visual failure analysis and reproducibility checks). Both members share responsibility for technical review and presentation preparation. See [individual contributions](docs/CONTRIBUTIONS.md) for the workstream allocation.

## 10. References and third-party code

- Course PDFs: Ruiwen He, Computer Vision Lecture 1 slides 18, 37, 110–111; Lecture 2 slides 13, 74–75.
- Kirillov et al. (2023), Segment Anything, https://arxiv.org/abs/2304.02643; official implementation and Apache-2.0 model: https://github.com/facebookresearch/segment-anything.
- Rother, Kolmogorov, Blake (2004), GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts, https://doi.org/10.1145/1015706.1015720; OpenCV: https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html.
- Lin et al. (2014), Microsoft COCO: Common Objects in Context, https://arxiv.org/abs/1405.0312; COCO annotations and API https://github.com/cocodataset/cocoapi.
- NumPy, SciPy, Pillow, Matplotlib, PyTorch and PyYAML used as libraries.
- Development assistance: AI-assisted repository scaffolding and drafting.

