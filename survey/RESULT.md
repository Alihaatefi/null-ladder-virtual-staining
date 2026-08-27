# Survey result: null-baseline reporting in label-free stain prediction

Protocol fixed in advance: see PROTOCOL.md. Scored 13 papers, all in scope.

## Result

| verdict | n |
|---|---|
| reports a metric-matched input-independent predictor | **0** |
| does not | **13** |
| could not determine | 0 |

## Per paper

| paper | verdict | what it compares against | metric |
|---|---|---|---|
| `christiansen2018` | NO | Human inter-observer agreement: four biologists' annotations on the TR; Other trained deep architectures: modified U-Net (Ronneberger et al. 2 | Pearson correlation rho be, True-vs-predicted pixel-in |
| `ounkomol2018` | NO | Theoretical upper bound / noise ceiling C_max = SNR/(1+SNR), estimated; Training-set-size sweep for the DNA and nucleoli models (Supplementary | Image-wise Pearson correla, C_max, the SNR-derived the |
| `rivenson2019` | NO | None that is metric-matched and input-independent: SSIM and YCbCr diff; Transfer-learning initialization vs. training from scratch with random | SSIM, YCbCr brightness |
| `rivenson2019phasestain` | NO | Paired brightfield ground truth of the same histochemically stained ti; Input-perturbation sensitivity analysis: SSIM of the network output wh | SSIM, SSIM as a function of phas |
| `crosszamirski2022` | NO | U-Net trained with L1 loss (the authors' own first trained model); conditional WGAN-GP (cWGAN-GP) | Mean absolute error, Mean squared error |
| `atwell2023` | NO | No null / input-independent predictor of any kind (no constant or mean; In-domain vs out-domain test sets (generalization split of the authors | Pearson correlation coeffi, Pearson rho as a function  |
| `sinha2024` | NO | Own pre-processing ablation: the same fnet model trained on raw (non-d; Informal reference to the Pearson correlation (>0.6 for DNA) reported  | Pearson correlation coeffi, SSIM |
| `liu2025cytoland` | NO | Previously published 2.5D U-Net architecture, compared on PCC (nuclei); Four of the authors' own virtual-staining models translating between c | Pearson correlation coeffi, Average precision at IoU 0 |
| `flim2024` | NO | Same pix2pix+DISTS model trained on greyscale autofluorescence intensi; Same model trained on alpha-FLIM false-colour lifetime images with nor | NRMSE, NMI |
| `adipocyte2021` | NO | Authors' own base dense U-Net trained with L1/MAE loss only (nuclei an; L1 + L_BCE (LUPI segmentation decoder added) | Mean absolute error, Structural similarity inde |
| `htsgeneralize2024` | NO | In-distribution trained Pix2PixHD virtual-staining 'baseline model' tr; Cross-condition trained models of the authors' own architecture (train | SSIM, PSNR |
| `plantcell2024` | NO | Off-target (cross-channel) TOS within the same test images: virtually ; Morphometric agreement of virtual-staining-based segmentation with man | Threshold overlap score, Coefficient of determinati |
| `diffusionsr2024` | NO | cGAN-based state-of-the-art virtual staining models (trained), one per; DDPM-based virtual staining models (trained) | SSIM, PSNR |

## What the comparators actually are

Across all 13 papers the comparators fall into four recurring kinds, none of which
establishes what the metric reads for a predictor blind to the input:

1. other trained models, including prior published methods
2. ablations of the authors' own architecture, loss, inputs or training protocol
3. inter-observer or human-annotator agreement
4. downstream task performance (segmentation, counting, classification)

## The one exception worth naming

Ounkomol et al. report a theoretical UPPER bound, C_max, derived from the
signal-to-noise ratio of the target images: "A theoretical upper bound for model
performance based upon an estimate of signal-to-noise ratio (SNR) of fluorescence
images used for training was determined", plotted as black tick marks in Fig. 1c.

So the field is not innocent of the idea of bounding a correlation. It has a
ceiling tradition and no floor tradition. That sharpens rather than softens the
case for the ladder, and it means our noise ceiling is the *less* novel half of
our own contribution, which the manuscript should say.

## Limitations, stated plainly

- Bounded survey, not a census. 13 papers, chosen as the label-free stain-prediction
  work cited in this manuscript plus papers found by systematic search.
- Accessibility shaped the sample. Closed-access full texts cannot be scored, and
  open-access papers may differ systematically from closed ones.
- The criterion is deliberately narrow. A paper comparing against three prior
  trained models scores NO here, which is a statement about floors and not about
  the quality of that paper's evaluation.
- Scoring was assisted, then spot-checked. Ounkomol et al. was independently
  re-verified by the author against the Europe PMC full text: the C_max quotes
  reproduce, and a keyword sweep for shuffle/permute/scramble/mismatch/chance/
  constant-predictor/dataset-mean/null-model/negative-control returns zero hits
  (the single 'template' hit is cross-correlation template matching used for image
  registration, not a predictor).
- One assessor reported that an automated page-summary tool produced fabricated
  baseline claims for Liu et al.; that summary was discarded and the verdict was
  taken from locally extracted PDF text. Recorded here because it is a real hazard
  in this kind of survey.


---

# Correction after independent re-scoring of Christiansen et al. (2026-08-26)

The first pass recorded 13 of 13 as NO. Independent re-scoring of Christiansen et al.
against the full author manuscript found something the first rater missed, and the
headline count is revised accordingly.

## What was found

STAR Methods, "Training loss":

> "The model losses are calculated as the cross-entropy errors between the predicted
> distributions and the true discretized pixel intensity. **These cross-entropy losses
> are scaled such that a uniform predictor will have an error of 1.0.**"

A uniform predictor over the 256 intensity values carries no information about which
input it was given. So the paper does anchor a metric to a chance-level, input-
independent predictor, and Figs. S4A and S4B are reported on that scale, meaning a
reader can see where chance sits.

## Why it is not a clean YES

The anchor is under the training cross-entropy loss, not under Pearson, which is the
paper's headline evaluation metric and the one every quoted result uses (rho = 0.87
for nuclei, 0.85 for propidium iodide, 0.84 for TuJ1, 0.95 for CellMask). The paper
never reports what a uniform or any other input-independent predictor scores in
Pearson on its test set. It is a normalisation convention for a training curve, not a
scored evaluation baseline.

## Revised statement

The defensible claim is now two-part rather than one:

- Under the headline image-similarity metric each paper reports, **0 of 13** report a
  predictor carrying no information about the specific input.
- **1 of 13** anchors a secondary metric, its training loss, to a uniform predictor at
  1.0, which is a chance level in that metric though not in the reported one.

That is a more accurate finding and a more interesting one: the field is not unaware
of the idea of a chance anchor, it is that the anchor does not survive into the metric
that gets quoted. Combined with Ounkomol's C_max upper bound, the picture is that
reference levels do appear in this literature, but in training diagnostics and as
ceilings, and essentially never as a floor under the correlation that the abstract
reports.

## Note on process

This was caught only because the paper was scored a second time, by a different
procedure, after the automated rater could not access it and the author scored it by
hand from the full text. It is the clearest evidence in this survey that the
double-scoring was worth doing, and it is also a caution: the first-pass count would
have been published as a clean 13 of 13 without it.
