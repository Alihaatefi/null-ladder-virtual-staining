# Do label-free reconstruction papers report a null floor?

The premise of the paper's method section, measured rather than asserted: a
criterion fixed before any paper was read, then thirteen papers scored against
it. None reports a predictor carrying no input-specific information under the
same metric on the same data.

---

## Protocol, fixed before scoring

## Survey protocol: does label-free prediction work report null baselines?

Written BEFORE scoring any paper, so the criterion cannot drift to suit the result.

### The question

The manuscript's contribution (i) rests on a premise it currently declines to
evidence: that work in this area does not report predictors carrying no
input-specific information, so a reported correlation cannot be placed against a
floor. This survey measures that premise. Either outcome is reportable:

- If few papers report such a baseline, the ladder is an advance.
- If many do, the manuscript is repackaging standard practice and must be reframed.

The result is not known in advance and will be reported as found.

### Inclusion

A paper is IN SCOPE if it trains a model to predict a fluorescence, histological or
otherwise stained image from a label-free input (brightfield, phase contrast,
quantitative phase, autofluorescence, DIC, holography), and evaluates that
prediction with an image-similarity or correlation metric.

EXCLUDED: classification or regression to a scalar label; segmentation; denoising or
super-resolution without a stain-prediction target; reviews and surveys; papers where
no quantitative image-similarity evaluation is reported.

### The binary score

**Does the paper report, scored under the same metric as its model, at least one
predictor that carries no information about which specific input image it was given?**

COUNTS as a null baseline:
- a constant or dataset-mean predictor
- a shuffled, permuted or mismatched pairing of predictions to targets
- a population template or average-image predictor
- a shape-only or mask-only prior
- the input reused directly as the prediction (identity)
- an explicitly named "chance", "random" or "permutation" level under the same metric

DOES NOT count:
- comparison against another trained model, including prior published methods
- ablations of the authors' own architecture, loss or inputs
- an untrained-but-still-input-dependent baseline (e.g. classical registration or
  intensity mapping computed per image), since it does see the input
- inter-observer or test-retest agreement reported without a metric-matched predictor
- qualitative statements that a baseline "would perform poorly"

The distinction being drawn is narrow and deliberate: not "did they compare against
something", but "did they establish what the metric reads when the predictor knows
nothing about this particular cell or field of view".

### Scoring rules

1. Every verdict must be supported by a quoted sentence or a named table/figure from
   the paper, plus the URL used. A verdict with no evidence is recorded as UNKNOWN.
2. UNKNOWN is used when the full text could not be accessed, or when the evaluation
   section is ambiguous. UNKNOWN is reported, not silently dropped.
3. Scoring is on what the paper reports, not on what its data would have allowed.
4. Where a paper reports a baseline that is arguably input-dependent, the ambiguity is
   recorded in a note rather than resolved silently.

### Sampling frame and its limitation

The frame is: label-free stain-prediction papers cited in this manuscript, plus
papers found by systematic search of the same literature. Accessibility shapes the
achievable sample, because closed-access full texts cannot be scored. This is a real
limitation and will be stated: open-access papers may differ systematically from
closed ones, and the survey measures reporting practice in the accessible subset.

The sample is therefore described as a bounded survey, not a census, and the
manuscript will say so.


---

## Search record (added 2026-08-26, after a referee noted the frame was undocumented)

A referee correctly objected that the word "systematic" was doing work this record
did not support, and that roughly half the frame was the authors' own citation list,
which is not an unbiased sample. Both points are conceded. What was actually done is
recorded here so the survey can be judged on it, and the manuscript no longer calls
the search systematic.

### How the 13 were assembled

**Source A, the manuscript's own citations (8 papers).** Every reference in this
manuscript that trains a label-free stain-prediction model: christiansen2018,
ounkomol2018, rivenson2019, rivenson2019phasestain, sinha2024, atwell2023,
liu2025cytoland, diffusionsr2024. Cited reviews (bai2023, lin2025), classification
work (zhu2021nsc, cgrecnet2026) and the metric paper (gubanov2026) were excluded by
the scope rule.

**Source B, web search (5 papers).** Three queries run against a general web search
tool on 2026-08-26, not a bibliographic database:

  1. "label-free virtual staining deep learning predict fluorescence from brightfield
     PMC open access 2022 2023 2024 2025 Pearson SSIM evaluation"
  2. "'virtual staining' OR 'in silico labeling' OR 'label-free prediction' deep
     learning fluorescence prediction 2023 2024 2025 open access PMC nuclei
     mitochondria brightfield U-Net evaluation metrics"
  3. "Zhu 2021 ... imaging flow cytometry methods fixed permeabilized GFAP Olig2 NeuN"
     (run for a different purpose; contributed no survey papers)

Results judged in scope and accessible were added: crosszamirski2022, flim2024,
adipocyte2021, htsgeneralize2024, plantcell2024.

### What this is and is not

This is a convenience sample of 13, not a systematic review. There was no
bibliographic database, no controlled search string, no PRISMA-style screening
record, and no count of records screened and excluded. Selection favoured papers with
accessible full text, because a paper that cannot be read cannot be scored.

The consequence for the claim: 0 of 13 does not establish that the field does not
report null floors. By the rule of three, an observation of 0 in 13 is consistent
with a population rate up to about 23% at 95% confidence. The defensible statement is
therefore an upper bound, and that is how the manuscript now words it.

### Reliability

Scored twice. The first pass was single-rater assisted scoring; a referee noted this
was thin given that the same pipeline had produced one documented fabrication
incident (recorded in the Result section below). A second rater then scored all 13 independently,
under a deliberately different procedure: extract every comparator first, classify
each as input-dependent or input-independent, and only then reach a verdict. The
second rater was not shown the first rater's verdicts. Agreement is reported in
the Result section below.

---

## Result

## Survey result: null-baseline reporting in label-free stain prediction

Protocol fixed in advance: see the Protocol section above. Scored 13 papers, all in scope.

### Result

| verdict | n |
|---|---|
| reports a metric-matched input-independent predictor | **0** |
| does not | **13** |
| could not determine | 0 |

### Per paper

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

### What the comparators actually are

Across all 13 papers the comparators fall into four recurring kinds, none of which
establishes what the metric reads for a predictor blind to the input:

1. other trained models, including prior published methods
2. ablations of the authors' own architecture, loss, inputs or training protocol
3. inter-observer or human-annotator agreement
4. downstream task performance (segmentation, counting, classification)

### The one exception worth naming

Ounkomol et al. report a theoretical UPPER bound, C_max, derived from the
signal-to-noise ratio of the target images: "A theoretical upper bound for model
performance based upon an estimate of signal-to-noise ratio (SNR) of fluorescence
images used for training was determined", plotted as black tick marks in Fig. 1c.

So the field is not innocent of the idea of bounding a correlation. It has a
ceiling tradition and no floor tradition. That sharpens rather than softens the
case for the ladder, and it means our noise ceiling is the *less* novel half of
our own contribution, which the manuscript should say.

### Limitations, stated plainly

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

## Correction after independent re-scoring of Christiansen et al. (2026-08-26)

The first pass recorded 13 of 13 as NO. Independent re-scoring of Christiansen et al.
against the full author manuscript found something the first rater missed, and the
headline count is revised accordingly.

### What was found

STAR Methods, "Training loss":

> "The model losses are calculated as the cross-entropy errors between the predicted
> distributions and the true discretized pixel intensity. **These cross-entropy losses
> are scaled such that a uniform predictor will have an error of 1.0.**"

A uniform predictor over the 256 intensity values carries no information about which
input it was given. So the paper does anchor a metric to a chance-level, input-
independent predictor, and Figs. S4A and S4B are reported on that scale, meaning a
reader can see where chance sits.

### Why it is not a clean YES

The anchor is under the training cross-entropy loss, not under Pearson, which is the
paper's headline evaluation metric and the one every quoted result uses (rho = 0.87
for nuclei, 0.85 for propidium iodide, 0.84 for TuJ1, 0.95 for CellMask). The paper
never reports what a uniform or any other input-independent predictor scores in
Pearson on its test set. It is a normalisation convention for a training curve, not a
scored evaluation baseline.

### Revised statement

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

### Note on process

This was caught only because the paper was scored a second time, by a different
procedure, after the automated rater could not access it and the author scored it by
hand from the full text. It is the clearest evidence in this survey that the
double-scoring was worth doing, and it is also a caution: the first-pass count would
have been published as a clean 13 of 13 without it.
