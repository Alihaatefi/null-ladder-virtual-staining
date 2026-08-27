# Survey protocol: does label-free prediction work report null baselines?

Written BEFORE scoring any paper, so the criterion cannot drift to suit the result.

## The question

The manuscript's contribution (i) rests on a premise it currently declines to
evidence: that work in this area does not report predictors carrying no
input-specific information, so a reported correlation cannot be placed against a
floor. This survey measures that premise. Either outcome is reportable:

- If few papers report such a baseline, the ladder is an advance.
- If many do, the manuscript is repackaging standard practice and must be reframed.

The result is not known in advance and will be reported as found.

## Inclusion

A paper is IN SCOPE if it trains a model to predict a fluorescence, histological or
otherwise stained image from a label-free input (brightfield, phase contrast,
quantitative phase, autofluorescence, DIC, holography), and evaluates that
prediction with an image-similarity or correlation metric.

EXCLUDED: classification or regression to a scalar label; segmentation; denoising or
super-resolution without a stain-prediction target; reviews and surveys; papers where
no quantitative image-similarity evaluation is reported.

## The binary score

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

## Scoring rules

1. Every verdict must be supported by a quoted sentence or a named table/figure from
   the paper, plus the URL used. A verdict with no evidence is recorded as UNKNOWN.
2. UNKNOWN is used when the full text could not be accessed, or when the evaluation
   section is ambiguous. UNKNOWN is reported, not silently dropped.
3. Scoring is on what the paper reports, not on what its data would have allowed.
4. Where a paper reports a baseline that is arguably input-dependent, the ambiguity is
   recorded in a note rather than resolved silently.

## Sampling frame and its limitation

The frame is: label-free stain-prediction papers cited in this manuscript, plus
papers found by systematic search of the same literature. Accessibility shapes the
achievable sample, because closed-access full texts cannot be scored. This is a real
limitation and will be stated: open-access papers may differ systematically from
closed ones, and the survey measures reporting practice in the accessible subset.

The sample is therefore described as a bounded survey, not a census, and the
manuscript will say so.


---

# Search record (added 2026-08-26, after a referee noted the frame was undocumented)

A referee correctly objected that the word "systematic" was doing work this record
did not support, and that roughly half the frame was the authors' own citation list,
which is not an unbiased sample. Both points are conceded. What was actually done is
recorded here so the survey can be judged on it, and the manuscript no longer calls
the search systematic.

## How the 13 were assembled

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

## What this is and is not

This is a convenience sample of 13, not a systematic review. There was no
bibliographic database, no controlled search string, no PRISMA-style screening
record, and no count of records screened and excluded. Selection favoured papers with
accessible full text, because a paper that cannot be read cannot be scored.

The consequence for the claim: 0 of 13 does not establish that the field does not
report null floors. By the rule of three, an observation of 0 in 13 is consistent
with a population rate up to about 23% at 95% confidence. The defensible statement is
therefore an upper bound, and that is how the manuscript now words it.

## Reliability

Scored twice. The first pass was single-rater assisted scoring; a referee noted this
was thin given that the same pipeline had produced one documented fabrication
incident (recorded in RESULT.md). A second rater then scored all 13 independently,
under a deliberately different procedure: extract every comparator first, classify
each as input-dependent or input-independent, and only then reach a verdict. The
second rater was not shown the first rater's verdicts. Agreement is reported in
RESULT.md.
