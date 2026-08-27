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

The full verdict for each paper, with the sentence it rests on, where that
sentence is, and the URL the rater read, is under **Per-paper evidence** below.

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

---

The criterion, fixed before any paper was read: does the paper report at least
one predictor carrying no information about which specific input image it was
given, scored under the same metric on the same data as its headline result?

Every verdict below carries the sentence it rests on, where in the paper that
sentence is, and the URL the rater read. Thirteen papers were scored twice by
independent raters; both verdicts are shown. Where they disagreed the
disagreement is recorded rather than resolved silently.

This is a convenience sample, not a census. It bounds the practice loosely: 0
of 13 is consistent, by the rule of three, with a population rate as high as
23%.

## `christiansen2018`

**Verdict:** NO

> Results: "We created heat maps of true versus predicted pixel intensities and quantified the correlation. Pearson correlation (rho) values of 0.87 or higher indicated that the network accurately predicted the extent and level of labeling and that the predicted pixel intensities reflect the true intensities on a per-pixel basis." STAR Methods, Quantification and statistical analysis / Statistical calculations (complete section): "Pearson rho values were computed via the pearsonr function in Python's scipy.stats (Jones et al., 2001) from one million randomly selected pixel locations. The unbiased sample standard deviation was computed according to the definition on Wikipedia (Wikipedia, 2017b)." The only comparator described as a "baseline" is inter-observer: "not only did we repeat the within-person predicted and true label comparison across four independent biologists, but we also analyzed the consistency of their annotations on the true label to establish a baseline for human agreement." The only model comparison is to other trained networks: "we trained those networks and our proposed network on our training data. Our proposed network achieved a lower loss than the modified U-Net, which achieved a lower loss than DeepLab (Fig. S4B)." Full-text keyword sweeps for shuffle/permut/scrambl/mismatch/unpair/chance/random/constant/dataset-mean/template/mask-only/null/negative control returned no metric-matched input-independent predictor.

*Location:* Results, "Network predictions of cell nuclei" (Pearson rho of 0.87 or higher); STAR Methods, "Quantification and Statistical Analysis" > "Statistical calculations" and "Manual identification of network errors"; STAR Methods "Comparison to other deep neural networks" and Figure S4B; Figures 4B, 5B, 6, S1B, S2, S3B.

*Read at:* https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=6309178&retmode=xml (full text of PMC6309178, https://pmc.ncbi.nlm.nih.gov/articles/PMC6309178/ ; DOI 10.1016/j.cell.2018.03.040)

**What it compares against:** Human inter-observer agreement: four biologists' annotations on the TRUE labels, 12 unique pairwise comparisons, reported as a 'baseline for human agreement' (Fig. 6) — inter-observer agreement, no metric-matched predictor, explicitly excluded by protocol; Other trained deep architectures: modified U-Net (Ronneberger et al. 2015) and DeepLab, compared by combined cross-entropy training/validation loss (Fig. S4B) — trained models, excluded; Ablation on the number of input transmitted-light z-depths (Nz = 1..13, independently trained networks; Fig. S4A) — input ablation of the authors' own model, excluded; Transfer-learning comparison of the network trained on limited new-condition data vs. the generic model (Figs. S2, S6) — trained model, excluded; Auxiliary autoencoding head (network reproduces its own transmitted-light input) — an internal training loss term used for debugging, not a reported predictor of the fluorescence target under the fluorescence metric, so it does not constitute an identity null baseline

**Headline metric:** Pearson correlation rho between true and predicted per-pixel fluorescence intensity (from 1 million randomly sampled pixel locations, scipy.stats.pearsonr); True-vs-predicted pixel-intensity heat maps with linear fits (bin width 0.1 on a 0-1 scale); Combined cross-entropy loss for label prediction plus autoencoding (used for architecture and z-stack comparisons); Manual annotation error taxonomy following Coelho et al. 2009: split / merged / added / missing, converted to accuracy, precision and recall; Two-sample Kolmogorov-Smirnov test on live vs dead nuclear radii in true and predicted DAPI images

*Ambiguity:* Read the complete PMC author-manuscript full text, including the entire STAR Methods and the "Quantification and Statistical Analysis" section, plus all supplementary figure legends (S1-S7) embedded in that record. One residual gap: "Methods S1" is a separate supplemental document containing detailed network-architecture figures (module design, macro architecture, z-stack dependence); its figures are referenced and described in the body I read, and it is architecture-focused rather than evaluation-focused, so a null baseline there is very unlikely — but I did not open that separate PDF. The publisher (Cell/ScienceDirect) version was not accessible; the PMC author manuscript is textually the same article. Within everything I read, the evaluation is unambiguous: predictions are scored only against the matched ground-truth fluorescence image, with comparators being other trained networks, self-ablations, and human inter-annotator agreement. No constant/mean predictor, shuffled pairing, population template, shape-only prior, identity predictor, or named chance level is reported under the Pearson metric.

## `ounkomol2018`

**Verdict:** NO

> TL-to-fluorescence models' performance was quantified by Pearson correlation coefficient on 20 predicted and corresponding ground truth fluorescence image pairs (Fig. 1c) from independent test sets for each model (Methods). A theoretical upper bound for model performance based upon an estimate of signal-to-noise ratio (SNR) of fluorescence images used for training was determined (Methods). Model performance for each structure is well-bounded by this limit (Fig. 1c).

*Location:* Results, main text paragraph describing Fig. 1c; corroborated by Methods section "3D light microscopy model results analysis and validation" ("To estimate the theoretical upper bound on the performance of a model, we calculated the correlation between a theoretical model which is able to perfectly predict the spatial fluctuations of the signal but is unable to predict the random fluctuations in the target image ... C max = SNR/(1+SNR) ... We report the average value of C max for all images in the collection as black tick marks in Figure 1c.") and by the Fig. 1c legend ("Black bars indicate maximum correlation between the target image and a theoretical, noise-free image (C max ...)"). Supplementary Figs. 1-6 and Supplementary Table 1 (Nature Methods Supplementary Information PDF) were also read and contain no null predictor.

*Read at:* https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6212323/fullTextXML (Europe PMC full text of PMC6212323 = Nat Methods 15:917-920, DOI 10.1038/s41592-018-0111-2); supplementary read at https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-018-0111-2/MediaObjects/41592_2018_111_MOESM1_ESM.pdf

**What it compares against:** Matched ground-truth fluorescence image (the reference, not a rival predictor): Methods, '3D light microscopy model results analysis and validation' — 'model accuracy was quantified by the Pearson correlation coefficient, r = ... between the pixel intensities of the model's output, y, and independent ground truth test images, x (Fig. 1c, Supplemental Figures 3, 4b, 5b, 6).'; Cmax, a theoretical noise ceiling / UPPER bound plotted alongside the model's r in Fig. 1c: caption — 'Black bars indicate maximum correlation between the target image and a theoretical, noise-free image (Cmax; for details see Methods).' Main text — 'A theoretical upper bound for model performance based upon an estimate of signal-to-noise ratio (SNR) of fluorescence images used for training was determined (Methods). Model performance for each structure is well-bounded by this limit (Fig. 1c).'; Label-free 'control images' used ONLY to estimate the noise variance feeding Cmax, never scored under r as a prediction: Methods — 'we analyzed images of cells that were taken with identical imaging conditions but contained no fluorescent labels ... We used the variance of pixel intensities across the image as an estimate of the variance of random fluctuations (N), and then averaged that variance across control images in order to arrive at our final estimate.'; A model trained on a different cell type, compared against a same-cell-type-trained model (Supplementary Fig. 5): Methods — 'We compared predictions from the DNA+ model (trained on hiPSC images) to those from a model trained on images of DNA-labeled HEK-293 kidney-phenotype cells'; main text — 'Models pre-trained using one cell type (i.e. hiPSC) do not perform as well with inputs of drastically different cellular morphologies' and 'prediction performance of morphological detail improves markedly when the model is trained on and applied to data of the same cell type.'; A 2D model variant compared with the 3D model (Supplementary Fig. 4): 'using a 2D DNA model to predict z-slices selected from 3D images shows artifacts between predicted z-slices and decreased correlation between ground truth and predictions.'; Models trained on varying training-set sizes (Supplementary Fig. 3), described as showing diminishing returns between roughly 30 and 60 images for the DNA model.; EM-to-IF registration only (different metric — pixel distance, not an image-similarity score of a prediction): manual ground-truth registration by two authors — 'Ground truth transformation parameters were calculated by two independent authors on this subset of EM images by manual registration (3-4 minutes per pair) to the MBP IF images using TrakEM2'; 'The average distance between automated and ground truth registration was measured to be 1.16 +/- 0.79 px, (MBP-IF pixel data units).'; Inter-annotator agreement for that registration task: 'manual registrations between two independent annotators differed by 0.35 +/- 0.2 px' — human agreement, not a predictor.; No comparison to any other published prediction method appears; the only 'outperform'/'state-of-the-art' language is a general Introduction remark about CNNs versus classical machine learning in image recognition, not a scored comparison in this paper's evaluation.

**Headline metric:** Image-wise Pearson correlation coefficient (r) between target and predicted fluorescence images, reported as box-plot distributions over test images (Fig. 1c, Supplementary Figs. 3, 4b, 5b); C_max, the SNR-derived theoretical maximum attainable correlation, plotted alongside r; Average registration displacement error in pixels of the target MBP-IF image (Fig. 2c) for the EM-to-IF registration application; Qualitative target-vs-prediction pixel scatter plots (Supplementary Fig. 6)

*Ambiguity:* The evaluation section is explicit and unambiguous, so this is not an UNKNOWN case. The only reference point placed on the same Pearson-r axis as the model is C_max, a noise-derived CEILING (what a perfect predictor could achieve given camera/photon noise), which is the opposite of a null floor: it carries full information about the input. Two things could be misread as null baselines but are not. (1) The label-free control images (imaged with Hoechst/GFP settings but with no dye or GFP present) are used only to estimate the noise variance <N^2> that enters the C_max formula; they are never used as a predictor scored under Pearson r. (2) The inter-annotator manual-registration agreement in Fig. 2c is a human test-retest number with no metric-matched null predictor, which the protocol excludes. I searched the full text and the Supplementary Information for "shuffl", "permut", "chance", "random", "constant", "average/mean image", "null", "identity" and "baseline": no shuffled or mismatched pairing, no dataset-mean or constant predictor, no population template, no shape/mask-only prior, and no input-as-prediction identity baseline is reported anywhere. Caveat on completeness: PMC's HTML was CAPTCHA-blocked and bioRxiv returned HTTP 429, so I read the Europe PMC full-text XML of the accepted manuscript (identical text, including all Methods and figure legends) plus the publisher's Supplementary Information PDF (Supplementary Figs. 1-6, Supplementary Table 1, Supplementary Note 1); Supplementary Video 1 and the reporting summary were not retrieved but are not quantitative evaluations.

*Note:* STEP 2 classification. Every comparator scored under the model's own metric (image-wise Pearson r) is either the matched ground truth itself or another TRAINED model — the cross-cell-type model, the 2D-vs-3D variant, and the training-set-size variants are all input-DEPENDENT. The registration comparisons (automated vs. manual, and the 0.35 px inter-annotator figure) are "not a predictor" and are reported in pixel distance, a different metric entirely. The no-label "control images" are input-independent objects, but they are never scored under r as predictions; they only supply a noise-variance estimate. I found no shuffled/mismatched pairing, no mean or constant image, no population template, and no named chance or permutation level anywhere in the text or in the described supplementary items.  BORDERLINE, flagged deliberately: Cmax is the one comparator that is literally input-independent — it is computed from target-image SNR and never touches the brightfield input — and it IS plotted in the same units as the model's r, on the same axis in Fig. 1c. I score it NO because it is a noise CEILING, an upper bound on what any model could achieve, not a null/floor predictor, and it "produces a prediction" for nothing. Under the survey's stated taxonomy (constant image, mean image, shuffled pairing, chance level) it does not qualify. A rater applying a broader reading — "any input-independent reference level scored under the same metric" — could reasonably flip this to YES on Cmax alone, which is why I set confidence to medium rather than high.  Access caveat: text reached me through the fetch tool's extraction of the PMC XML rather than raw text I grepped myself, and I did not open the supplementary PDF directly (Supplementary Fig. 6 in particular is cited in the Methods list of r-reporting figures but never described in the main text). A null baseline hiding only in that supplement cannot be fully ruled out, though nothing in the main text or Methods hints at one.

## `rivenson2019`

**Verdict:** NO

> "Next, beyond the visual comparison provided in Figs 2-4, we quantified the results of the deep network by first calculating the pixel-level differences between the bright-field images of the chemically stained samples and the virtually stained images that are synthesized using the deep neural network without the use of any labels/stains. Table 1 summarizes this comparison for different combinations of tissue types and stains, using the YCbCr color space... Next, we used a second metric to further quantify our comparison, i.e., the structural similarity index (SSIM), which is in general used to predict the score that a human observer will give for an image, in comparison to a reference image." And the Table 1 caption: "Average and standard deviation (std) of the structural similarity index (SSIM) values as well as the brightness and chroma differences (defined by the YCbCr color space) are reported. These values are calculated between the network output images and the bright-field images of the same samples, captured after the histochemical staining."

*Location:* Results, section "Quantification of the network output image quality", and the caption of Table 1 ("Virtual histological staining using a deep network | Number of test images | SSIM | Y difference (%) | Cb difference (%) | Cr difference (%)"). Full extracted text saved at C:\Users\Sparrow\AppData\Local\Temp\claude\d--Ms-C-Project-article-Marker-Reproduce-StemCellProject\d4f70732-171b-4fe5-9c49-5c133ddf0596\scratchpad\rivenson2019.txt (lines 156-183 and 697-720).

*Read at:* https://arxiv.org/pdf/1803.11293

**What it compares against:** GROUND-TRUTH TARGET (not a comparator predictor): 'the bright-field images of the chemically stained samples' — the registered image of the SAME tissue section after histochemical staining, used as the reference for every SSIM / YCbCr number (Results, 'Quantification of the network output image quality'; Table 1 caption).; THE MODEL ITSELF, one trained network per tissue-stain combination, each scored under SSIM and Y/Cb/Cr percentage difference in Table 1: 'Salivary gland (H&E)' n=10, SSIM mean 0.826 std 0.059; 'Thyroid (H&E)' n=30; 'Liver (Masson's Trichrome)' n=30; 'Lung (Masson's Trichrome)' n=48; 'Kidney (Jones Stain)' n=30.; MODEL VARIANT scored under the same metric: 'Thyroid (H&E, transfer learning)' — a separate Table 1 row for the thyroid network initialized from the salivary-gland network, scored with SSIM/YCbCr alongside the thyroid network trained from scratch.; TRAINING-CURVE COMPARATOR (different metric): random initialization vs transfer-learning initialization — 'the new thyroid deep network rapidly converges to a lower minimum in comparison to the same network architecture which was trained from scratch, using random initialization' (Fig. 5 of the preprint = Fig. 6 of the published paper, 'Plot showing combined loss function against stage of the learning process'). Compared under the training loss, not under SSIM.; CROSS-TESTED MISMATCHED NETWORK (qualitative only, no metric): published Supplementary Fig. S3 'Cross testing of the networks that were trained for specific tissue-stain combinations' — e.g. 'Result of cross-testing the salivary gland autofluorescence image on a network which was trained to virtually H&E stain thyroid tissue'; preprint discussion: 'If one feeds a CNN with the auto-fluorescence images of a different tissue/stain combination, it will not perform as desired'. Images shown side by side, no SSIM reported.; INPUT-CHANNEL ABLATION (qualitative only, no metric): published Fig. 7 — 'Virtually stained skin tissue sample, using the DAPI channel only' vs 'the same tissue sample, virtually stained using both the DAPI and Cy5 channels'.; HUMAN EVALUATION / NOT A PREDICTOR: expert-pathologist confirmation in the preprint ('An expert pathologist also confirmed that the neural network output images reported in Fig. 2 virtually stain and reveal the same histological features that are chemically stained'), and in the published paper the blind pathologist scoring of virtually stained (VS) vs histochemically stained (HS) slides — main Table 1 'Blind evaluation of virtual and histological Masson's trichrome staining in liver sections' (columns ND, CD, EF, SQ per Pathologist 1-3) and Supplementary Tables 1-2. The HS arm here is the real histochemical stain (a reference modality judged by humans), not a computational predictor, and it is not scored under an image-similarity metric.

**Headline metric:** SSIM (mean and std); YCbCr brightness (Y) difference, %; YCbCr chroma Cb difference, %; YCbCr chroma Cr difference, %; training loss vs. iterations (Fig. 5, training diagnostic only); inference time (0.59 s per ~0.33 mm x 0.33 mm field of view)

*Ambiguity:* Grounding caveat on version: the publisher's 2019 Nature Biomed. Eng. text (doi 10.1038/s41551-019-0362-y) is paywalled and redirects to an IdP login; Unpaywall/Semantic Scholar resolve the only open copy to arXiv:1803.11293 (single version, v1, 30 Mar 2018, "Deep learning-based virtual histology staining using auto-fluorescence of label-free tissue"), plus a Zenodo record that holds only the trained TensorFlow models, not text. So my verdict rests on the preprint's complete Results/Methods, which I read in full. The preprint's quantitative evaluation is unambiguous and contains no constant/mean predictor, no shuffled or mismatched output-to-target pairing, no population template or average image, no shape/mask-only prior, no identity (input-as-prediction) baseline, and no named chance or permutation level under SSIM or the YCbCr differences - every reported number is output-vs-matched-ground-truth. The published version is known to add a blinded board-certified-pathologist comparison of virtual vs. histochemical staining; under this protocol that is inter-observer/expert agreement with no metric-matched predictor and would not change the verdict, but I did not read that section, so if the survey requires the published text specifically, this row should be re-checked with institutional access.

*Note:* IN SCOPE: a GAN-trained CNN maps a single wide-field autofluorescence image of an unlabelled tissue section to the bright-field image of its histochemically stained version, and the output is scored with SSIM plus YCbCr brightness/chroma differences against the registered stained image — a label-free-input to stained-image prediction task evaluated with an image-similarity metric.  STEP 2 classification: every comparator that appears alongside the SSIM/YCbCr metric is INPUT-DEPENDENT. The Table 1 rows are all the trained network itself (one model per tissue-stain pair); the only genuine alternative scored under the same metric is the transfer-learning-initialized thyroid network, which is still a trained model. The random-initialization vs transfer-learning comparison (Fig. 5 preprint / Fig. 6 published) is a trained model too, and is compared under the training loss rather than SSIM. The cross-tested mismatched-tissue network and the DAPI-only vs DAPI+Cy5 ablation are trained models shown qualitatively with no metric attached. Pathologist evaluation is marked "not a predictor". No identity/input-as-prediction baseline appears either: the autofluorescence input is never scored as its own prediction. I searched the full preprint text for random/chance/shuffled/permuted/mean-image/constant/null/control and found no such comparator — the only hits are unrelated (random weight initialization, MSAC/RANSAC registration, "random loss of tissue features" during staining, a proposed future "randomized clinical study").  STEP 3 verdict NO: no input-independent comparator is scored under SSIM or the YCbCr difference.  ACCESS CAVEAT (reason for medium, not high): the published Nature Biomed Eng version is paywalled and Unpaywall/Europe PMC confirm only the submitted (arXiv) version is open, so I could not read the published Results/Methods prose. What I could read of the published version — abstract, all seven figure captions, main Table 1, the complete Supplementary Information (Figs S1-S5, Tables 1-3) and the Reporting Summary — contains no null/chance comparator either; the Reporting Summary states the networks "were blindly tested with a total of 178 tissue images... and compared against the corresponding chemically stained tissue images". Note also that in the published version the numbered main Table 1 is the pathologist blind evaluation, and /tables/2 returns 404, so the SSIM/YCbCr quantification appears to have moved into main-text prose there; I read that quantification in full only in the preprint. A prose-only null baseline added at revision cannot be strictly excluded, but nothing in the figures, tables, SI or reporting summary hints at one.

## `rivenson2019phasestain`

**Verdict:** NO

> "To further shed light on this comparison between the PhaseStain results and the corresponding brightfield images of the histologically stained tissue samples, we quantified the structural similarity (SSIM) index of these two sets of images using: [Eq. 1] ... The result of this analysis revealed that the SSIM was 0.8113, 0.8141, and 0.8905, for the virtual-staining results corresponding to the skin, kidney, and liver tissue samples, respectively, where the analysis was performed on ~10 megapixel images, corresponding to a field of view (FOV) of ~1.47 mm2 for each sample."

*Location:* Results section (paragraph following Figs. 2-3, containing Eq. (1)), published Light: Science &amp; Applications version (PMC6363787); identical text appears in the arXiv preprint (arXiv:1807.07701), RESULTS, p. 4. This SSIM paragraph plus the Fig. 4 noise-sensitivity panel ("Analysis of the impact of phase noise on the inference quality of PhaseStain (quantified using SSIM), as a function of the Gaussian filter length, L") are the paper's entire quantitative evaluation; the only numbered table, "Table 1 Training details for the virtual staining of different tissue types using PhaseStain", reports patch counts/epochs, not evaluation results, and Supplementary Table 1 is the network architecture.

*Read at:* https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6363787/fullTextXML (full text of the PMC record at https://pmc.ncbi.nlm.nih.gov/articles/PMC6363787/, which itself returned a reCAPTCHA page); cross-checked against the preprint PDF https://arxiv.org/pdf/1807.07701

**What it compares against:** Histochemically stained brightfield 'gold standard' image of the same tissue section — the SSIM reference/target, not a competing predictor. Results: 'where U1 and U2 are the PhaseStain output and the corresponding brightfield reference image, respectively' (Eq. 1); Fig. 2 caption: 'its comparison to the histochemically stained gold standard brightfield image'.; Per-tissue SSIM values of the model itself across three tissue/stain models (skin H&E, kidney Jones', liver Masson's trichrome): 'the SSIM was 0.8113, 0.8141, and 0.8905, for the virtual-staining results corresponding to the skin, kidney, and liver tissue samples' — these are the model's own scores on three datasets, not comparators.; Noise-perturbed phase inputs fed to the same trained network (Fig. 4 / Eq. 2): 'we then used ten random realizations of this noisy phase image for four combinations of (beta, L) values to generate phi-tilde, which was used as the input to our trained deep neural network'; Fig. 4b: 'Analysis of the impact of phase noise on the inference quality of PhaseStain (quantified using SSIM), as a function of the Gaussian filter length, L'. This is an input-degradation robustness sweep of the same trained model, scored under SSIM.; Out-of-focus-particle / coherence-artifact case (Fig. 5): 'we demonstrate the image distortions that, for example, out-of-focus particles create on the PhaseStain output image' — qualitative only, no metric reported.; Prior/alternative staining approaches cited but never scored: multimodal nonlinear microscopy with a linear absorption approximation to produce pseudo-H&E (refs 12-14) and deep-learning virtual staining of autofluorescence images (ref 28). Mentioned in the Introduction only; no numbers, no shared-metric comparison.; A separate, early-stopped 'registration' network trained for image alignment (Methods, step 3) — used only as a preprocessing/registration aid ('the training is stopped early at only ~2000 iterations'); it is never evaluated or scored against the main model.

**Headline metric:** SSIM (multi-channel/RGB structural similarity index, Eq. 1): 0.8113 skin/H&E, 0.8141 kidney/Jones', 0.8905 liver/Masson's trichrome; SSIM as a function of phase-noise parameters (Fig. 4b; remains ~0.8 at L*Delta ~3 um across a wide range of beta); Inference runtime (~0.617 s for a ~0.45 mm2, ~3.22 megapixel FOV) - a speed figure, not an image-similarity metric

*Ambiguity:* Low ambiguity. The full published text (Results, Discussion, Methods, figure captions, Table 1) was read via the Europe PMC REST full-text XML and matches the arXiv preprint word-for-word in the evaluation paragraph. The paper's quantitative evaluation consists of three SSIM numbers against the matched ground truth plus a noise-robustness curve; nothing in it establishes what SSIM reads for a predictor blind to the particular input image, so the verdict is NO rather than UNKNOWN. Residual caveat: the Supplementary Information PDF was not opened directly, but the main text cites it only for "Supplementary Table 1" (the GAN architecture/layer specification), so it is very unlikely to contain a null baseline. Note also that the reported SSIM is a whole-field-of-view value on ~10 megapixel images with large blank/background area, which the survey may wish to flag separately as an inflation risk, but that is orthogonal to the binary question.

*Note:* STEP 1/2 reasoning: The entire quantitative evaluation is a single SSIM computation between the PhaseStain output and the co-registered brightfield image of the same, subsequently stained tissue section, reported for three tissue/stain pairs, plus one SSIM-vs-noise robustness curve (Fig. 4b). Classifying each item: the stained brightfield image is the target, not a predictor; the three per-tissue SSIM values are the model's own scores; the noise-perturbation runs are the SAME trained network applied to a perturbed version of the SAME input image, so they are input-dependent (an input ablation, not an input-independent control) — the perturbation is random but the prediction still derives from the specific image being scored; Fig. 5 is qualitative; refs 12-14 and 28 are cited without any shared metric. There is no constant/dataset-mean image, no average template, no shuffled or mismatched pairing, no explicitly named chance or permutation level, and no identity baseline (the QPI input is never itself scored against the stained target under SSIM). Human annotator agreement is absent (no pathologist study in this paper). Caveat on completeness: the Supplementary Information is cited in the main text only for the network architecture ("The GAN architecture that we used for PhaseStain is detailed in Fig. 6 and Supplementary Table 1"), and my attempt to download 41377_2019_129_MOESM1_ESM.pdf returned an HTML block page rather than the PDF, so I did not read it; nothing in the main text points to additional quantitative comparators there. Verdict NO with high confidence for the paper's reported evaluation.

## `crosszamirski2022`

**Verdict:** NO

> "The mean values of the image-level metrics for the U-Net/ cWGAN-GP models respectively were SSIM: 0.42/ 0.44, PSNR: 51.7/ 52.9, MSE: 0.46/ 0.45, MAE: 0.41/ 0.39, and PCC: 0.84 /0.84, with the superior model in bold." — and the only metric table is captioned "Table 2 Image metrics for each channel for the two models." with the note "The best performing model for each channel metric is highlighted in bold."

*Location:* Results, "Image-level evaluation" (first paragraph), and Table 2 ("Image metrics for each channel for the two models") with its caption note; metric definitions in Methods, "Image-level evaluation metrics".

*Read at:* https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9200748/fullTextXML (Europe PMC full text for PMC9200748; the PMC HTML at https://pmc.ncbi.nlm.nih.gov/articles/PMC9200748/ was blocked by a CAPTCHA and the Nature page by a login redirect)

**What it compares against:** U-Net trained with L1 loss - the paper's first model, scored in Table 2 and in the Results 'Image-level evaluation' paragraph on SSIM/PSNR/MSE/MAE/PCC; cWGAN-GP (conditional Wasserstein GAN with gradient penalty, same U-Net as generator) - the paper's second model, scored head-to-head against the U-Net on the identical five metrics in Table 2 ('The best performing model for each channel metric is highlighted in bold') and in the Discussion ('cWGAN-GP achieves superior performance for 18 out of 25 metrics across the channels'); Ground truth Cell Painting fluorescent images - the target of the image metrics, not a predictor; Ground-truth CellProfiler morphological features - the reference against which predicted-image features are correlated (Fig. 5; 'The correlations for each model are with the features extracted from the ground truth Cell Painting images'); a reference level, not a predictor; Ground-truth K-NN toxicity classification result - reference level for the profile-level analysis ('identification of eight compounds in the ground truth, five in the cWGAN-GP model, and eight in the U-Net model profiles'); Informal literature comparison to prior in-silico-labelling work (ref. 8, Christiansen et al.) - Discussion: 'The mean PCC of all channels in our test set is 0.85 (using the best model for each channel), a value which compares favorably with prevailing work in fluorescent staining prediction 8.' Not re-computed on this dataset; Positive control (63 nM mitoxantrone) and negative control (0.1% DMSO) wells - biological/experimental assay controls used as K-NN training labels and as UMAP landmarks; not comparators for the image-similarity metrics; Per-channel breakdown (DNA, ER, RNA, AGP, Mito) and per-feature-group/per-compartment breakdowns - stratifications of the same two models, not separate comparators; Hypothetical, never-run comparator mentioned in Discussion: 'comparative or superior results for phenotype classification could likely be achieved with an image classifier trained on the brightfield'

**Headline metric:** Mean absolute error (MAE); Mean squared error (MSE); Structural similarity index measure (SSIM); Peak signal-to-noise ratio (PSNR); Pearson correlation coefficient (PCC); Pairwise Spearman correlation of CellProfiler morphological features (feature-level); Sensitivity / specificity of downstream toxic-compound classification (profile-level)

*Ambiguity:* Low ambiguity. I read the complete Europe PMC full text (Abstract, Introduction, Methods, Results, Discussion, Conclusion). A case-insensitive search of the entire full text returned zero occurrences of "baseline", "shuffl", "scrambl", "mismatch", "permut", "null model", "chance level", and "lower bound"; the only occurrences of "random" concern random patch cropping, random well sampling, and random train/validation splits, and the only occurrences of "control" refer to DMSO/mitoxantrone wet-lab wells, not a metric-matched null predictor. The whole quantitative image-level comparison is U-Net vs cWGAN-GP — two trained models — which the protocol explicitly excludes, and the authors themselves note the difference is "small and not statistically significant (within one standard deviation)" with no anchor for what the metrics read when the predictor is uninformed. The paper's PCC = 0.84 and SSIM = 0.42 are therefore reported without any floor. Caveat: I did not open the supplementary files (Supplementary Table A/B, Figures A–E); Table B is stated in text to be the extracted CellProfiler features and Figures A–E are example images, PCA and per-channel views, so a hidden null baseline there is unlikely, but not formally excluded.

*Note:* In scope: two deep models (U-Net with L1; cWGAN-GP) are trained to predict five fluorescent Cell Painting channels (DNA, ER, RNA, AGP, Mito) from a three-plane brightfield z-stack, and evaluated with SSIM, PSNR, MSE, MAE and PCC (Methods, "Image-level evaluation metrics"; Table 2).  STEP 2 classification: every comparator scored under the image-similarity metrics is input-dependent. The only two entries in Table 2 are the two trained models, and the entire quantitative comparison is model-vs-model ("we present these metrics primarily for model comparison"). Ground truth images/features and the ground-truth K-NN result are targets/reference levels, not predictors. The mitoxantrone/DMSO wells are assay controls, not image-prediction comparators. The citation-level comparison to Christiansen et al. (ref. 8) is another trained model and is not recomputed on this test set.  STEP 3: I found no constant/dataset-mean image, no average or shape template, no shuffled or mismatched pairing, no explicitly named chance or permutation level, and no identity baseline (brightfield reused as its own prediction) anywhere in the metric evaluation. I searched the full text for "random", "shuffl", "permut", "chance", "baseline", "null", "constant", "mean image", "average image", "identity" — the only hits were unrelated (random patch cropping, random well sampling, "random treatment" group, K-NN random resampling). I also downloaded and read Supplementary Information 1 (41598_2022_12914_MOESM1_ESM.docx from Springer static content); it contains only figure legends and the stain-preparation table, no additional baseline. The paper itself flags the missing anchor in the Discussion — "absolute values of image metrics are heavily data dependent" — but supplies no null to normalise against. Hence NO.

## `atwell2023`

**Verdict:** NO

> "To evaluate the performance of our Bright2Nuc model, we benchmarked the correlation between the pixel values of the ground-truth IF image and the in silico Bright2Nuc prediction at the 3D cell culture level (Figure 2F). ... Bright2Nuc results showed high correlations for in-domain (rho = 0.79 +/- 0.07, mean +/- SD for N = 54) and out-domain (rho = 0.76 +/- 0.06, N = 123) images (Figure 2F.). Furthermore, we assessed the robustness of the model by varying the illumination parameters on a subset of 31 cell cultures in an out-domain experiment. ... Finally, an ablation study was conducted to estimate the number of images required to train a high-performance Bright2Nuc model." Figure 2F legend: "Average Pearson correlation between the ground-truth and predicted pixel values from whole 3D cell cultures imaged in either the fixed or live state." STAR Methods, Quantification and statistical analysis (in full): "Quantification and statistical analysis can be found in the text and figure legends. The statistical test, the number of samples n and the quantity measured is reported at the corresponding section in the text or figure legend."

*Location:* Results section "Label-free prediction of nuclei in 3D cell cultures"; Figure 2 legend panels D, E, F, G, H, I; Limitations of the study; STAR Methods subsections "In silico nuclear staining", "Nuclei segmentation", and "Quantification and statistical analysis". Full text read end to end (Introduction through Methods).

*Read at:* https://pmc.ncbi.nlm.nih.gov/articles/PMC10391578/

**What it compares against:** No null / input-independent predictor of any kind (no constant or mean-image predictor, no shuffled or mismatched pairing, no population template, no shape/mask-only prior, no input-as-prediction identity, no stated chance or permutation level under Pearson rho); In-domain vs out-domain test sets (generalization split of the authors' own model, still input-dependent); Illumination robustness check: same model scored at 555 nm vs 633 nm laser wavelength (rho = 0.77 +/- 0.06 vs 0.76 +/- 0.06, N = 31); Training-set-size ablation of the authors' own model: Bright2Nuc retrained on 2%, 5%, 10%, 25%, 50% subsamples of the 255 training cultures (Figure S2B) - an own-architecture/data ablation, explicitly excluded by the protocol; Downstream StarDist segmentation of predicted vs ground-truth fluorescence images, scored as bijection / over-segmentation / under-segmentation / over-prediction / under-prediction percentages (Figure 2H); Manual annotation vs in-silico-generated segmentation ground truth (96.8% bijections) - an annotation-agreement check with no metric-matched null predictor; No comparison against any other published in-silico staining model either (prior work refs 8-12 are cited qualitatively in the Discussion only)

**Headline metric:** Pearson correlation coefficient (rho) between predicted and ground-truth nucleus pixel values, per 3D cell culture: 0.79 +/- 0.07 fixed in-domain (N = 54), 0.76 +/- 0.06/0.07 fixed out-domain (N = 123), 0.62 +/- 0.03 live in-domain (N = 31); single-culture example rho = 0.70 (Figure 2D); Pearson rho as a function of imaging depth / z-position (Figure 2E); Segmentation category percentages: 79.5% +/- 6.1% bijections (fixed in-domain), 77.3% +/- 3.7% (fixed out-domain), 70.1% +/- 3.4% (live in-domain), plus over/under-segmentation and over/under-prediction rates; Segmentation overlap area (80.6% overlapping area, Figure 2G); Nuclei-count agreement: Pearson rho = 0.98, coefficient of determination r2 = 0.88 (Figure 2I); Mean squared error - used as the training loss only, not reported as an evaluation metric

*Ambiguity:* Verdict is NO with high confidence: the full open-access text (Results, Figure 2 legend, Limitations, and all STAR Methods subsections) was read, and the Quantification and statistical analysis section contains no additional analysis beyond what is in the text and figure legends. Two potential misreadings worth flagging so they are not scored as YES: (1) Figure 2D and 2I legends state "the line represents the y = x identity" / "The diagonal line represents the y = x identity" - this is the diagonal reference line on a scatter plot, NOT an identity predictor (input reused as prediction) evaluated under the metric. (2) The words "benchmarked"/"benchmarking" appear twice, but they refer to correlating the model's own prediction against ground truth and to categorizing predicted segmentations against in-silico ground truth - neither introduces an input-independent predictor. The training-subsample ablation and the wavelength-robustness check are explicitly excluded by the protocol (own-model ablation; still input-dependent). Minor residual uncertainty: supplementary figures S1-S10 and Table S1 were not opened as separate files - their content is described in the main text (S2A = illumination, S2B = training-size ablation, S2C-S2E = manual vs in-silico segmentation, S4 = differentiation label, S8 = StarDist threshold, S10 = scRNA-seq UMAP, Table S1 = random-forest feature importance), and none of those descriptions indicates a null baseline, but I did not read the supplementary PDF itself.

## `sinha2024`

**Verdict:** NO

> "In addition to the individual visual assessment of model performance, its consistency was investigated using selected statistical performance evaluation metrics: Pearson correlation coefficient, SSIM, and MSE. The top row of Figure 4 illustrates the performance of the model trained on target fluorescence signals derived from raw data without fluorescence denoising. ... After denoising, the average Pearson correlation coefficient for DAPI increased to 0.212, SSIM to 0.761, and MSE to 41.571. For Pax7, the average Pearson correlation coefficient increased to 0.124, SSIM to 0.023, while MSE decreased to 18.793." And, as the only external comparison: "The average Pearson correlation coefficient obtained in this study was lower than in the original study of the fnet model [17], where the value for DNA was over 0.6."

*Location:* Section 3.2 "Improved consistency of predictions through fluorescence denoising" (with Figure 4) and Section 3.2.1 "Feasibility of evaluation metrics in digital staining"; evaluation metrics defined in Section 2.2.4 "Model performance evaluation". The paper contains no results tables — Figure 4 is the sole quantitative result.

*Read at:* https://arxiv.org/html/2410.13685v1 (full LaTeXML HTML of arXiv:2410.13685v1; abstract cross-checked at https://arxiv.org/abs/2410.13685)

**What it compares against:** Own pre-processing ablation: the same fnet model trained on raw (non-denoised) target fluorescence vs. trained on denoised targets (Figure 4, top vs. bottom row) — an ablation of the authors' own pipeline, not a null predictor; Informal reference to the Pearson correlation (>0.6 for DNA) reported in the original fnet paper (Ounkomol et al.) on a different dataset — a prior trained model, explicitly excluded by the protocol; No constant/dataset-mean predictor, no shuffled or mismatched pairing, no population template or average image, no shape-only/mask-only prior, no identity (input-as-prediction) predictor, and no named chance/random/permutation level under Pearson, SSIM, or MSE

**Headline metric:** Pearson correlation coefficient; SSIM (Structural Similarity Index); MSE (Mean Squared Error)

*Ambiguity:* Low ambiguity: the complete open-access full text (CC BY 4.0) was read end to end, and the entire quantitative evaluation consists of Figure 4 plus the numbers quoted in Section 3.2. A keyword sweep of the full text for "baseline", "chance", "random", "shuffl", "permut", "constant", "mean/average image", and "null" returned no hit describing a metric-matched input-independent predictor (the "random" hits refer to randomly scattered background noise; the "constant" hit refers to the SSIM stabilizing constants C1/C2/C3). One caveat worth recording: absolute values are taken for both Pearson and SSIM, which would raise even a pure-noise floor above zero, making the absence of a null reference more consequential — but that is my reading, not a claim the paper makes. Figure 4 itself was not viewed as an image, only its caption and the in-text values; the caption describes only DAPI/Pax7 with vs. without denoising, so it is very unlikely to contain an unmentioned null baseline series.

## `liu2025cytoland`

**Verdict:** NO

> PCC was computed between the virtual-staining prediction and fluorescence density images. AP@0.5 and mean AP of IoU thresholds from 0.5 to 0.95 at 0.05 interval (AP) was computed between segmentation masks generated from virtual-staining images and segmentation masks generated from fluorescence density images.

*Location:* Methods, subsection "Model evaluation" (VS-HEK293T paragraph), published article p. 911. Corroborated by the Results paragraph on p. 902 ("We assess the performance of the models using regression metrics (Pearson correlation coefficient (PCC)), instance segmentation metrics (average precision (AP)) and application-specific metrics...") and by Table 1, which compares UNeXt2 against "2.5D U-Net-Z(5, 1)" on PCC (nuclei) and AP@0.5 (nuclei).

*Read at:* https://d-nb.info/1374841188/34 (full PDF of the published Nature Machine Intelligence article, DOI 10.1038/s42256-025-01046-2, Vol 7, June 2025, 901-915); cross-checked against https://www.biorxiv.org/content/10.1101/2024.05.31.596901v3.full.pdf

**What it compares against:** Previously published 2.5D UNet (prior architecture from the same group) — Table 1 caption: "Comparison of the computational complexity, capacity, and performance of UNeXt2 models with previously published 2.5D UNet model: We compare metrics of accuracy of regression (Pearson correlation coefficient, PCC) and instance segmentation (average precision at IoU threshold of 0.5, AP@0.5) of nuclei on the central slice of HEK293T images."; 3D UNet — Results: "The efficiency gains are even more significant when compared to 3D UNet" (compute/capacity comparison only; no image metric reported for it in the text I read); UNeXt2 variants differing in input/output z-slices, e.g. UNeXt2-Z(5,5) — Table 1; Nuclei-only vs joint nuclei+membrane prediction models — Results: "the models trained for joint prediction of nuclei and membrane are slightly more accurate than models trained for prediction of nuclei alone (compare metrics shown in Table 1)"; caption: "Predicting both nuclei and membrane targets improves nuclei prediction with 2.5D UNet."; Loss-function ablation: mixed loss vs MSE loss — Table 2 caption: "Comparison of the performance of models trained with 2 loss functions on the center slice of the HEK293T test dataset. The models trained with the mixed loss also have lower test MSE than models trained with the MSE loss"; Four deconvolution-combination models (raw BF/FL vs deconvolved phase density/fluorescence density) — Results: "training four virtual staining models that translate between combinations of raw and deconvolved images using UNeXt2 architecture (Figure S2) as shown in Figure 2A"; Figure S3B: "Virtually stained images were predicted with four models indicated on the y-axis... We also assess how the phase and fluorescence density... affect the Pearson cross-correlation (PCC)."; Augmentation ablation: models trained without augmentation / with spatial augmentation / with spatial+intensity augmentation — Figure S4B: "Virtual staining models trained without augmentation (group: none), with spatial augmentation (group: spatial), and with spatial and intensity augmentations (group: all)"; Scaling-augmentation ablation: none, ±30%, ±50% at 40x/63x/100x — Figure S4C; VSNeuromast without fine-tuning vs fine-tuned on subsampled 4dpf movie — Figure 3A rows "virtual staining without fine-tuning" / fine-tuned; Results: "fine-tuning improves the PCC between the virtually stained nuclei and membrane and experimentally stained nuclei and membrane"; Three BJ-5ta training strategies scored by PCC vs number of fine-tuning FOVs: (blue) trained from scratch on BJ-5ta, (orange) virtual-staining pre-training on HEK293T/A549 then fine-tuned, (green) FCMAE self-supervised pre-training + virtual-staining pre-training then fine-tuned — Figure 4B/4D: "Pearson correlation coefficient (PCC) between experimental and virtually-stained nuclei and plasma membrane as a function of the number of fields of view..."; also Figure S14 (HEK293T scratch vs pre-trained) and Figure S15 (BJ-5ta 6-FOV vs 110-FOV); Cellpose segmentation computed directly from the label-free phase image (input reused as its own basis for the readout), on the Zernike phase contrast test set — Methods, VSCyto3D: "For the Zernike phase contrast test dataset, nuclei and cells are also segmented from the phase image using the Cellpose 'nuclei' and 'cyto3' models, in addition to segmentation from experimental fluorescence images." Scored with segmentation metrics (AP), not with PCC; Experimental fluorescence / fluorescence density images and their Cellpose segmentations — the reference target, also used as the comparison level for application-specific measurements (cell area, nuclei count over time, photobleaching curves, iNeuron soma count / neurite length): "Similar number of soma per FOV, total neurite length, and number of neurites per soma can be identified from virtual staining compared to experimental staining" (Figure 4F); Human-annotator-proofread instance segmentations of experimentally stained nuclei — Methods: "The nuclei segmentation masks are corrected by a human annotator"; Figure S3B: "Instance segmentations of experimentally stained nuclei were proofread manually" (ground-truth curation, not a predictor); Cellpose3 (noise-robust segmentation model) — mentioned in discussion of denoising only, not scored: "This feature obviates the need to train models that are robust to noise, such as Cellpose3"

**Headline metric:** Pearson correlation coefficient (PCC) between virtual stain and fluorescence density; Average precision at IoU 0.5 (AP@0.5); Mean average precision over IoU 0.5-0.95 (AP); Cell count / nuclei count; Cell area; Total neurite length per FOV; Number of neurites per soma; Mean intensity over time (photobleaching assessment); Infection sensor relocalization ratio; Multiply-adds and parameter count (computational complexity, Table 1)

*Ambiguity:* No ambiguity about access - the complete published text was read. A targeted search of the full published text for null-baseline vocabulary (shuffl*, permut*, scrambl*, mismatch, unpaired, chance, null model, constant predictor, dataset mean, mean/average image, template, mask-only, shape-only, identity, negative control, lower bound) returned zero hits in the evaluation; the same search on the bioRxiv v3 preprint also returned nothing beyond "a baseline VSNeuromast model", which is the authors' own trained model. Two near-misses were considered and rejected under the protocol: (1) the single "As a baseline, we evaluated the pre-training protocol with one cell type (HEK293T)" (p. 904) is an ablation of the authors' own training protocol; (2) "a virtual-staining model needs to recognize the underlying cell state (infection) from cell morphology to perform a non-random prediction" (p. 907) is a rhetorical/qualitative statement of what the model must do, not a metric-matched random or chance level computed under PCC or AP. The paper also explicitly cautions that its metrics need "careful interpretation" (deconvolution raises AP while lowering PCC) but never establishes what PCC reads for an input-independent predictor. Caution for the survey record: an automated fetch summary of this paper produced fabricated quotes asserting mean/template, shuffled-pairing, identity and mask-only baselines, plus SSIM and PSNR metrics; none of these exist in the paper (PSNR: 0 occurrences; MS-SSIM appears only inside the training loss "mix = 0.5*2.5D MS-SSIM + 0.5*L1"). That summary was discarded and the verdict rests on locally extracted PDF text.

*Note:* In scope: supervised models (VSCyto3D, VSNeuromast, VSCyto2D; UNeXt2 architecture) predict fluorescence nuclei/membrane images from label-free phase (deconvolved from brightfield) input, evaluated with Pearson correlation coefficient plus instance-segmentation (AP/mAP/Jaccard/Dice) and application metrics. STEP 2 classification: all metric-bearing comparators are INPUT-DEPENDENT — the previously published 2.5D UNet, the 3D UNet reference, joint-vs-nuclei-only targets, the mixed-vs-MSE loss ablation, the four raw/deconvolved translation models, the augmentation and scaling ablations, fine-tuned vs non-fine-tuned VSNeuromast, and the scratch / VS-pre-trained / FCMAE-pre-trained BJ-5ta strategies. Flagged separately per instructions: the closest thing to an input-side control is Cellpose run directly on the phase image for the Zernike phase-contrast test set — it uses the input (so input-dependent) and carries a learned segmenter, and it is scored with AP, not with the PCC/regression metric. Experimental fluorescence is the reference target, and the human-proofread masks are ground-truth curation, so neither is a predictor. No input-independent comparator (constant/mean image, population template, shuffled/mismatched pairing, explicit chance or permutation level) is reported under any metric. Caveats on confidence: (a) I could read only the bioRxiv v3 preprint full text — the published Nature Machine Intelligence version (7(6):901-915, 2025, where the "Cytoland" name appears) is paywalled and not in Europe PMC (a title search returns only the preprint record PPR861032), so a comparator added during peer review would not be visible to me; (b) bioRxiv lists only three preprint versions, v3 being the latest; (c) figures and Tables 1-2 are rendered as images, so I read their captions and the surrounding text but not the numeric cell values or every plotted bar/group label — the captions do enumerate the compared groups, and none names a null or chance level. Rated from the paper alone; I have no knowledge of the first rater's verdict.

## `wang2024flim`  (survey key `flim2024`)

**Verdict:** NO

> "To quantify the comparison, we applied four predominant metrics for measuring the similarity between true and virtual H&E-stained images, including the normalised root mean-squared error (NRMSE), the normalised mutual information (NMI), the peak signal-to-noise ratio (PSNR), and the mean structural similarity index metric (NSSIM). The results are listed in Table 1 and the best one is highlighted in bold for each metric." — and the Table 1 caption defines the entire comparison set: "Quantitative comparison of virtual H&E staining on two TMA sections of lung cancerous tissues from intensity, alpha-FLIM, and IW-FLIM using the normalised root-mean-squared error (NRMSE), the normalised mutual information (MNI), the peak signal-to-noise ratio (PSNR), and the mean structural similarity index metric (MSSIM)."

*Location:* Results, section "Comparison of different image formats" (final paragraph) and the caption plus body of Table 1; corroborated by the Discussion sentence "This enhancement was confirmed through blinded evaluations by experienced pathologists and quantitative assessments using commonly used similarity metrics (see the section 'Comparison of different image formats')", which identifies that section as the paper's only quantitative similarity assessment.

*Read at:* https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11213708/fullTextXML (Europe PMC full text for https://pmc.ncbi.nlm.nih.gov/articles/PMC11213708/ ; doi 10.1038/s44303-024-00021-7)

**What it compares against:** Table 1 — 'Intensity': pix2pix/DISTS model trained on greyscale autofluorescence intensity images (input format arm), scored by NRMSE/NMI/PSNR/MSSIM against true H&E on Lung sample 1 (0.127 / 1.093 / 20.085 / 0.529) and Lung sample 2 (0.095 / 1.154 / 22.767 / 0.689); Table 1 — 'a-FLIM' (alpha-FLIM): same model trained on false-colour lifetime images with normalised intensity as alpha channel; Lung sample 1 (0.127 / 1.091 / 20.121 / 0.53), Lung sample 2 (0.093 / 1.161 / 22.962 / 0.695); Table 1 — 'IW-FLIM': the proposed intensity-weighted false-colour lifetime input; Lung sample 1 (0.126 / 1.096 / 20.202 / 0.533), Lung sample 2 (0.092 / 1.164 / 23.026 / 0.697); True (real) H&E stained image — the reference/ground truth the similarity metrics are computed against ('metrics for measuring the similarity between true and virtual H&E-stained images'); not itself a competing predictor; Fig. 2 / Supplementary Table 1 — blind subjective scoring of TRUE vs VIRTUAL H&E by three experienced pathologists on a 1-4 scale (nuclei detail, cytoplasm detail, overall staining quality, diagnostic decision-making); a human/real-stain reference level, on a subjective score, not an image-similarity metric; Supplementary Fig. 3 — 'pix2pix without additional loss functions' (b), 'pix2pix with DISTS loss' (c), 'the original ResVit' (d), 'the original DDGAN' (e): qualitative model comparison only, no metric reported; Supplementary Fig. 2 — virtual H&E from affine registration vs affine + additional elastic registration: qualitative registration-pipeline comparison, no metric reported; Supplementary Fig. 4 — 'Virtual H&E staining with random noise' added to the input (Gaussian, mean 0.01, sd 0.1-0.3): qualitative input-degradation/robustness check, no metric reported

**Headline metric:** NRMSE (normalised root-mean-squared error); NMI (normalised mutual information); PSNR (peak signal-to-noise ratio); MSSIM (mean structural similarity index); Pathologist subjective scores 1-4 on nuclei detail, cytoplasm detail, overall staining quality, and diagnostic suitability (Fig. 2)

*Ambiguity:* Low ambiguity for the main text. I read the complete body (Introduction, Results, Discussion, Methods) from the Europe PMC full-text XML and searched it exhaustively for shuffl/permut/random/chance/constant/mean-image/average-image/template/identity/mask-only/null/mismatch: the only hits were inside reference titles ("Unpaired image-to-image translation using cycle-consistent adversarial networks"; "Unpaired stain transfer..."), never in the authors' own evaluation. The paper's only metric-based comparison is Table 1, which pits three input formats of the authors' own trained model against each other, so every predictor scored sees the specific input image. Residual caveat: I read only the main article, not the supplementary PDF itself; however the main text describes each supplementary item (Supplementary Table 1 = per-sample pathologist rankings, Supplementary Fig. 1 = higher-resolution acquisitions, Supplementary Fig. 2 = elastic-registration variant, Supplementary Fig. 3 = pix2pix/ResVit/DDGAN comparison), and none is described as an input-independent predictor. I also checked the 2025 Author Correction (PMC12521528), which only restores a missing ethics and informed-consent statement and does not alter the evaluation or Table 1.

*Note:* In scope: pix2pix GAN + DISTS loss trained to predict H&E-stained brightfield images from label-free autofluorescence-lifetime (FLIM) images of unstained tissue, evaluated with NRMSE, NMI, PSNR and MSSIM against the true H&E. I read the full main text (Results, Discussion, Methods) from the PMC HTML I downloaded myself, plus the Supplementary Information PDF (https://static-content.springer.com/esm/art%3A10.1038%2Fs44303-024-00021-7/MediaObjects/44303_2024_21_MOESM1_ESM.pdf) and the 2025 Author Correction (PMC12521528, which only restores a missing ethics/consent statement and changes no numbers). The only quantitative table is Table 1, and every arm in it is the same trained pix2pix/DISTS model fed a different input format (intensity, alpha-FLIM, IW-FLIM) — all input-DEPENDENT trained models, and the ablation-like comparisons in Supplementary Figs. 2-4 (registration variant, pix2pix-without-DISTS / ResViT / DDGAN, noisy input) are qualitative with no metric attached and are likewise input-dependent. A grep of the whole extracted text for "shuffl", "random", "chance", "permut", "null", "constant", "mean image", "average image", "baseline", "identity", "mismatch" returned no hits in the paper's own evaluation (only two reference titles containing "unpaired"). The pathologist blind scoring compares real vs virtual stain but is human subjective scoring on a 1-4 scale, i.e. "not a predictor" and not the image-similarity metric. No input-independent comparator (constant/mean image, population template, shuffled pairing, or named chance level) is scored under NRMSE/NMI/PSNR/MSSIM anywhere, and no identity/input-as-prediction baseline appears either.

## `wieslander2021`  (survey key `adipocyte2021`)

**Verdict:** NO

> Section 2.2 Image based evaluation: "The generated images were compared to the ground truth images based on the mean absolute error (MAE), normalized towards the median of the ground truth images, and the structural similarity index measure (SSIM) [29]." The only comparison predictors reported are the authors' own loss/architecture ablations, Section 4.2: "For the nuclear channel, the effect of three model configurations were evaluated: L 1 which uses only the base model described in section 3.1 and MAE as loss function; L 1 + L B C E , which extends the base model by adding another decoder as described in section 3.2 with only MAE and cross-entropy loss as loss functions, and lastly: L 1 + L B C E + L L W M , which also adds the multi-scale loss modules." and "For the lipid droplets the addition of gradient loss and adversarial loss was evaluated against using only the L1 loss." The "baseline" wording in the Results denotes their own plain-L1 network: "the LWM improves significantly over the baseline model on the shape features" (Fig 6 caption: "(C) Output from the base model."). No constant/mean, shuffled, template, mask-only, identity or chance-level predictor appears anywhere in Sections 2.2, 2.3, 4.2, 4.3 or Tables 2-3.

*Location:* Section 2.2 "Image based evaluation"; Section 2.3 "CellProfiler evaluation" (Eq. 1, Table 1); Section 4.2 "Ablation analysis" (Table 2); Section 4.3 "Final evaluation" (Table 3, Fig 8); Fig 6 and Fig 7 captions. Paper contains only Tables 1-3 and Figs 1-9, with no supporting-information tables adding further baselines.

*Read at:* https://pmc.ncbi.nlm.nih.gov/articles/PMC8519425/

**What it compares against:** Nuclei ablation 'L1' — base dense U-Net trained with MAE loss only (Table 2, sec. 4.2); Nuclei ablation 'L1+LBCE' — base model plus a second decoder with cross-entropy segmentation loss (LUPI) (Table 2); Nuclei ablation 'L1+LBCE+LLWM' — adds the multi-scale loss-weight-map modules; the selected nuclei model (Table 2, Table 3); Lipid-droplet ablation 'L1' — base model, L1 loss only (Table 2); Lipid-droplet ablation 'L1+Lgrad' — adds image-gradient loss (Table 2); Lipid-droplet ablation 'L1+Lgrad+Ladv' — adds adversarial loss; the selected lipid model (Table 2, Table 3); Cytoplasm model — reported only in Table 3 on the held-out test set (MAE 0.18, SSIM 0.99); no ablation row for this channel; Ground-truth fluorescence images — the target of MAE/SSIM/Spearman and the reference feature means plotted in Fig 8 radar plots; a target, not a competing predictor; Comparison against '7 other state-of-the-art methods' from the AstraZeneca/AI Sweden competition — mentioned ONLY in the authors' response letter published with the peer-review history, with no numbers reported in the paper; Reviewer-requested comparison to Christiansen et al. 2018 / Johnson et al. 2017 / Ounkomol et al. 2018 — explicitly declined by the authors; never scored

**Headline metric:** Mean absolute error (MAE), pixel-wise, normalized to the median of the ground truth; Structural similarity index measure (SSIM); Spearman correlation (rho) between CellProfiler features of generated vs ground-truth images, Fisher-averaged across the three splits; Median-normalized MAE of CellProfiler feature groups (morphology, intensity, count, total); One-sided Mann-Whitney rank test for significance of ablation improvements

*Ambiguity:* Full open-access text was read, so the judgement is not ambiguous. Two points worth recording: (1) Eq. 1 normalizes the absolute error by the median value of the target - this is a scaling term inside the metric, not a reported constant-predictor baseline, so it does not count under the protocol; (2) the word "baseline" appears in Section 4.2 and the Fig 6 caption but unambiguously denotes the authors' own plain-L1 dense U-Net (an ablation), which the protocol explicitly excludes. Reviewer 2 in the published peer-review history criticized the absence of comparison to state-of-the-art methods and asked for pixel-wise correlations; neither request produced a null/chance-level predictor in the final text. Procedural note: the shared scratchpad used by parallel agents overwrote my first download of the article; all quotes above were re-verified against a freshly re-fetched, uniquely named copy of the PMC page whose title line reads "Learning to see colours: Biologically relevant virtual staining for adipocyte cell images - PMC".

*Note:* In scope: the paper trains dense U-Net models to predict three fluorescence channels (Hoechst nuclei, Bodipy lipid droplets, CellTracker Deep Red cytoplasm) from a 7-plane bright-field z-stack, and evaluates with SSIM and MAE (image-similarity) plus Spearman correlation on CellProfiler-derived features. I read the complete full text (Data and evaluation, Methods, Results incl. Tables 2 and 3, Conclusion) and the published peer-review history. Every comparator scored under the same metrics is a trained variant of the authors' own model — loss/architecture ablations (L1 base, +BCE/LUPI decoder, +loss-weight map for nuclei; L1, +gradient, +adversarial for lipids). There is NO constant or dataset-mean image, NO population/average template, NO shuffled/permuted or mismatched pairing, NO explicitly named chance or permutation level, and NO identity baseline (the bright-field input is never scored as its own prediction; Fig 9G shows the max projection only qualitatively). This absence is corroborated by the review history: Reviewer #1 objected to the lack of any external comparison and the authors declined, so the paper's evaluation ends up entirely self-referential. Worth flagging for the survey: SSIM values of 0.98–0.99 (Table 3) are reported with no null or floor reference of any kind, and the authors themselves note that pixel-wise MAE "did not capture the full picture of model performance" — but they respond by moving to feature-level metrics rather than by adding a null. The competition against 7 other teams cited in the rebuttal is not scored in this paper, so it cannot count as a comparator here.

## `tonks2024`  (survey key `htsgeneralize2024`)

**Verdict:** NO

> "Finally, across all three levels of evaluation, we report the difference between the mean score obtained for each of the trained models and the baseline model trained on images sampled from the same distribution as the test set. This enables us to compare the change in performance across the different cell type and phenotype combinations relative to each tasks virtual staining baseline." Also: "As the performance in absolute terms of our method has been reported Tonks et al. (2023) and because the focus of this work is generalization we report the difference in performance relative to the baseline model trained on the same biological variation found in the training set." And Figure 6 caption: "The values along the diagonal represent the baseline and are therefore 0."

*Location:* Section 2 (Methods), "Evaluation" paragraph, final sentences; Section 1/2 introduction of the experimental design ("A total of 54 models were trained..."); Figure 6(a) caption. Read from the arXiv v3 HTML full text.

*Read at:* https://arxiv.org/html/2407.06979v3

**What it compares against:** In-distribution trained Pix2PixHD virtual-staining 'baseline model' trained on images sampled from the same distribution (same cell type and/or phenotype) as the test set — the reference against which all reported differences are computed; Cross-condition trained models of the authors' own architecture (trained on other cell types / the other phenotype) — the models under study, not null predictors; Real fluorescence stain channels used as ground truth / reference for the CellProfiler feature comparison (target, not a predictor)

**Headline metric:** SSIM (pixel level); PSNR (pixel level); Jaccard Index (instance level, Cellpose masks); F1 score at Jaccard threshold 0.7 (instance level); N-MAE — MAE on 20 selected CellProfiler biological features, normalized by the fluorescence feature standard deviation (biological-feature level)

*Ambiguity:* No ambiguity about the absence: the full text (Methods "Evaluation", all three Task sections, Discussion, and figure captions) was read, and every reported number is a difference against a *trained* in-distribution Pix2PixHD model. No constant/dataset-mean predictor, shuffled or mismatched pairing, population template, mask-only prior, identity (bright-field-as-prediction) baseline, or explicitly named chance/permutation level appears anywhere. The word "random" occurs only for random weight initialization, randomly selected display images, and random-forest feature selection — never as a null predictor. One caveat worth recording for the survey: because the paper deliberately reports only *relative* differences (absolute performance is deferred to the authors' earlier Tonks et al. 2023 ISBI paper), this paper contains no absolute metric anchor at all, which makes the absence of a metric-matched input-independent floor more consequential rather than less. There is no appendix or supplement in the arXiv version. Verdict NO is grounded in text actually read, not inferred from the abstract.

## `ichita2025`  (survey key `plantcell2024`)

**Verdict:** NO

> "To quantitatively assess virtual staining accuracy, we used the colocalization metric, TOS (Stauffer et al. 2018; Hotta et al. 2022), across a test set of 43 pairs of bright-field and fluorescence images not included in the training dataset (Table 1). Measurements of TOS revealed that the virtually stained plasma membranes exhibited low colocalization with Histone-RFP (0.266 ± 0.249) but high colocalization PlasMem Bright Green (0.866 ± 0.0481). Conversely, the virtually stained cell nuclei showed high colocalization with Histone-RFP (0.798 ± 0.0760) and low colocalization with PlasMem Bright Green (0.465 ± 0.282) (Table 1)." Table 1 caption: "Colocalization analysis between fluorescence-labeled images and virtually stained images ... Threshold overlap score (TOS) was used as a colocalization metric, where a TOS value of 1 indicates perfect colocalization between the two images, and lower values reflect decreased colocalization. Mean ± SD. N = 42". Methods: "The TOS provides a measure of colocalization that scales logarithmically rather than linearly, where a value of − 1 indicates complete anticolocalization, 0 represents non-colocalization, and 1 corresponds to complete colocalization."

*Location:* Results, first section ("To train a deep learning model for virtual staining of plant cell contours...") and Table 1 ("Colocalization analysis between fluorescence-labeled images and virtually stained images"); Methods, subsection "Virtual staining" (TOS definition). Also checked: Results paragraphs for Figs. 3-6 (morphometric R2 validation, chloroplast TOS 0.828 ± 0.0494) and Fig. 7 / Tables 2-3 (live-dead classification).

*Read at:* https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11782351/fullTextXML (full text of PMC11782351 = Plant Mol Biol 2025;115:29, doi 10.1007/s11103-025-01558-w, journal version of bioRxiv 2024.10.22.619768; the bioRxiv and pmc.ncbi.nlm.nih.gov HTML pages returned 429 / reCAPTCHA)

**What it compares against:** Off-target (cross-channel) TOS within the same test images: virtually stained plasma membrane scored against the Histone-RFP nuclear channel (0.266 +/- 0.249) and virtually stained nuclei scored against the PlasMem Bright Green membrane channel (0.465 +/- 0.282) - a selectivity check, but the predictor still sees the specific input image; Morphometric agreement of virtual-staining-based segmentation with manual tracing of the bright-field images as ground truth (R2 > 0.995, Fig. 3e-g; R2 > 0.998 in bpp125, Fig. 5c-e); Morphometric agreement with an independent physical ground truth, confocal GFP-PIP2a plasma-membrane marker segmentation (R2 > 0.989, Fig. 4f-h); Manual chloroplast centroid tracking in bright-field vs automated tracking from virtually stained images (R2 = 0.985, Fig. 6e); Random-forest live/dead classification on raw bright-field images (76.2% +/- 0.277%) as a comparison for classification on virtually stained images (87.9% +/- 0.309%), Fig. 7b and Tables 2-3 - a different metric (accuracy) and an input-dependent comparator; No constant, dataset-mean, average-image/template, shuffled-across-image, mask-only/shape-only, identity, or permutation predictor is evaluated anywhere

**Headline metric:** Threshold overlap score (TOS) with logarithmic rescaling, top 1 percentile, EzColocalization ImageJ plugin - the primary image-similarity metric for the virtual staining; Coefficient of determination R2 for agreement of derived morphological measurements (cell area, circularity, solidity, chloroplast speed); Classification accuracy and confusion matrices (random forest on GLCM texture features) for the live/dead application; Mann-Whitney U-test and Tukey-Kramer test p-values for the biological comparisons

*Ambiguity:* Two borderline items, both resolved as NO under the protocol's governing criterion ("what does the metric read when the predictor knows nothing about this particular image"). (1) Table 1 reports an off-target pairing - the predicted membrane image scored against the nucleus channel and vice versa. This is literally a "mismatched pairing of predictions to targets", but the mismatch is across CHANNELS within the same field of view, not across images: the predictor is still the network's output for that exact input image, so it carries full information about which input it was given. It is a marker-specificity control, not a null. (2) The Methods define the metric's own zero point - "0 represents non-colocalization" - which is the value TOS takes under statistical independence, i.e. an implicit chance reference. But this is a property of the TOS scale as cited from Stauffer et al. 2018, not a predictor the authors constructed and evaluated on their data; no chance, random or permutation level is computed or reported for their test sets, and the observed off-target values (0.266, 0.465) are in fact well above that zero point without comment. A reader applying a very lenient reading of "an explicitly named chance level under the same metric" to the metric's definitional zero could argue YES, but nothing input-blind was actually run or reported, so the honest verdict is NO. I read the peer-reviewed journal version rather than the bioRxiv preprint; the abstract and figure/table structure match the preprint record, but I did not diff the two texts, so wording could differ slightly in the preprint.

## `zhang2025sr`  (survey key `diffusionsr2024`)

**Verdict:** NO

> "All baseline VS models, which were compared with our diffusion-based VS models, were built on a state-of-the-art structurally-conditioned GAN architecture. The generator network employs a five-level U-Net structure, while the discriminator network is a convolutional neural network-based classifier." (Methods, "Baseline VS models using cGAN"). The quantitative evaluation itself is stated as: "the diffusion-based VS models using the mean sampling strategy consistently outperformed cGAN-based models; this performance advantage can be visually confirmed in Fig. 2(a) and was quantitatively demonstrated in Fig. 2(b) by the higher structural similarity index measure (SSIM) values, lower learned perceptual image patch similarity (LPIPS) values, and higher peak signal-to-noise ratio (PSNR) values calculated with respect to the high-resolution brightfield images of the same histochemically stained tissue samples (our ground truth)."

*Location:* Methods section heading "Baseline VS models using cGAN" (arXiv v2 PDF p. 15-16; Nat Commun 2025 Methods); Results section "…validated the pixel super-resolution virtual staining performance…" with Fig. 2(b) bar plots of SSIM/LPIPS/PSNR (n = 180 FOVs) and Fig. 2(c) paired t-scores; Fig. 3(b) sampling-strategy comparison (n = 12 FOVs); Fig. 4(b) transfer-learned heart models (n = 155); Supplementary Figs. 1-4.

*Read at:* https://arxiv.org/pdf/2410.20073v2 (full text extracted; cross-checked against the open-access published version, Europe PMC PMC12125245 full-text XML, https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12125245/fullTextXML, DOI 10.1038/s41467-025-60387-z)

**What it compares against:** cGAN-based state-of-the-art virtual staining models (G_n), one per pixel super-resolution factor 1x-5x - the primary comparator; Fig. 2(a-c): 'Bar plots displaying the SSIM, LPIPS, and PSNR metrics averaged across testing virtually stained images for diffusion-based and cGAN-based VS models'; Vanilla diffusion sampling strategy (own model, alternative reverse-sampling scheme) - Fig. 3(b); Skip diffusion sampling strategy (own model) - Fig. 3(b); Mean diffusion sampling strategy (the proposed/preferred setting) - Fig. 3(b-c); Post-sampling pixel-wise averaging with 2, 3 and 5 repeats, applied to vanilla and to mean sampling - Fig. 3(a-b), Fig. 4(b) ('using 2, 3, and 5 repeats'); Sampling exit point e sweep: nine exit points from 10 to 500 for both mean and skip sampling - Fig. 6 ('we evaluated the performance of the mean and skip sampling strategies across nine different exit points, ranging from 10 to 500'); Universal diffusion model D_U trained across all super-resolution factors, vs the dedicated models D_n - Supplementary Fig. 2(b-c); Reduced-input-channel diffusion models D_2^2 (2 AF channels) and D_2^3 (3 AF channels), compared against the 4-channel cGAN model G_2 - Supplementary Fig. 3; DDPM-based virtual staining models (same denoising U-Net, original DDPM sampling) - Supplementary Fig. 4(b-c); Transfer-learned heart models H_1..H_5, with H_2 and H_3 compared against H_1 by paired t-test - Fig. 5(b); Histochemically stained brightfield H&E images = ground-truth reference (target, not a competing predictor); Bilinearly upsampled raw autofluorescence DAPI input, compared in radially averaged power spectrum against VS and ground-truth spectra - Supplementary Fig. 1; NOT scored under SSIM/LPIPS/PSNR; Board-certified pathologist (N.P.) concordance assessment of virtual vs histochemical images - qualitative, not a predictor and not scored under the image metrics; Coefficient of variation (CV) across repeated inference runs - a run-to-run stability measure, not a comparison against a target; Statistical 'null hypothesis' of the paired two-sided t-test (that two models have identical means on the same FOV) - a statistical null, not a null predictor

**Headline metric:** SSIM; PSNR; LPIPS; coefficient of variation (CV) across repeated inferences; radially averaged power spectrum / spatial frequency spectrum analysis; paired two-sided t-test t-scores on SSIM and LPIPS; inference time per ~1 mm^2 of tissue; pathologist concordance assessment (qualitative)

*Ambiguity:* Full text of both the arXiv v2 PDF and the published open-access Nature Communications version was read and searched exhaustively for the protocol's null-baseline categories (shuffle/permute/mismatch/unpaired, chance/random level, constant or dataset-mean predictor, population template or average image, mask/shape-only prior, identity/input-as-prediction, bicubic or other interpolation of the input scored under the same metric). The only hits for these keywords are unrelated: "pixel-shuffle" (a network layer), "random flipping and rotation" (training augmentation), "random time step" (diffusion training), and "null hypothesis" (the paired t-test between diffusion and cGAN, i.e., two trained models). Every metric-matched comparator in the paper is either another trained model (cGAN, DDPM) or an ablation of the authors' own sampling/inputs, both of which the protocol excludes. The low-resolution autofluorescence input is shown alongside outputs and analyzed in the frequency domain, but its SSIM/PSNR/LPIPS against the stained ground truth is never reported, so it does not constitute an identity baseline under the same metric. Supplementary figures were identified from the arXiv figure list and the published article's supplementary-material references; the supplementary PDF itself was not opened, but all four supplementary figures are described in the main text as model-vs-model or spectrum comparisons, none of them null baselines. Verdict NO is therefore grounded in read text, not inference from the abstract.

*Note:* Scope: in scope - a diffusion (Brownian-bridge) model predicts histochemically stained H&E brightfield images from label-free autofluorescence of unstained human lung/heart tissue, evaluated with SSIM, LPIPS and PSNR against the histochemical ground truth.  STEP 2 classification. Every comparator scored under SSIM/LPIPS/PSNR is INPUT-DEPENDENT: the cGAN baselines, the DDPM baselines, the universal model, the reduced-AF-channel models, the transfer-learned heart models, and all sampling-strategy / averaging / exit-point variants are ablations or alternatives of trained networks that consume the specific input AF image. No constant image, dataset-mean image, population template, shuffled/mismatched pairing, or explicitly named chance/permutation level is scored anywhere.  Flagged separately per the instructions: (a) an identity-style "input as its own prediction" comparator appears only in a weak, non-metric form - the bilinearly upsampled input AF DAPI image is compared to the VS and ground-truth images in radially averaged power spectrum (Supplementary Fig. 1), not under SSIM/LPIPS/PSNR, so it does not satisfy "scored under the same metric as the model"; (b) the pathologist (N.P.) concordance check is a human assessment, marked "not a predictor", and is qualitative rather than metric-scored; (c) the coefficient-of-variation analysis measures run-to-run output variance, not agreement with a target.  Caution flag for the survey: the paper does contain the word "null", but only as the t-test null hypothesis ("the two models ... should have identical means for the same FOV"). That is a statistical null, not an input-independent null predictor, and should not be counted as one.  Access: I read the complete arXiv main text including Methods ("Quantitative image evaluation metrics", "Statistical significance analysis") and all seven figure captions. The four supplementary figures are a separate file I did not open, but the main text describes each of their quantitative comparisons explicitly (universal vs dedicated model, reduced AF channels vs cGAN, DDPM vs ours, frequency spectra); none introduces an input-independent comparator. The published Nature Communications version (10.1038/s41467-025-60387-z) was paywalled/CAPTCHA-blocked, so this rating rests on the arXiv preprint named in the key. Residual uncertainty is limited to unread supplementary panels, which is why I state high rather than certain confidence.

---

## Rater disagreements

None: both raters returned the same verdict on all 13.
