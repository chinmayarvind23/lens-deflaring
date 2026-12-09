# Post-training restoration evaluation

Run [`evaluate_restoration.py`](../evaluate_restoration.py) on saved predictions.
The evaluator does not load or retrain LUCID/ControlNet. It accepts an individual
ground-truth/generated pair or two directories matched by relative filename stem.
It reports image quality, annotated sign correctness, and optional flare diagnostics
separately. A good perceptual score never overrides a changed speed limit.

## Inputs required by each measurement

| Measurement | Required inputs | Interpretation |
|---|---|---|
| PSNR, SSIM, LPIPS-VGG | Aligned ground truth and generated image | Reference-image fidelity |
| PSNRflare / PSNRbackground | Above, plus a fixed binary flare mask | Fidelity inside / outside the selected flare region |
| Sign-region PSNR | Ground truth, generated image, sign mask | Fidelity on the supplied sign region |
| Character error rate and exact sign-text match | Human-verified reference text and sign boxes, plus generated-image OCR or independently supplied predicted text | Text correctness, subject to OCR error when OCR is used |
| MUSIQ, NIQE, BRISQUE | Generated image; optional IQA dependencies | General no-reference image quality |
| Signed/clipped flare residual and high-frequency diagnostics | Original flared input and generated image; GT is also used for a reference residual comparison | Diagnostic measurements, not calibrated uncertainty |
| Fraction of sign covered by flare | Fixed flare and sign masks, or flare mask and annotated sign boxes | Geometric overlap of annotations |
| Prediction dispersion | At least two predictions of the same scene | Ensemble/sample disagreement, not correctness probability |

A clean/generated pair alone cannot determine the true flare region, how much
flare covers a sign, or a verified sign transcript. Missing optional information
produces `null` values with reasons; it never produces a fabricated zero, perfect
score, or semantic pass. An explicitly requested learned metric that cannot run
fails with an error instead of silently disappearing.

## Installation

PSNR, SSIM, masks, residuals, and supplied-text comparisons use NumPy and Pillow.
The existing project environment already provides LPIPS and the model runtime.
HEIC requires `pillow-heif`. LPIPS downloads its pretrained VGG weights on first use
if they are not already cached.

MUSIQ, NIQE, BRISQUE, and optional OCR use
[`requirements-evaluation.txt`](../requirements-evaluation.txt). A separate Python
3.11 environment is recommended because IQA-PyTorch includes dependencies for
many unrelated models:

```powershell
py -3.11 -m venv runs/evaluation-env
runs/evaluation-env/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
runs/evaluation-env/Scripts/python.exe -m pip install -r requirements-evaluation.txt
```

Use the appropriate PyTorch wheel for the machine; a CPU wheel also works with
`--device cpu`. On Linux, substitute `python3.11` and `bin/python`. The evaluation
requirements constrain versions against the project's existing training stack.
They pin `pyiqa==0.1.15`, which supports the project's Transformers version.

Tesseract OCR additionally requires the
[Tesseract executable and language data](https://tesseract-ocr.github.io/tessdoc/Installation.html)
on `PATH`. Installing `pytesseract` alone does not install that executable.
Provided prediction transcripts work without Tesseract.

This workspace also has a verified local runtime at
`runs/evaluation-runtime/venv/Scripts/python.exe`. It reuses the existing `.venv`
Torch packages and holds optional dependencies separately. Use the fresh-environment
recipe above on another machine rather than copying this local runtime.

## Basic evaluation

```powershell
.venv/Scripts/python.exe evaluate_restoration.py --ground_truth data/test/gt --generated runs/signs-test/restored --output_dir runs/signs-evaluation
```

This computes PSNR, SSIM, and LPIPS-VGG at the saved images' native dimensions.
For a single pair, filenames may differ:

```powershell
.venv/Scripts/python.exe evaluate_restoration.py --ground_truth data/test/clean.png --generated data/test/restored.png --output_dir runs/pair-evaluation
```

Add `--no_lpips` for a numerical-only check without learned-model downloads.
For files, the generated filename stem is the image key used in annotations.
For folders, keys are relative paths without the final extension. Missing pairs,
extra images, duplicate stems, and mismatched oriented dimensions are errors.
Images are never silently resized, cropped, or aligned to make a pair match.

## Evaluate all available measurements

With the optional environment installed:

```powershell
runs/evaluation-env/Scripts/python.exe evaluate_restoration.py --ground_truth data/test/gt --generated runs/signs-test/restored --input data/test/input --flare_mask data/test/flare_masks --sign_mask data/test/sign_masks --annotations data/test/signs.json --predicted_transcripts data/test/predicted_text.json --nr_metrics musiq niqe brisque --save_flare_layers --output_dir runs/signs-evaluation-all
```

The input, ground-truth, generated, and mask folders must have identical keys.
Masks use white/one for the selected region and black/zero elsewhere. They must
be binary and nontransparent. For an intentional soft mask, explicitly select
`--mask_threshold 0.5`; this selects decoded mask values strictly above 0.5.
An empty flare/sign region is reported as unavailable rather than perfect.

Use the **same independently defined flare mask for every model** in a comparison.
A mask derived separately from each model's prediction would change the test
region and bias PSNRflare. A sign mask and a flare mask represent different things.

Choose a fresh output directory for each run. Reports cannot be written into an
input image/mask directory or over existing nonempty results.

### Sign annotations and transcripts

Example `signs.json`:

```json
{
  "schema_version": 1,
  "images": {
    "scene_001": [
      {
        "id": "speed-limit",
        "bbox": [100, 120, 220, 280],
        "text": "SPEED LIMIT 35 MPH",
        "kind": "speed_limit"
      }
    ]
  }
}
```

The example text and coordinates are illustrative. Use verified text from the
actual sign. Boxes are `[left, top, right, bottom]` in the EXIF-oriented image's
pixel coordinates; right and bottom are exclusive. Each sign needs a unique ID
within its image. Multiple signs and nested image keys are supported. Annotating
only a subset of the dataset is allowed; the report states how many images and
signs were assessed.

Example `predicted_text.json`, transcribed independently from the generated image:

```json
{
  "schema_version": 1,
  "images": {
    "scene_001": {
      "speed-limit": "SPEED LIMIT 50 MPH"
    }
  }
}
```

Predicted transcripts must match all annotated image keys and sign IDs. An empty
prediction means no text was recognized. Do not copy the reference transcript
into this file: that would defeat the evaluation.

Alternatively replace `--predicted_transcripts ...` with `--ocr tesseract`.
Only generated-image sign crops are OCR'd; reference text stays human-verified.
The default Tesseract configuration is `--psm 6`, language `eng`, recorded with
the executable version. It may need adjustment for a particular sign layout.

Text scoring reports:

- **CER:** Levenshtein insertions + deletions + substitutions, divided by reference
  character count. The dataset CER pools edits and reference characters; it is
  not an unweighted average of short and long signs. CER can exceed 1.
- **Exact match:** whether the complete strings match under the selected convention.
- **Digit-group match:** whether digit groups, leading zeros, and order agree.
- **Speed-limit failure:** any text mismatch for an annotation marked
  `kind: "speed_limit"`, including unit changes such as MPH to KM/H.

The default `--text_normalization strict` preserves case, punctuation, spacing,
and Unicode distinctions. `--text_normalization normalized` explicitly enables
NFKC normalization, case folding, and collapsed whitespace. Neither mode replaces
`O` with `0`, `I` with `1`, or corrects a guessed number.

Any assessed text mismatch sets a failure flag regardless of PSNR or NR-IQA.
OCR disagreements need inspection because the recognizer can be wrong. No text
assessment produces `null`, not `false`, for the failure flag. These checks do
not validate unannotated arrows, nontext symbols, or signs outside the supplied
boxes, and do not certify overall restoration success.

## Metric definitions and paper fidelity

This is the project's requested evaluation suite, not a reproduction of LUCID's
Table 1. LUCID reports CLIPIQA, MANIQA, MUSIQ, LIQE, and NIMA at fixed beta=1.05;
this suite includes MUSIQ from that list. CER, sign coverage, residual diagnostics,
and ensemble dispersion are project additions. They are not validated evaluation
methods introduced by LUCID or Ning et al.

### Reference metrics

The evaluator uses decoded RGB values in `[0,1]` and float64 numerical calculations:

```text
MSE = mean over all pixels and RGB channels of (prediction - GT)^2
PSNR = 10 * log10(1 / MSE)

MSE_flare = sum(mask * RGB squared error) / (3 * sum(mask))
PSNRflare = 10 * log10(1 / MSE_flare)
```

PSNRflare averages **only the selected region**. Zeroing the background and then
averaging over the entire image would artificially improve the score. Identical
images have infinite PSNR, serialized as the string `"Infinity"` so JSON remains
valid. Summary PSNR is the arithmetic mean of per-image PSNR; perfect images are
not silently dropped from that mean.

SSIM uses the original single-scale formulation: an 11×11 Gaussian window with
sigma 1.5, `K1=0.01`, `K2=0.03`, population covariance, and the valid window
interior (five-pixel border excluded). Channel scores are averaged over RGB.
No viewing-scale downsampling is applied. Both dimensions must be at least 11.
This RGB convention differs from the author's example evaluation, which uses
grayscale and recommends resolution-dependent downsampling. Matching the local
SSIM formula does not establish matching benchmark preprocessing.
See the [original author's SSIM reference](https://ece.uwaterloo.ca/~z70wang/research/ssim/).

LPIPS uses the [official implementation](https://github.com/richzhang/PerceptualSimilarity),
`lpips==0.1.4`, calibrated **VGG / version 0.1** weights, evaluation mode, and RGB
normalized to `[-1,1]`. This matches the backbone and input convention in
LUCID's checked-in training code. VGG and AlexNet LPIPS are different settings;
the report names the backbone. Images must be large enough for the feature network.
LUCID leaves the LPIPS version at the installed library's default; version 0.1
is an explicit choice in this evaluator, not an upstream version pin.

Ning et al.'s [language-guided flare-removal paper](../papers/Ning_Language-Guided_One-Step_Diffusion_Model_for_Nighttime_Flare_Removal_CVPR_2026_paper.pdf),
Table 4, defines PSNRflare as PSNR in flare regions and PSNRback in background
regions. It does not publish a complete mask-generation, color-channel, or border
protocol. Its [linked repository](https://github.com/AXNing/Language-Guided-One-Step-Diffusion-Model-for-Nighttime-Flare-Removal)
does not supply an evaluation implementation at the time of this implementation.
The conventions above are therefore explicit and reproducible, but **not a claim
of exact reproduction of the paper's table values**. A training CLIPSeg mask is
not silently substituted for an unspecified benchmark mask.

### Color, bit depth, and resolution

Default `--color_space srgb` converts embedded ICC profiles to sRGB and assumes
untagged files are sRGB. `--color_space stored` compares stored RGB channel values
without ICC conversion for experiments that explicitly use that convention.
Record and keep the same convention across models. File hashes, ICC hashes,
orientation, dimensions, and settings are retained in the reports.

Evaluation uses Pillow's **8-bit RGB decoding**. Floating-point/grayscale 16-bit
inputs are rejected; some RGB/HEIF formats may already be decoded to 8 bits by
Pillow. This is not a high-bit-depth radiometric evaluator. Alpha/transparency
requires explicit compositing before evaluation.

LPIPS and the NR models can require substantial memory on full-resolution camera
images. There is no external automatic resize or patchwise approximation. Prepare
a common, documented evaluation resolution for all images, masks, and sign boxes
if needed. MUSIQ's internal multiscale processing and NIQE's native block
selection are part of their own recorded metric definitions.

## Residual diagnostics and uncertainty

With `--input`, the evaluator retains both quantities:

```text
D = original_input - generated_clean
Fhat = max(0, D)
```

**Fhat cannot contain negative values.** Brightening is measured from signed `D`
before clipping, using pixel fractions and magnitudes. A pixel counts as brightened
when any RGB channel increases. The report includes the
raw negative-difference fraction and a second fraction above a 1/255 brightening
threshold, with the numerical tolerance recorded.

High-frequency diagnostics use luminance `0.299 R + 0.587 G + 0.114 B` and the
four-neighbor Laplacian kernel:

```text
 0  1  0
 1 -4  1
 0  1  0
```

Laplacian variance and mean-square energy are computed on the clipped residual.
For masks, derivatives are computed before masking and only valid stencil centers
inside the region are scored, avoiding artificial energy at mask boundaries.
The report separates whole-image, sign-region, and flare-region diagnostics.
Tiny/empty regions without derivative support are unavailable rather than zero.

GT also permits comparison with `max(0, input - GT)`: clipped residual MSE and
residual Laplacian-error MSE are reported. The signed residual MSE equals ordinary
restoration MSE algebraically and is labeled accordingly; it is not independent
evidence of physical flare estimation.

These measurements are **heuristic diagnostics**, not calibrated probabilities
and not proof of scene-structure removal. Real flare can have sharp rings and
streaks, and legitimate exposure enhancement can brighten pixels. Subtraction
of encoded RGB values is an intensity-domain proxy, not a radiometrically linear
optical decomposition. Thresholds depend on the resolution and processing domain.
LUCID's use of Laplacian variance and BRISQUE for source-image screening does not
validate this new residual analysis as an uncertainty metric.

`--save_flare_layers` writes a clipped residual PNG and a signed float32 `.npy`
array per image. The array preserves negative differences. Large source images
produce correspondingly large arrays.

For repeated predictions from stochastic runs or different model checkpoints:

```powershell
.venv/Scripts/python.exe evaluate_restoration.py --ground_truth data/test/gt --generated runs/prediction-1 --ensemble runs/prediction-2 runs/prediction-3 --save_uncertainty_maps --output_dir runs/ensemble-evaluation
```

The main prediction and additional predictions contribute to sample standard
deviation (`ddof=1`). The report includes mean, 95th percentile, maximum, and
optional sign-region standard deviation in `[0,1]` RGB units. Saved arrays retain
absolute values. Agreement between wrong predictions can still yield zero
dispersion; `success_probability` intentionally remains `null`.
Repeated paths and filesystem aliases of any member, including the main
prediction, are rejected before evaluation. Separate files with identical pixels
remain valid, since distinct runs can legitimately produce the same output.

## No-reference IQA and sign coverage

The pinned [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch/tree/v0.1.15)
backends use pretrained weights, run without gradients, and record model settings
and the hashes of actual cached weights:

| Metric | Configuration | Direction |
|---|---|---|
| MUSIQ | KonIQ-10k checkpoint, native/multiscale processing | Higher usually indicates better predicted quality |
| NIQE | Original natural-scene statistics, luminance/YIQ, crop border 0 | Lower is better |
| BRISQUE | Original pretrained luminance-statistics/SVM implementation | Lower usually indicates better predicted quality |

NIQE needs at least two complete 96×96 blocks to estimate covariance; incomplete
bottom/right blocks are excluded by the backend. Input-size failures or nonfinite
scores are errors, not substitute zeros. Model-specific preprocessing is recorded
in `protocol.json`.

These metrics assess generic quality/naturalness. They do not directly measure
flare area, sign visibility, text correctness, or calibrated removal confidence.
They do not guarantee a penalty for every haze pattern or color wash.

Sign coverage is instead `count(flare_mask AND sign_mask) / count(sign_mask)`.
Per-sign boxes can also be used, explicitly labeled as bounding-box coverage;
when a sign mask exists it is intersected with each box. A coverage of 1 means
the supplied mask covers the entire annotated sign region. It does not by itself
prove unreadability: flare intensity, contrast, and correct text recovery matter.
There is no universal invented "bad flare" cutoff.

Primary sources:

- [MUSIQ paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Ke_MUSIQ_Multi-Scale_Image_Quality_Transformer_ICCV_2021_paper.pdf)
  and [official implementation](https://github.com/google-research/google-research/tree/master/musiq).
- [NIQE paper](https://live.ece.utexas.edu/research/Quality/niqe_spl.pdf).
- [BRISQUE paper](https://live.ece.utexas.edu/publications/2012/TIP%20BRISQUE.pdf).
- [Local LUCID paper](../papers/LUCID%20Learning%20Unified%20Control%20for%20Image%20Deflaring%20and%20Exposure%20Mastery%20in%20Nighttime%20Photography.pdf),
  Section 4.2 and Table 1, for no-reference evaluation in the presence of exposure ambiguity.

## Reports

| File | Contents |
|---|---|
| `scores.csv` | Per-image scalar metrics, CER/exact-match results, residual/coverage/dispersion fields |
| `per_image.json` | All scores, individual signs, failure flags, unavailable reasons, input hashes |
| `summary.json` | Metric means and counts, pooled CER, sign failures, diagnostic averages |
| `protocol.json` | Exact metric conventions, arguments, package versions, model settings and weight hashes |
| `completion.json` | Written only after the evaluation completes successfully |
| `failure.json` | Error and completed-image count if processing fails |

Interpret scores together. For example, better PSNR or MUSIQ with a changed
`35` to `50` still carries a sign-restoration failure flag. Conversely, a high
residual Laplacian value alone does not establish that a correct sign was removed.
Metrics against pseudo-ground truth must be described as agreement with that
constructed target; the original already-flared photos are not clean references.

## Verification record

On 2026-12-08 the full project suite passed **333 tests**. The evaluator tests
include analytic PSNR/masked-PSNR cases, SSIM against an independent Gaussian
implementation, known ensemble variance, source preservation, JSON/CSV output,
empty masks, missing labels, and changed speed-limit digits or units even when
image scores are perfect.

A real 512×512 CPU evaluation of the previous supplied-pair smoke output completed
with PSNR, SSIM, LPIPS-VGG, MUSIQ, NIQE, BRISQUE, and residual diagnostics. The
pretrained-backend check verified exact repeat scores, zero identity LPIPS, frozen
models, unchanged source files, and actual checkpoint hashes. Local reports are
`runs/evaluation-cli-all-metrics-512/` and `runs/evaluation-backend-smoke/`.

That real pair has no supplied flare/sign masks or verified transcripts, so those
scores are correctly unavailable in its report. Their calculations are exercised
by controlled test fixtures. The optional Tesseract adapter is tested with mocked
engine responses; Tesseract itself was not installed or executed here. These are
execution and correctness checks, not held-out restoration-quality claims.
