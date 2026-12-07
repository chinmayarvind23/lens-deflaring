# Review synthetic flares on the collected photos

Run `scripts/augment_flares.py` to add Flare7K++ patterns to the Minneapolis and
Pheonix photographs, match the addition to a selected light's color, and approve
each result yourself. The app is local, uses the existing Python environment, and
does not load LUCID or need a GPU.

## Data setup and launch

The project currently contains 56 photos in `data/Minneapolis` and 9 HEIC photos in
`data/Pheonix`. The spelling `Pheonix` is intentional: it matches the existing folder.
The official Flare7K++ archive has now been downloaded and its **5,962 compound
patterns** (5,000 synthetic plus 962 real-captured patterns) extracted locally.
The download manifest is `data/Flare7Kpp/download_manifest.json`.

To reproduce the download on a new machine, run:

```powershell
.venv/Scripts/python.exe scripts/download_flare7k.py
```

The downloader uses the authors' [official archive](https://github.com/ykdai/Flare7K#data-download),
resumes partial transfers, validates extracted ZIP-entry checksums, and records the
archive SHA256. It keeps the approximately 4 GB archive under `data/Flare7Kpp-download/`
and extracts only the compound pattern folders:

```text
data/Flare7Kpp/
  Flare7K/Scattering_Flare/Compound_Flare/
  Flare-R/Compound_Flare/
```

Then, from the project root in PowerShell:

```powershell
.venv/Scripts/python.exe scripts/augment_flares.py --flare_root data/Flare7Kpp
```

## Generate every candidate first, then review

To create full-size outputs for all collected photos without pretending they have
been approved:

```powershell
.venv/Scripts/python.exe scripts/augment_flares.py --generate_candidates --flare_root data/Flare7Kpp --output_dir data/flare-candidates --strength 1.5 --seed 42
```

Add `--workers 2` to process two full-resolution photos concurrently when enough
RAM is available; the default is one. Each photo has its own deterministic seed,
so worker count does not change its output pixels.

This writes one **pending, unapproved** candidate per image. The original source
files remain unchanged. Review `data/flare-candidates/previews/` or the labeled
`contact-sheets/`; full-size augmented images are under `input/`, oriented original
references under `reference/`, and added flare layers under `flare/`. JSON metadata
records `approved: false`, `review_status: pending`, light location/color, random
seed, source/asset/output hashes, and GPS when available. `summary.json` reports
completion and source preservation. It never claims automatic realism approval.

The actual collected-photo run is complete under `data/flare-candidates/`: **65
full-size candidates** (56 Minneapolis and 9 Pheonix), with 11 contact sheets.
It used seed 42, strength 1.5, two workers, and light-position corrections in
`data/flare-light-overrides.json`; colors were sampled from the selected lights.
Every candidate remains pending manual approval. The previous pass is preserved
in `data/flare-candidates-initial/` because visual review found rectangular asset
boundaries. The current v3 batch removes the dark floor and softly fades asset
borders before transformation, as described below. Use the current folder for
review.

The independent full-batch audit passed: all 65 source hashes are unchanged,
references match the oriented originals pixel-for-pixel, dimensions and output
hashes match, and every output has a nonzero color-matched addition. All 65 ICC
profiles and all 62 available GPS locations were preserved. Evidence is in
`data/flare-candidates/verification.json`. All 11 contact sheets were inspected;
no obvious hard rectangular asset borders remain. `visual-review.json` records
four candidates to inspect for emitter choice or strength/shape, including
Pheonix/IMG_4727's selected bright green sign. This is technical verification,
not manual realism approval.

Use `--limit 2` for a short preview, then repeat the identical command without
`--limit` to finish that batch. Resume verifies source hashes, assets, seed,
strength, synthesis version, overrides, and saved output hashes. Changed settings require a new
output directory; existing proposals are not overwritten.

For an automatic light proposal that picked a sign/window rather than the actual
light, supply `--light_overrides path/to/lights.json`:

```json
{
  "Minneapolis/20261123_180527": {
    "normalized_xy": [0.45, 0.2],
    "rgb": [255, 190, 100]
  }
}
```

Coordinates range from 0 to 1 over the oriented image. `rgb` is optional: omit it
to sample the selected light's neighboring unsaturated pixels. These are light
selection settings, not approvals of realism. The example coordinates/colors are
illustrative and must be adjusted for the actual photo.

Open the exact saved candidates in the approval app:

```powershell
.venv/Scripts/python.exe scripts/augment_flares.py --review_candidates data/flare-candidates --flare_root data/Flare7Kpp --output_dir data/flare-reviewed
```

The first displayed candidate is loaded from the saved files, with its original
flare asset, seed, light position, color, and intensity restored. It is not a new
random proposal. Regenerate, choose color, or adjust intensity as needed. Only
clicking **Approve** writes the selected result to the separate approved folder.
The pending batch stays available for provenance and comparison.

For another dataset location or output directory:

```powershell
.venv/Scripts/python.exe scripts/augment_flares.py --flare_root "D:/datasets/Flare7Kpp" --output_dir data/flare-reviewed --shuffle --seed 42
```

`--inspect` validates directories and reports image/pattern counts without opening
the app. `--input_dirs` accepts one or more photo folders. For a custom extracted
layout, repeat `--flare_dir PATH` for each **compound pattern** directory. Do not
point it at full training/test photos or `Light_Source` annotations. By default,
only compound patterns from the two listed datasets are sampled; additional
reflective patterns are not mixed in separately.

## Approval loop

1. The app opens a photo, proposes a bright light location, samples its color, and
   displays one synthesized candidate next to the original.
2. **Click the actual light in the left image.** This updates placement and samples
   the light's nearby unsaturated pixels. If the core is clipped, the sampler expands
   through circular neighborhoods of 1.2%, 2.5%, 5%, and 8% of the shorter image side,
   excluding dark background pixels and selecting brightness only after removing
   clipping. It stops when there is enough nearby unclipped glow. A severely clipped
   source remains flagged as uncertain even when a colored halo supplies a better
   estimate than white. Automatic detection can select a bright
   sign or reflection; the click is the correction mechanism.
3. Use **Choose light color / C** if the light is clipped white or its sampled hue
   is inaccurate. The script tints the flare pattern to that color.
4. Use **Reject / new flare / R** for another random pattern and geometry. Nothing
   is saved from the rejected candidate.
5. Use **Stronger / +** to exaggerate the *same* candidate by 1.5×, or **Weaker / -**
   to reduce it. The default strength is 1.0 and the upper bound is 12.0. Adjust
   them with `--strength` and `--max_strength`.
6. Use **Approve / A** only when the candidate looks acceptable. This saves it and
   advances to the next photo. **Skip / S** advances without saving. **Quit / Q**
   closes the app; rerunning skips already approved images in the output folder.

Increasing intensity does not correct a hue mismatch; light selection and color
matching do that. Exaggeration also increases clipping, which the app reports.
The loop has no automatic acceptance and never claims to measure realism.

## Saved data

Only approvals create samples in the approved output folder:

```text
data/flare-reviewed/
  input/Minneapolis/20261123_180527.png       # original + approved synthetic flare
  reference/Minneapolis/20261123_180527.png   # oriented original photo
  flare/Minneapolis/20261123_180527.png       # added flare layer for inspection
  metadata/Minneapolis/20261123_180527.json
```

Pheonix samples use the same layout under `Pheonix/`. Output pixels retain the
source photo's full oriented dimensions, even though previews are smaller. HEIC
input is read using `pillow-heif`, already included in the project requirements.
Source files are unchanged. EXIF/GPS information is copied into output PNGs when
available, and parsed GPS coordinates are also recorded in JSON. A missing GPS
location is recorded as null; no location is invented.

All three full-size PNGs retain the original photo's ICC color profile. Review
previews and the app's display convert resized copies to sRGB using that profile,
so a Display-P3 or other tagged camera photo is not silently displayed as sRGB.
This changes preview display values only; full-resolution exported pixel values
stay in the source color space. Metadata records the source ICC profile hash.

Each JSON records the source/asset/output hashes, coordinates, sampled RGB,
random seed, geometry, gamma, intensity, clipping fraction, and approval status.
An approval timestamp is added only after explicit approval. Existing output
samples are never overwritten.

**The reference is not clean ground truth.** These collected photographs already
contain real flare. This makes a pair for removing the *added* synthetic flare;
it does not create a clean target for removing all flare or correcting signs.
Use independently corrected targets for that training objective. Keep all
augmentations of the same original photo/location in the same dataset split.

## Relationship to the paper pipeline

The synthesis follows the additive gamma-linearized composition used by
[Flare7K's official loader](https://github.com/ykdai/Flare7K/blob/main/data_loader.py)
and the local LUCID implementation in
`code/LUCID/dataloader/utils/flare_synthesis.py`: choose a flare pattern, prepare
and transform it, add its intensity to the photo, clip, and return to display
space. Gamma is sampled from 1.8–2.2.

Before geometric transformation, this tool subtracts each channel's first
percentile dark floor in gamma-linear RGB, then applies a raised-cosine fade
across the outer 20% of each asset edge. The central region retains its intensity,
and the outer boundary reaches zero smoothly. This prevents black padding from
hiding a pattern's original background offset and avoids visible rotated
rectangles where an asset's glow meets its boundary. Metadata records the floor,
feather settings, and synthesis version; resuming an older algorithm's batch
requires a separate output directory.

This review tool deliberately adds scene-based color matching and manual
approval. It preserves the source exposure, noise, and dimensions. Its flare
geometry is aligned to the selected light; its tint replaces the pattern's
original hue variation with the chosen light color. This is a controllable
augmentation heuristic, not an exact optical simulation or a reproduction of
every random augmentation in the paper.

Automated tests use small generated pattern fixtures to check deterministic
composition, light placement, color matching, source preservation, and saving
only through explicit approval. Those fixtures are not Flare7K++ assets. No
collected-photo candidate has been manually approved on the user's behalf.

Local verification also rendered the actual review widgets with one 2992×2992
Minneapolis JPEG and one 3024×4032 Pheonix HEIC, using a synthetic test pattern.
Both retained GPS, the strength control changed the candidate, original hashes
were unchanged, and no approved files were written. The report is
`runs/flare-augmentation-smoke/verification.json`. This verifies the app and file
formats; it does not validate the realism of actual Flare7K++ compositions.
