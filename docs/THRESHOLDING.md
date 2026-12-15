# How to set thresholds

RADIX finds the tissues for you. The thresholds decide which pixels *inside*
each tissue count as positive cell-wall signal (FITC and TRITC). Setting them
involves some judgement, but if you follow the same rule every time the
results stay consistent and reproducible.

## The rule

**Raise the minimum until the cell-wall pixels are separated from the
background, and no further.**

- "Background" means the dim pixels between walls (cell lumens, gaps,
  out-of-focus haze).
- If you're unsure, stop a little early. **A few background pixels left in
  are fine.** Most low-intensity pixels are already removed at that point, so
  a handful of stray ones barely change the measurement.
- Don't push the minimum so high that parts of the walls start to disappear.
  Losing real signal does more harm than keeping some background.
- Leave the **maximum at the top** (65535 raw / 100% normalized).

## Step by step

1. **Run segmentation first** (tab 1). Threshold tuning needs the prediction
   masks.
2. **Choose a threshold mode** and stick with it for the whole dataset.
   - **Raw**: the same absolute cutoff for every image. Works best
     when all images were taken with the same microscope settings.
   - **Normalized**: each image is rescaled to 0–100% first, which
     evens out brightness differences between images.
   - Either way, the reported intensities are measured on the raw data.
3. **Pick a tissue** and turn on **Auto-crop** so you can see thin layers
   like the endodermis clearly.
4. **Keep the threshold-only masks on** (the default). The white-on-black view shows
   exactly which pixels pass the threshold, which makes it easier to judge
   than the colour overlay.
5. **Raise the FITC minimum** slowly, watching the threshold-only mask. Stop
   once the walls stand out as clean outlines and the space between them is
   mostly black. Do the same for TRITC.
6. **Optional: check the intensity distribution.** Turn on the
   intensity-distribution plots to see the pixel intensities in the tissue.
   Background usually forms a large peak at the low end, and a good minimum sits just
   past that peak.
7. **Optional: start from a suggestion.** "Percentile suggestions" computes
   intensity percentiles for each tissue across all samples. In raw mode you
   can apply one as a starting point, then adjust it by eye using the rule above.
8. **Repeat for each tissue.** Each tissue has its own thresholds. *Copy to
   all tissues* gives you a starting point, but check each tissue
   individually.
9. **Check other samples.** The same thresholds are applied to **every
   sample** in the batch. Use ◀ ▶ and the *Random spot-check* to make sure
   they also work on bright and dim samples and on every condition or
   species in your dataset. If one sample looks off, adjust and re-check the
   others. The *Outlier check* finds the samples whose % of positive pixels
   is furthest above and/or below the average across all samples (pick the
   channel, and highest, lowest, or both); these are the ones most likely to
   need a different threshold. Only one of the spot-check and the outlier
   check is shown at a time.

## Good practice

- **Use one set of thresholds** for all samples you want to compare.
  Changing thresholds between groups makes the comparison meaningless.
- **Tune on a mix of samples** from all conditions, not just one group. If
  you can, tune without knowing which sample belongs to which treatment.
- **Keep "Include thresholds in output" on** (tab 3). The CSV then records
  the exact settings, which you'll need for the methods section and for
  re-running the analysis.
