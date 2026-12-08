# Four-part inspection pilot

## Question and decision

Can print-time measurements help a reviewer find more CT-visible interior pore candidates when the reviewer can look at 10% of the eligible regions? The budget counts fixed-size spatial regions. It approximates review volume. No scanner-time or inspector-time savings are inferred.

Use parts 1–3 of the NIST Overhang Part X4 build for development. Reserve part 4 for the final comparison. These parts share a build, machine, alloy and nominal design. The result will concern transfer between parts in that build.

## Reference and eligibility

Use connected low-density regions in the original CT as a reference. Exclude the exterior, designed cavities and image artifacts using a common label-generation procedure. Label them as CT candidates. Count each eligible candidate once by its center. Report exclusions and the minimum size visible under the selection rules. Treat alignment to the build coordinates as measurement calibration. Keep all CT intensities, downstream masks and candidate features out of the ranking inputs.

Partition the design into 0.25 mm cubes. The primary comparison includes cubes containing process measurements whose center is inside the design. Every method reviews the same number of cubes. Report candidate coverage, including candidates outside the eligible set, and the fraction of eligible cubes with a candidate.

## Frozen comparison

- Uniform selection gives an exact expected recall equal to the selected fraction of eligible cubes.
- The engineering rule prioritizes proximity to a design surface, with twice the priority for proximity to a downward-facing surface above the plate.
- A geometry-only model uses location and distances to design surfaces. A second model adds commanded speed and power. The full model adds measured print-time signals. This intermediate comparison tests whether the sensors contribute information beyond settings already known to the operator. Fit all three to regional candidate counts with the same Poisson gradient boosting settings.
- Fix the model at 80 iterations, learning rate 0.05, up to 7 leaves, at least 50 training regions per leaf, and L2 penalty 1. Disable early stopping. Break tied scores by a seeded permutation of sorted regions, shared across methods.
- Rank and save every eligible region in part 4 before the scoring command accesses its candidate file. The primary outcome is the fraction of eligible candidate centers recovered at a 10% regional review budget, rounded down to whole regions. Also report 5% and 20%, selected-region yield, and the number found and missed.

The part-4 prediction is compared once. An observed gain warrants replication on another build. A loss or tie is reported with the same metrics. Later changes to the score or model after this reveal are exploratory.

As an alignment sensitivity check, translate every held-part candidate together by 25 µm in either direction along each single axis, with the rankings fixed. These six perturbations describe sensitivity to coordinate placement. They are not a statistical confidence interval.

Because the CT extraction excludes an outer band, also compare the fixed rankings within cells whose centers are at least 0.40 mm inside the nominal surface. A cell corner is at most 0.217 mm from its center. Recompute the 10% budget and denominator inside this smaller review domain. This checks whether the result depends on including near-surface regions in the review budget.

## Sources

The registered process archive and its published uncertainty analysis describe how the machine and CT coordinate systems relate. NIST also provides the original reconstructed CT image sequences and the designed surface geometry. [Registered measurements](https://data.nist.gov/od/id/mds2-3761) · [Registration report](https://doi.org/10.6028/NIST.AMS.100-69) · [Original CT volumes and design](https://data.nist.gov/od/id/mds2-2291)
