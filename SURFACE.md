# Inspecting material on the underside of a printed overhang

## Question

When a reviewer can inspect 10% of equally sized patches on an overhang, does combining printer measurements with geometry locate excess material better than inspecting by geometry alone?

This second endpoint was chosen after the development-part pore audit found a dark feature connected to the designed bore. The surface target measures local dimensional departure from the registered CAD. It does not depend on obtaining enough isolated pores to fit a model.

## Surface patches

Use the nominal 45-degree wedge and the upper roof of the cylindrical bore. Sample a fixed grid of 0.25 mm by 0.25 mm patches on each surface. Patch area uses arc length on the cylinder. Avoid the bore ends, near-vertical shoulders, wedge ends and build plate. Each patch has 25 regularly spaced normals. At each normal, sample the print-time features at a point 0.18 mm inward into nominal material. Use the mean of available samples. All geometry, patch ids and sensor inputs are available before CT.

## CT measurement

Register the original CT using the 11.95 µm physical voxel pitch, opposed external flat faces for x/y translation, and the upper flat face for z translation. Exclude the bore roof and wedge from calibration and report checks on separate flat-face locations. The bottom was affected by part removal. This coordinate convention absorbs global translation and preserves physical scale.

For each normal, sample the original CT on both sides of the CAD at 0.01 mm intervals out to 0.60 mm. Smooth slightly along the normal to mitigate voxel noise. Use median interior and exterior intensities 0.40–0.55 mm from nominal to estimate the local material/air contrast. Require a contrast of at least 3,000 grayscale units and a persistent transition toward air. Use interpolated 50% crossings for the primary endpoint, and repeat at 40% and 60%. A positive distance means the printed material extends past the nominal surface towards the air. Require at least 20 valid rays per patch. Report the median signed offset from those rays.

## Blind comparison

Use parts 1–3 for development. Define a large excess as an offset at or above the 80th percentile of measurable development patches, with a minimum of 0.05 mm. Freeze that threshold and the full part-4 review order before generating its surface measurements. At a 10% budget, count patches beyond this threshold found and missed. Report 5% and 20% as secondary budgets. The review budget applies to all supported patches, including those whose CT subsequently proves unreadable. Report unreadable counts separately.

Compare a historical baseline (the mean offset measured at the same CAD patch on parts 1–3), a trained geometry-and-command model, and the same model with print-time sensor features. Use absolute-error gradient boosting, 80 iterations, 7 leaves, a learning rate of 0.05, 20 minimum observations per leaf, L2 penalty 1, and no early stopping. Train on patch offsets without using part 4. The historical baseline is a strong comparator for repeat builds of the same geometry. Use identical budgets and break ties with a common fixed permutation. Report what happens under the alternative 40% and 60% CT boundaries using the same frozen ranks and primary physical threshold. A single held part cannot establish performance on a different build or machine.
