# Ti–6Al–4V thermal inspection protocol

Use the 60-layer thin wall from Zamiela et al. A positive observation is a thermal frame that the authors matched to XCT porosity within 0.5 mm. Several frames can match one physical pore. The authors do not provide pore identifiers in the linked table. The unit of review and scoring is one frame.

Reserve the middle quarter of the observed wall length (37.5% to 62.5% of the Y-coordinate range, inclusive), across all layers. Exclude training frames within 1.0 mm of either boundary. Use every remaining observation on both sides for training. This tests spatial interpolation on one print, with a gap twice the authors’ registration radius. Report the actual nearest train–test distance and the number of held positive and negative labels. Keep the split if either class is absent.

Rank the held frames with two classifiers. Both use Y and Z position. The thermal model also uses the five published print-time quantities: melt-pool area, eccentricity, maximum temperature, and the row and column of the hottest pixel. Treat identical coordinates as belonging to the same partition across layers. The print-time quantities use only the observed frame. Frame ID orders ties but is excluded as a predictor, as are elapsed time, pore size and the presence label.

For each model use scikit-learn histogram gradient boosting with binary log loss, 80 iterations, learning rate 0.05, 7 leaves, 30 observations per leaf, L2 penalty 1, no early stopping and random seed 417. Do not tune model settings on the test stripe. Sort ties by a common seeded permutation of frame IDs. Keep rankings before reading held labels for scoring.

At the primary 10% review budget, round down to whole frames. Report positive frames recovered, missed and selected, along with recall, selection yield and the exact uniform-selection expectation. Also record 5% and 20% budgets. No outcome here measures cross-build transfer or unique-pore sensitivity.

Source data and author labeling procedure are available from [Harvard Dataverse](https://doi.org/10.7910/DVN/BWHYEH) and [Data in Brief](https://doi.org/10.1016/j.dib.2023.109722).
