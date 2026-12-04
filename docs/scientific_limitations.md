# What the results can tell us

## The label comes from the viewing instruction

Participants watched the material under Attend first and Distract second. They also performed a subtraction task during Distract. A classifier could therefore use differences associated with repetition, order or arithmetic. I cannot tell from a correct prediction how attentive a participant was or how much they learned. Quiz coverage also differed between conditions.

## The test participant was new to the model

The outer folds held out participants. The same videos could appear in training and testing. Generalisation to new videos, other institutions and live use remains open.

## Each trial contributes one observation

A central 120-second window gives the cardiac and EEG summaries a common interval, but it averages over shorter changes. I did not compare alternative window lengths. The small cohorts and the availability of both signals also limit how broadly the results apply.

## The uncertainty matters

The primary comparisons did not establish a consistent gain from fusion. Some intervals include changes large enough to matter in either direction. I did not test equivalence. The bootstrap intervals describe variation across the evaluated participants. The outer folds share training participants.

## Why the pooled results are secondary

In the [pooled analysis](../eeg_ecg_study/results/secondary_pooled/), the SVM improved over cardiac features alone on both metrics after adjustment. Pooling combines different viewing protocols. It also treats each experiment and participant identifier pair as a separate group. I cannot establish whether repeated identifiers refer to the same person. If they do, the same person could appear in training and testing across experiments.

The separate experiment results remain the basis for my conclusions. The [verification record](../reproducibility/known_limitations.md) describes the remaining gaps in the original processing history.
