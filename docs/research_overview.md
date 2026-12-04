# Why compare EEG and cardiac features?

Collecting a second physiological signal adds work for the researcher and the participant. It also creates another way to lose a trial. In Experiment 3, for example, one missing derivative EEG recording meant dropping both viewings of the same video for one participant to keep the conditions paired.

I wanted to know what the additional signal contributed on the trials where both were available. I compared the combined model with each single-signal model for the same held-out participant. This lets me ask two different questions.

* If EEG is already available, does adding cardiac information help?
* If cardiac information is already available, does adding EEG help?

The answers can differ even for the same classifier and experiment. Keeping both comparisons also avoids choosing a baseline after seeing the results.

## Connection to the DSRM project

The empirical study concerns classification when both signals are available. The [offline framework](../dsrm_framework/architecture/) addresses a separate problem. Before combining observations, it checks whether they belong to the same trial, cover the requested interval and have enough timing and validity information.

Earlier BBBD studies have examined condition classification and synchrony. Differences in participants, windows and scoring make direct performance rankings difficult. My focus here is the change within each participant under a common evaluation procedure.

[Study methods](methodology.md) · [Limits on interpretation](scientific_limitations.md)
