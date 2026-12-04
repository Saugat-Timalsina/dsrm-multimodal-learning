\# Phase 5 V2 — EEG Band Integration Amendment



\## Status



PRE-MODELING IMPLEMENTATION CORRECTION



The frozen EEG band definitions remain unchanged:



\- Theta: 4–8 Hz

\- Alpha: 8–13 Hz

\- Beta: 13–30 Hz



Phase 5 V1 implemented theta and alpha using half-open frequency masks

with trapezoidal numerical integration.



At the frozen Welch frequency resolution of 0.25 Hz, this caused the

theta integral to terminate at 7.75 Hz rather than 8.00 Hz and the

alpha integral to terminate at 12.75 Hz rather than 13.00 Hz.



\## V2 Rule



Phase 5 V2 integrates each complete prespecified interval:



\- Theta: 4 <= f <= 8 Hz

\- Alpha: 8 <= f <= 13 Hz

\- Beta: 13 <= f <= 30 Hz



The frequency boundaries fall exactly on the 0.25-Hz Welch frequency

grid.



This is an implementation correction to faithfully represent the

already-frozen 4–8 Hz, 8–13 Hz, and 13–30 Hz bands. It does not redefine

or expand the EEG feature set.



\## Performance Independence



This correction was identified from the numerical-integration

implementation and was not based on:



\- Attend-versus-Distract feature separation

\- classifier accuracy

\- balanced accuracy

\- macro-F1

\- modality performance

\- outer-test results



The final Phase 6 empirical analysis will restart from scratch using

the Phase 5 V2 feature tables.



Any preliminary Phase 6 engineering-validation scores are not research

results and will not be reused for final hyperparameter selection.



\## Frozen V2 EEG Feature Extraction



EEG source:

\- released derivative EEG BDF



Analysis window:

\- one central 120-second window per retained participant × condition × video



Sampling rate:

\- 128 Hz in the released derivative representation



Welch PSD settings:

\- Hann window

\- nperseg = 512 samples

\- 4-second segment duration

\- noverlap = 256 samples

\- 50% overlap

\- nfft = 512

\- frequency resolution = 0.25 Hz

\- detrend = constant

\- scaling = density

\- average = mean



Frequency bands:

\- Theta: 4–8 Hz

\- Alpha: 8–13 Hz

\- Beta: 13–30 Hz



Band integration:

\- full inclusive frequency interval

\- trapezoidal numerical integration



Feature construction:

1\. Compute absolute band power separately for each EEG channel.

2\. Apply log10 transformation to each channel-level band-power value.

3\. Average channel-level log10 band powers within each frozen scalp

&#x20;  region.

4\. Produce 12 EEG predictors:

&#x20;  3 frequency bands × 4 scalp regions.



Frozen scalp regions:

\- frontal

\- central

\- parietal

\- occipital



No normalization is applied during Phase 5 feature extraction.

Normalization will occur only within training data during Phase 6 LOSO

evaluation.



No model fitting is performed as part of this amendment.

