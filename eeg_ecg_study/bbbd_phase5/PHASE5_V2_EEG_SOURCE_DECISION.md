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



Phase 5 V2 will integrate each complete prespecified interval:



Theta: 4 <= f <= 8 Hz

Alpha: 8 <= f <= 13 Hz

Beta: 13 <= f <= 30 Hz



The frequency boundaries fall exactly on the 0.25-Hz Welch grid.



This is an implementation correction to faithfully represent the

already-frozen 4–8, 8–13, and 13–30 Hz bands. It does not redefine or

expand the feature set.



\## Performance Independence



This correction was identified from the numerical integration

implementation and is not based on Attend/Distract separation,

classifier accuracy, hyperparameter performance, or modality results.



The final Phase 6 empirical analysis will restart from scratch using

the Phase 5 V2 tables.



\## V2 EEG Pipeline



\- EEG source: released derivative EEG BDF

\- Window: identical frozen central 120-second trial window

\- Sampling rate: locally verified 128 Hz representation

\- Welch segment: 512 samples / 4 seconds

\- Hann window

\- 50% overlap / 256 samples

\- FFT length: 512

\- Frequency resolution: 0.25 Hz

\- Full interval integration: theta 4–8, alpha 8–13, beta 13–30 Hz

\- log10 transformation performed at channel level

\- channel-level log band power then averaged within frozen scalp region

