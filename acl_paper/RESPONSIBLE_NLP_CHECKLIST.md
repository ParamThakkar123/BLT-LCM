# ARR Responsible NLP Research checklist: draft answers

Fill these in on the OpenReview submission form. Section numbers refer to
`paper.tex`. Re-check every answer marked **after reruns** once results are in.

## A. For every submission
- **A1. Limitations?** Yes. The unnumbered "Limitations" section after the Conclusion.
- **A2. Potential risks?** Yes. The Ethics Statement covers MT errors reaching readers who cannot check the source; the systems are research prototypes.

## B. Did you use or create scientific artifacts? Yes
- **B1. Cite creators?** Yes. BhashaSetu (§4, anonymized for review), SONAR (§4), Indic NLP library (§6), SentencePiece (§4), COMET-22 and sacreBLEU (§4).
- **B2. License / terms?** **TODO.** State the licences of BhashaSetu, SONAR (check the model card), Indic NLP library (MIT) and COMET-22 (Apache-2.0) in the Ethics Statement or an appendix.
- **B3. Use consistent with intended use?** Yes. All are research artifacts used for research.
- **B4. PII / offensive content?** **TODO.** Describe any filtering of BhashaSetu, or state that none was done and why.
- **B5. Documentation (languages, domains)?** Partly. §4 names English and Marathi; add the corpus domain.
- **B6. Statistics (split sizes)?** Yes, **after reruns**. §4 gives test and dev sizes (1,000 each), the de-duplication count and the corpus size.

## C. Did you run computational experiments? Yes
- **C1. Parameters and compute budget?** **after reruns.** Add parameter counts per system and GPU-hours (the Ethics Statement has a placeholder).
- **C2. Experimental setup and hyperparameters?** Yes. §3, §4 and Appendix C. No hyperparameter search beyond the τ sweep (Appendix B).
- **C3. Descriptive statistics?** Yes. Mean ± s.d. over three seeds, and paired bootstrap tests (§4, Table 1).
- **C4. Packages used?** Yes. sacreBLEU, COMET-22, Indic NLP library, SentencePiece. Add versions in an appendix.

## D. Human annotators or participants? No

## E. AI assistants
- **E1. Did you use AI assistants?** Yes. An AI coding assistant was used to write and debug the experiment code and to draft text. State this honestly; ARR requires it, and the authors take responsibility for all content.
