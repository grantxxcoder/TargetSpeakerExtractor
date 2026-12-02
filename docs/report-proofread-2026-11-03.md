# Report proofread, 2026-11-03 (final pass)

Fresh pass over the working tree. Nothing in `report/` was edited. `(opt)` = judgement call. `(old)` = still open from report-proofread-2026-10-29.md. Spell check (aspell, en_GB): one typo. "enrollment" is consistent (44×), so it is left as is.

## Fix first: meaning wrong or inconsistent (verified against the files)
- [x] conclusion.tex l.6 "compared with the baseline without inventing more words" → e.g. "with about the same number of invented words per trial". Results l.75: the extension invents 2.26 per trial against the baseline's 2.24, and FR@2 rises from 41.13 to 47.74 %.
- [x] results.tex l.75 "(2.24 against 2.26 words per trial)" → "(2.26 against 2.24 …)". The sentence names the extension first, but 2.24 is the baseline's number.
- [ ] setup.tex l.17 "ties broken by fewer invented words" vs l.23 "Epoch 21 is chosen as the tie break Whisper WER is lower" → state one tie-break rule.
- [ ] setup.tex l.23 "Epochs 21 and 27 tie on validation LCF-WER (39.59\,\% against 39.23\,\%)" → "are within noise of each other (epoch 21 39.59 %, epoch 27 39.23 %)". The chosen epoch has the higher number.
- [x] results.tex l.31 caption "248 two-speaker test trials" → the comment on l.23 says this figure uses 249 (000372 kept). Make the caption match the data.
- [x] conclusion.tex l.12 "transciption" → "transcription"
- [ ] baseline_architecture.tex: `figures/baseline_architecture.tex` (fig:baseline-architecture) is never \input. Include it or delete it.
- [ ] baseline_architecture.tex l.121 "The same $\varepsilon_\textup{abs}$ floors" → "The $\varepsilon_\textup{abs}$ term floors" ("same" has nothing to point back to)
- [ ] (opt) baseline_architecture.tex l.157 "roughly \SI{30}{\percent} of the present branch" → "of $|L_\textup{pres}|$" (that is what the formula computes)
- [ ] (opt) extension_architecture.tex l.194 "removing $t=1$ from the first summation" → "separating the $t=1$ term from" (the term is kept)
- [ ] (opt) results.tex l.5 "The hypothesis, tested in" → "discussed in" (§RQ2 calls it untested)
- [ ] (opt) setup.tex l.17 "highest LCF-WER of the chosen checkpoints" → "shortlisted checkpoints"
- [ ] (opt) setup.tex l.46 "can receive a whole trial and score against a full transcript" → "…, whose transcript is then scored against the full reference" (Gemini does not score)
- [ ] (opt) results.tex l.187 "Of the extractors, WeSep" → "Of the systems" (no processing is in the list)
- [ ] (opt) litreview.tex l.22 "more than doubled its word error rate (WER) compared with the unprocessed input on real recordings from 19.5" → "more than doubled the word error rate on real recordings, from 19.5 % for the unprocessed input to 41.5 %"

## frontmatter/abstract.tex
- [ ] l.2 "whenever the target speaks, however the extension" → "; however, the extension"
- [ ] l.2 "by dropping the word error rate from 52.05" → run-on: "…: the word error rate drops from 52.05 % to 41.81 %, the rate … drops …, and the share … drops …, but …"
- [ ] l.2 "holding the same conclusions as the simulated data" → "with the same conclusions as on the simulated data" (old)
- [ ] (opt) l.2 "and states the relationship" → "and to state" (old)
- [ ] (opt) l.2 "over this baseline, where the Gemini" → ", with the Gemini word error rate … dropping"

## frontmatter/nomenclature.tex
- [ ] l.84 "section which I reference" → "section, which I reference"
- [ ] (opt) l.84 "To save space for explanations … I have made the specific declarations" → "To save space, the explanations … are given in"

## frontmatter/acknowledgements.tex
- [ ] l.15 "their layout and style was suggested" → "were suggested"
- [ ] l.16 "the specific manner on how to calculate it" → "how to calculate it"
- [ ] l.17 "into the code and recorded them separately" → "and recording them separately"
- [ ] l.17 "the tool would make experiments" → "run experiments"
- [ ] l.22 "except needed help remembering" → "except that I needed help remembering"
- [ ] l.24 "were my own ideas, in which I only used Claude" → "for which"
- [ ] l.14 "not given access to writing directly to the report" → "not given write access to the report" (old)
- [ ] l.14 "were sourced by the original authors" → "sourced from" (old)
- [ ] l.15 "specifically I prompted" → "For \autoref{fig:pipeline} specifically, I prompted" (old)
- [ ] l.19 "Equations and Formulations:" → "Equations and formulations:" (old)
- [ ] l.22 "cited this identity to the paper by" → "attributed this identity to" (old)
- [ ] l.24 "Created Metrics:" → "Created metrics:" (old)
- [ ] (opt) l.7 "code was needed" → "were needed"; "and then cases where" → "and in cases where" (old)
- [ ] (opt) l.14 "was not clear or inaccurate" → "was unclear or inaccurate" (old); "fair and accurate to not misrepresent" → "so as not to misrepresent"
- [ ] (opt) l.17 "the baseline and extension model" → "models" (old)
- [ ] (opt) l.18 "but rather for setup" → "but rather serve setup" (old); "Thus I prompted" → "Thus, I prompted"
- [ ] (opt) l.21 "I used Claude to verify" → "Claude Code" (old)
- [ ] (opt) l.22 "until the KL term myself" → "up to the KL term" (old)

## introduction/introduction.tex
- [ ] l.5 "as its stand-in and is used to select checkpointed models" → "as its stand-in, which is also used to select checkpointed models"
- [ ] (opt) l.5 "\cite{google2026geminilive} though every measurement" → ", though" (old)
- [ ] (opt) l.12 "Finally to test" → "Finally, to test" (old)

## litreview/litreview.tex
- [x] l.32 "had agreed with human choices" → "agreed"
- [x] l.26 "Finally the WER is only defined" → "Finally, the WER"
- [x] l.14 "Band-Split RNN" → "band-split RNN" (abstract and nomenclature use lower case)
- [ ] l.26 "and secondly another word" → run-on; split into two sentences (old)
- [x] l.32 "Gemini Flash 2.0" → "Gemini 2.0 Flash" (old)
- [ ] (opt) l.10/22/26 SDR defined twice (l.10, l.22), WER defined twice (l.22, l.26) → define each once
- [ ] (opt) l.10/22 "Therefore it is important", "By nature it is", "Thus the first issue" → comma after the opener
- [ ] (opt) l.34 "In Manakul et al. the study" → "In Manakul et al., the study"
- [ ] (opt) l.26 "\cite{iwamoto2022bad} and secondly" → ", and secondly,"
- [ ] (opt, old) l.3 "The section presents" → "This section"; l.10 "target speaker always present" → "always being present"; l.32 "positional bias which is an idea", "audio language models keep" → "LAMs", "hallucination too as found by" → drop "too"; l.34 "presented to the LLM" → "LAM"

## conclusion/conclusion.tex
- [ ] l.6 "perceptual and signal domain measures" → "signal-domain"
- [ ] l.12 "Therefore ideas include: data augmentation techniques of the enrollment" → "Therefore, ideas include: data augmentation of the enrollment"
- [ ] l.9 "can confound the extractor to expect" → "may lead the extractor to expect" (old)
- [ ] (opt) l.6 "The general findings include how" → "include that" (old)
- [ ] (opt) l.12 "The target presence gate" → "target-presence gate"; "Right now the main issue" → "Currently, the main issue"; "to try and explore" → "to explore"
- [ ] (opt) l.9 "Gemini can change as it is a closed model both between runs and versions" → "Gemini, as a closed model, can change both between runs and between versions"

## methodology/data.tex
- [x] l.8 "ratios such as the Signal-to-Noise" → "parameters such as" (RT60 and chunk length are not ratios)
- [x] l.8 "using real-data, loss design" → "real data, loss design"
- [ ] l.12 "streets, and cafés" → "streets and cafés" (no Oxford comma elsewhere)
- [ ] l.29 "range of $-10$ to 10 dB" / "range of 0 to 20 dB" → \SIrange (l.31 uses \SI)
- [ ] l.21 "\textit{Case 1}, both speakers present, \textit{Case 2}" → semicolons between cases (old)
- [ ] l.21 "Finally the noise clips" → "Finally, the noise clips" (old)
- [ ] l.21/35 "the other speaker alone" vs l.33 "interferer only" → one label (old)
- [ ] l.25 "first attempted to be drawn" → "is drawn first from a different book; failing that, …" (old)
- [ ] l.25 "by applying a random EQ filter to the clip" → "applying" appears twice in the sentence (old)
- [ ] l.31 "which covers a carpeted office to a large room" → "which ranges from" (old)
- [ ] l.31 "rather than sampled and a room" → "rather than sampled, and a room" (old)
- [ ] (opt) l.6 "available choices of publicly available" → "limit the choice of publicly available datasets"; "leaked and invented word measures" → "leaked- and invented-word measures"; "every trial has its unprocessed mixture" → "must have" (old)
- [ ] (opt) l.35 "evaluation of the simulated data seen in" → "evaluation on the simulated data, reported in"
- [ ] (opt) l.38 "and the enrollment audio is of" → ", and"; l.40 "headset which can pick up" → "headset, which"
- [ ] (opt, old) l.8 "enrollment quality and injecting" → add comma; l.12 "considering environments such as" → "covering", "is towards a base case" → "is on a base case"; l.17 "drawn from WHAM!." → drop "."; l.25 "that the target speaker speaks" → "in which", "Again to avoid bias" → "Again, to avoid bias"; l.33 "49.5\% both" → "49.5\,\%"

## methodology/baseline_architecture.tex
- [x] l.11 "is in suitable form" → "is in a suitable form"
- [ ] l.30 "six blocks again following" → "six blocks, again following"
- [ ] l.45 "frame $j$ of the, $e$, enrollment's" → "frame $j$ of the enrollment's ($e$)"
- [ ] l.62 "After testing it was found" → "After testing, it was found"
- [ ] l.110 "Finally the term is evaluated" → "Finally, the term"; "window lengths namely:" → "window lengths, namely" (old)
- [x] l.145 "(occurs in" → "(this occurs in" (old)
- [ ] (opt) l.3 "Refer to Figure~\ref{fig:pipeline}" → "\autoref"
- [ ] (opt) l.11 "contains two dimensions of the audio signal" → "has two dimensions, time and frequency"; l.15 "that span over time" → "that span all frames"
- [ ] (opt) l.20 (i) starts lower case, (ii)/(iii) upper case → pick one
- [ ] (opt) l.40 "taken as is" → "taken as-is"; l.77 "both use cases and so" → ", so"; l.80 "Therefore the first step" → "Therefore, the"; l.113 "absolute level loss" → "absolute-level"; l.132 "of the target's level the term" → "level, the term"
- [ ] (opt) l.156 "$L_\text{pres}$ and $L_\text{MR}$" → \textup, as elsewhere
- [ ] (opt, old) l.4 "Band-split Recurrent Neural Network" → sentence case; l.15 "The split is 257 frequency bins into 32" → "The 257 frequency bins are split into 32"; l.71 "only addition as it widens" ("as" reads as "because"); l.95 "It views the leaked" → "First, it treats", to pair with "Secondly"; l.98 "it does not constrain" → "the loss"; l.113 "The model should penalise" → "The loss"; l.145 "can draw a trial" → "can come from a trial"; l.149 "silent branch" → "absent branch"; l.156 "The reason for this term" → "this weight"; l.157 "\num{-5.91}" vs l.159 "5.9088" → one precision

## methodology/extension_architecture.tex
- [ ] l.193 "since $z_t \in \{0, 1\}$ exactly one" → add comma
- [ ] l.119 "\text{By Jensen's Inequality}" → "\text{by Jensen's inequality}"
- [ ] l.161/165 "Suppose" … "then term 1 can be simplified" → "Write" … "; term 1 then simplifies as follows:"
- [ ] l.142 "Let the right-hand side of \eqref{eq:objgate} form part of the objective to obtain" → "Taking the right-hand side … as part of the objective gives"
- [ ] l.211 "Instead leverage Monte Carlo sampling" → "Instead, Monte Carlo sampling is used"
- [x] l.49 "Zhang et al. \cite" → "Zhang et al.~\cite" (otherwise LaTeX inserts a sentence space)
- [ ] l.211 "binary Concrete distribution" → end with ":" (a display follows) (old)
- [ ] l.66 "the average of the band states, $\hat{h}_t$ is" → "…band states and $\hat{h}_t$ is" (old)
- [ ] l.66 "and let $\psi = (\omega, \omega_0)$" → new sentence "Let $\psi = …$." (old)
- [ ] (opt) l.211 "is an unbiased estimate" → ", which gives an unbiased estimate" (old)
- [ ] (opt) l.211 "will potentially not change … so $\partial z_t / \partial \pi_t = 0$" → "will not change"
- [ ] (opt) l.80 "Therefore, expressed as a probability:" → "Its distribution is then:"; l.93 "to set the transition matrix $A$, the sample mean" → "…, note that the sample mean"
- [ ] (opt) l.20 "\eqref{eq:tfmap-cos} which is measured" → ", which"; l.47 "Even split into parts" → "Even when split"; l.33 "split exactly into the equation:" → "split exactly as:"; l.151 "is present and thus" → ", and thus"; l.194 "Therefore subtracting" → "Therefore, subtracting"
- [ ] (opt) l.54 "$Z_t$" then "$z_t$" with no explanation of the switch
- Close old item l.161 "posterior has a closed form": the text is fine, and the logged fix was wrong.

## methodology/metrics.tex
- [ ] l.69 "where the higher ratio means" → ", where a higher ratio means"
- [ ] l.7 "and the interferer speaker" → "and of the interfering speaker" (old)
- [ ] l.58 "Signal-to-Distortion/Interference/Artefact Ratios" → sentence case (old)
- [ ] (opt) l.60 "output audio such as an interfering speaker" → ", such as"; "SDR is used to measure" → "The SDR"
- [ ] (opt) l.46 "invented words as defined in \eqref{eq:frk}" → ", as given in"; l.15 "minimum edit-distance formula" → "minimum-edit-distance"
- [ ] (opt, old) l.7 "When a system produces output, either the offline", "The two anchors get transcribed as well"; l.9/18/38/54 Title Case headings; l.13 end WER display with ","; l.40 "and is only computable" → ". It is only computable"; l.41 "the mean invented count per trial of the number of words"; l.52 "as defined by \cite{koenecke2024careless}" → "Koenecke et al.~\cite"; l.73 "bounds of the results section" → "used in"

## appendices/appendices.tex
- [ ] l.105 "The target's headset and it also picks up" → "The target's headset, which also picks up" (old)
- [ ] l.130 "The transition matrix of the Markov prior in" has no verb → "…, set by \eqref{eq:transition-fit}, is:" (old)
- [ ] (opt) l.40 "Peak after which" → "Peak above which"
- [ ] (opt) l.112 "same-sex" vs l.56 "Same-gender" (old)

## experiments/setup.tex
- [ ] l.6 "the answer remains the same which can be memorised" → "the same, which"
- [ ] l.6 "Therefore the swap ensures" → "Therefore, the swap"
- [ ] l.11 "A batch size of 3 was used, thus 6 samples" → "was used, so 6 samples"
- [ ] l.17 "Finally a consideration is that" → "Finally, a consideration"
- [ ] l.21 "target present loss" → "target-present"
- [ ] l.23 "Epoch 21 is chosen as the tie break Whisper WER is lower." → "…because its Whisper WER, the tie-breaker, is lower." (see Fix first)
- [ ] l.23 "although sporadic" → "although erratically"
- [ ] l.42 "a clear distinction for whether" → "of whether"
- [ ] l.46 "Gemini Live will reply then to a fragment" → "would then reply to a fragment"
- [ ] l.46 "a trial will cut short" → "will be cut short" (old)
- [ ] (opt) l.11 "During training the AdamW" → add comma; "would just output silence as this term" → "since this term"
- [ ] (opt) l.15 "An early stopping mechanism" → "early-stopping"; l.17 "will create a shortlist" → "creates"; l.21 "as by the validation live model results it can be seen that" → "as the live model's validation results show"; l.28 "has not arrived yet and thus" → ", and thus"; l.46 "for few justifiable reasons" → "with little justification"
- [ ] (opt) l.3 subsection order in the roadmap sentence; l.53 list the two latency components in the order they are explained
- [ ] (opt, old) l.11 "stops improving" → "stopped"; l.17 "chosen by the model with the lowest validation loss" → "chosen as the checkpoint with"; l.21 "validation WER" ×2 → "LCF-WER"; l.23 "for the context of" → "in"; l.28 "): baseline BSRNN" → "the baseline"; l.42 "hallucinates" → "invents words"; l.50 "reduces inventing words on silence" → "reduces invented words", "a target said but were suppressed" → "the target said but that were suppressed"

## results/results.tex
- [ ] l.119 "…only on top of the leak weight but against the control, the change is within the noise" → "…leak weight; against the control, the change is within the noise"
- [ ] l.152 "over a median of three runs" → "as the median of three runs"
- [ ] l.199 "in which additional speaker information can be added" → "showing that"
- [ ] l.53 "has a better SIG and OVRL score" → "has better SIG and OVRL scores"
- [ ] l.55 "not by a convincing margin" → "though not by a convincing margin"
- [ ] l.55 "Therefore by the signal metrics alone" → "Therefore, by"
- [ ] l.121 "the more likely that the interferer content" → "the more likely it is that"
- [ ] l.55 "Table~\ref" → "\autoref" (old)
- [ ] l.128 "getting 58 of the 109 clips silenced as compared against" → "silencing 58 of the 109 clips, compared with WeSep's 18" (old)
- [ ] l.187 "can be seen by the target words missed metric" → "in the target-words-missed metric" (old)
- [ ] (opt) l.20 "interference from other speakers and finally from artefacts" → "and, finally, artefacts"; l.5 "In short, the signal" → "Firstly"; l.55 "and it does not explain why" → "they do not"; l.121 "and not between the errors themselves" → ", not of a trade-off between the errors themselves"; l.128 "from the target and the real background noise" → "from the target in the dataset's real background noise"; l.92 put the units in parentheses; l.187 "rate of fabrication" → "the rate", "an expected result from the simulated dataset" → "as expected from the simulated results"; l.178/180 capitalise row labels
- [ ] (opt, old) l.75 "This came at a trade-off" → "This comes at the cost of more invented words"; l.31 caption fragment "The signal decomposition and DNSMOS predicted opinion scores"; l.55 "clear lowest LCF-WER" → "clearly the lowest"; l.75 "has both reduced the share" → "has reduced both"; l.119 "By weighting by a different error"; l.121 "masking architectures" → "architecture"; l.136 "which is indicative that" → "which indicates"; l.140 "two-voice" → "two-speaker"; l.181 "invented /trial" → "invented per trial"; l.199 "baseline of the REAL-TSE model" → "the REAL-TSE baseline"

## figures/
- [ ] (opt) training_curves.tex l.10 "target-present loss which are attributed" → ", which"; "The solid vertical line marks the chosen epochs" → "lines mark"; "\autoref{eq:total}" → "\eqref" (old)
- [ ] (opt) pipeline.tex l.90 "The output passes a speech gate" → "passes through" (old)

## Own full read (second pass, same day): new or still open
- [x] conclusion.tex l.6 "compared with the baseline will inventing" → "while inventing" (typo introduced when the fix was applied)
- [ ] (opt) conclusion.tex l.6 "without increasing the number of invented words": true for count per trial (2.24 → 2.26), but FR@2 rose from 41.13 to 47.74 %. Consider adding "though more trials contain two or more".
- [x] results.tex l.31 caption "248" → "249" (comment l.23: this figure keeps 000372). l.71 now has no number: fine.
- [ ] setup.tex l.17 "ties broken by the training WER" → "the Whisper WER" ("training WER" reads as WER on the training set); l.23 "tie" with different numbers is still open.
- [ ] Whisper model mismatch: appendix tab:pinned says the in-loop transcriber is `small.en`, but setup l.11/l.17 point to §offline_asr, which only describes `large-v3-turbo`. State in §offline_asr that training-time WER and the shortlist use `small.en`. Also rename "Baseline transcriber" → "Offline transcriber" ("baseline" is a model name in this report).
- [ ] data.tex l.29 says SIR is drawn from −10 to 10 dB, but appendix l.5 says eval_public/eval_private (the test set) use [−5, 15] dB. Add a clause to data.tex.
- [ ] conclusion.tex l.9 "The extension is 7.2M parameters" → "7.28\,M" (logged n_parameters 7,281,168 in experiments/results/2026-09-23-train-sir0-cuecontext/meta.yaml; the baseline is 7,189,644 = 7.19 M)
- [x] setup.tex l.42 "whether the model hallucinates" contradicts metrics.tex l.52 (an invented word is not a hallucination) → "whether the model invents words"
- [ ] (opt) extension_architecture.tex l.211 "an unbiased estimate of the expectation as found in \cite{kingma2014autoencoding}" → ", which gives an unbiased estimate of the expectation \cite{…}"
- [ ] (opt) baseline_architecture.tex l.121 "\SI{-10}{dB} means the interfering speech was suppressed" → "the mixture was suppressed" (absent crops can be noise only)
- [ ] (check) litreview.tex l.34 attributes positional bias to Manakul et al.; l.32 attributes it to Zheng et al. Confirm Manakul et al. report it too.
- Done: "transciption" fixed; results l.75 swap done.
- Still open: figures/baseline_architecture.tex never \input.

## Third pass (same day): new, all optional
- [ ] (opt) abstract.tex l.2 "words that neither speaker said that the live model invented or mis-transcribed" → "words said by neither speaker, which the live model invented or misheard" (two "that"s)
- [ ] (opt) litreview.tex l.8 "benefit from the ability for more robust speech recognition" → "benefit from more robust speech recognition"
- [ ] (opt) litreview.tex l.14 "either a raw waveform or spectrogram" → "or a spectrogram"
- [ ] (opt) litreview.tex l.18 "still do so in a real-time budget" → "within a real-time budget"

## Contradiction pass (fresh read + independent cold reader, verified)
- [ ] conclusion l.6 "without increasing the number of invented words" vs results l.5 "cutting leaked words comes with more invented words" and l.75 FR@2 41.13 → 47.74 %
- [ ] setup l.11/l.17 Whisper = §offline_asr (large-v3-turbo) vs appendix tab:pinned in-loop `small.en`
- [ ] setup l.23 "tie (39.59 against 39.23)": not equal, and the lower-error epoch (27) was passed over
- [ ] data l.29 SIR −10 to 10 dB (and the argument for centring on 0 dB) vs appendix l.5 test splits [−5, 15] dB, no regimes
- [ ] results l.5 "The hypothesis, tested in" vs l.121 "hypothesised"
- [ ] AMI: results l.199 "improvement holds on … real-world data" and abstract "same conclusions" vs tab:ami_results: extension misses 45.25 % of target words (baseline 27.33) and silences 110/300 target-present clips (baseline 58); l.187 cites only WeSep's 27.71
- [ ] conclusion l.9 "7.2M" vs logged 7,281,168
- [ ] setup l.28 WeSep "cannot be streamed" vs results l.143 "mean delay 348.32 ms" and abstract "half of WeSep's delay"
- [ ] extension l.3 "three modifications" incl. gate; setup l.21 gate trained with the extension; setup l.23 removed at evaluation; abstract/conclusion credit two changes
- [ ] metrics l.76 "unique speakers are chosen" (all intervals) vs tab:tradeoff source: paired bootstrap over trials
- [ ] baseline l.110 "32 ms framing" vs results l.152 "40 ms STFT lookahead" (= 32 ms window + 8 ms hop; say so)
- [ ] setup l.23 gate prior "matches … on validation" vs "had not learnt anything … that generalises"
- [ ] (check) litreview l.34 positional bias "found by Manakul et al." vs l.32 Zheng et al.
- [ ] (heads-up) litreview l.16 REAL-TSE 100 ms algorithmic latency vs own 80 + 40 = 120 ms built-in delay
- [ ] (minor) results l.53 / abstract "interfering speaker's energy" but SIR interference = other speaker + noise (metrics l.60)
- [ ] (minor) extension l.49 "(which is the one used in this work)" → "(the one used by the extension)"; setup l.28 says WeSep uses contextual
- [ ] (minor) results l.53 "On P.808 alone" vs l.55 "P.808 and BAK"
- Rejected: results l.119 "three of the four cases" is correct (other error rises beyond noise in exactly 3 of 4 rows).
