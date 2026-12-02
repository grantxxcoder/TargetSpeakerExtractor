# Speaker notes — 17 minutes

Numbered by PDF page. The same text is in slides.tex as \note{} and shows in slides-notes.pdf.

**Pacing rule:** pause after every takeaway box. Let the number land before explaining it.

---

**1. Title — 0:25 [0:25]**

Good morning. Today I will be presenting Real Time target speaker extraction in the context of live speech to speech models. My supervisors are from Smart Operator.

**2. Divider: Why this research is needed — 0:05**

**3. Problem statement — 1:20 [2:05]**

People are remarkably good at following one voice in a noisy room. Cherry named this the cocktail party problem in 1953.

Target speaker extraction gives machines the same skill.

You give a model a short snippet of someone's voice to learn ……., TO BE ABLE TO extract that voice from a different piece of audio.

Currently in the literature, the TSE domain has primarily focused on doing extraction for the benefit of human listeners, and not for anything else.
But the world is changing to use things like voice assistants to become the listeners.

And so there is a gap as we no longer are optimising extraction so that it sounds good to a human, but rather to a machine learning model.

**4. Three research questions — 0:55 [3:00]**

I worked under four constraints: causal, real time, one microphone, and at most two speakers.

RQ1 - this directly addresses the gap, do the conventional metrics still hold when the listener is not human?
RQ2 - when considering the errors specific to interfering speech, what do we discover about the architecture?
RQ3 - Architecturally, can we make improvements to a model meant for a human listener work better for a voice assistant?

**5. Divider: Data and Modelling — 0:05**

**6. Building the data ourselves — 0:55 [4:00]**

1. I built the data myself => following an online challenge named The Real TSE challenge,   winning contestants converged to same recipe. RECIPE.
3. Num trials, specifically also test on real data to see if conclusions hold.

**7. Model 1: baseline — 1:10 [6:00]**

1. The first model is my own causal build of the REAL-TSE baseline, a BAND SEPARATED RECURRENT NEURAL NETWORK.
2. I did not do anything novel so I will just briefly explain the most important parts so that the extension makes sense.

Follow the mixture from left to right.

An STFT turns mixture into a spectrogram, which has two axes, a time and frequency domain for the audio. This spectrogram is split into 32 non overlapping frequency bands and each is modelled independently.

Six blocks  then process them. One LSTM runs along time, looking only backward. A second runs across frequency bidrectionally.

A neural head then outputs a mask and a residual per band, as in each band trains its own small neural network to learn how to mask itself. The mask is applied to the original mixture. With inspiration from ResNET, the residual puts back sound the other talker drowned out.

Once the mask is in place   =>    produce an estimated spectrogram  S HAT,   and transform back into audio.

NB!! Look at the Time Frequency Map.

We take the enrollment audio, apply the same STFT and isolate every frame. Then for each mixture frame, it compares the shape of the spectrum, not  its loudness, against every frame of the enrollment.

We then take the closest sample frames and blend them into a template which is mu_t. T.
We name the “cue” as that exact template, and we scale by how much of the mixture frame lines up with it.
That scale is loudness of the mixture frame, denoted by the |X|, multiplied by cosine similarity as a scalar.
The scale is then injected into the network as a scalar value.

**8. Model 2: extension — 1:30**

The extension keeps the same backbone. The idea is to tell the network more about the voice, in three ways.

First, the baseline cue is a single number per frame, loudness times similarity, so a loud stranger and a quiet match look the same. I pass the two parts separately.

Second, I add a frozen speaker fingerprint, ECAPA. It runs once per voice sample, never while streaming, so it adds no delay.

Third, a presence gate, which asks whether the target is talking in this frame. The diagram has two states: target present and target absent. The arrows are the chances of staying or switching on each frame, so if someone is talking now, they're probably still talking 8 ms later.

The gate reads the network's band states and outputs pi-t, the chance that the target is present. The output frame is then multiplied by the gate.

The objective has three parts: do the extraction well on the gated output, stay close to the Markov chain so the gate doesn't flicker, and match the true present-or-absent labels.

To be honest about it, the gate memorised the training speakers, so the results you'll see are from the extension without it.

**9. Divider: Training and the objective — 0:05**

**10. Objective — 1:00 [9:55]**

The objective function is inspired by the winning solution of the REAL TSE challenge, CARTSE. I adapted and added slightly to it.
The objective is made up of 4 main terms.
L_ present : Target present term. Looking at the formula all its really doing is estimating how much of the estimated target resembles the CLEAN audio. We want this as high as possible.
L_ Multi Resolution: When masking it introduces artefacts, so this term encourages the reconstruction of the audio to be as similar to the original audio over as many time frames as possible to be SMOOTH.
L_ level gain: We dont want to penalise models for being quiet but containing the target speech, but the speech still needs to be discernable, this term helps the model output the audio at an acceptable volume.
L target absent: Any audio that is not the clean target should be penalised.

I then weight the terms so that they are all comparable, and average over the samples for their target presence condition.

**11. Training and picking the model — 0:45 [10:40]**

The biggest takeaway from the training procedure is the remembrance that the lowest loss even for validation does not equate to the best extractor for Gemini.

Therefore, to account for this, I ran an OFFLINE transcriber model called Whisper over the estimated training clips to create a shortlist of model candidates that performed well on the offline listener. Then when training concluded, I ran each of these checkpoints through Gemini using the validation set, and then chose the model with the lowest validation WER from Gemini as the model to use, and ties were broken using the offline listener.

Another thing to note was that for the target presence gate training procedure as seen in the bottom graphs, the model was able to learn the prior, but actually being able to classify whether the target was present or not did not improve over time, and hence I chose to turn off the gate unfortunately.

**12. Divider: Results — 0:05**

**13. Overall word error — 0:45 [12:25]**

**WESEP**

First consider the overall word error rate. All 3 sets result in the same ordering

-> no processing, then the baseline, the extension, and WeSep.

The extension beats the baseline but falls short of WeSep. I expected that, because WeSep is a much larger model that analyses the entire clip instead of one frame at a time.

A positive note is that we can draw the same ordering on for the real data as the simulated data, although the overall performance seems to be slightly worse. Howeve ALL systems performed worse on the real data, even the perfect target alone, and a likely reason comes from the messy reference signal coming from a headset that can still pick up background chatter and noise.

**14. RQ1 — 1:00 [13:25]**

The answer to the first question is no: the conventional metrics do not hold when the listener is no longer human but rather a model.

For the 3 signal domain metrics from left to right:
For signal to distortion, the baseline and the extension performed roughly the same, yet we know that the extension did much better on the WER.
For signal to interference, the extension actually ended up REMOVING MORE all types of interfering audio, yet did not outperform WeSep.
For the signal to artefacts, the baseline beats WeSep, having fewer artefacts, and yet again baseline as a worse WER.

For the perceptual metrics a similar analysis can be done when looking at the bar charts.

If ANY metric had the bar chart in a perfect strictly ascending order, then it would qualify as representing extractors ability with reference to Gemini.

Sounding better to people is not the same as being understood by a model.

**15. RQ2: leaks down, invented up — 1:00 [14:25]**

For the RQ2, a positive finding exists - The extension architecture leaks significantly less of the interfering speakers words as compared to the baseline, and is getting close to WeSep. However, the extension ended up having the worst amount of fabrication, causing Gemini to hallucinate the most.

This led me to a hypothesis: It may seem that the two types of errors play off of each other such that one impacts the other, however I do not think this is the case. My hypothesis comes from the nature of the masking architecture and that the errors are a result of that rather than each other.

One must first consider that a frame can contain both target and interferer. Therefore, since there is overlap between the two, by removing more of the interference, it results in removing from the target, leaving gaps in the target audio and hence the introduction of more artefacts which leads to more hallucination.

Conversely, by trying to keep more of the target, you include more of the interfering audio, causing more leakage of words despite having less hallucinations.

**16. Divider: What I would do with more time — 0:05**

**17. Next steps — 0:45 [16:45]**

First, a loss closer to how Gemini listens the proxy loss has many flaws and leaves the training procedure quite inefficient.

Second, for the presence gate, to include the interfering speaker as another state.

Finally, to optimise for the listeners ability to understand the instruction by allowing the model to guess on words it does not know if it heard entirely correctly, but in the context of the sentence and other surrounding words can fill the correct word in.

**18. Thank you — 0:15 [17:00]**

Thank you. I'm happy to take questions.

**Likely questions**
Why not just use text? A text path costs a full ASR decode inside the delay budget. It also removes the question, because there are no audio artefacts left to mishear.
Does this generalise to other live models? I don't claim that. It's optimised for Gemini, on two-speaker mixtures.
Speech gate vs presence gate? The speech gate, Silero VAD, sits in the evaluation pipeline and drops clips with no speech. The presence gate was part of the model, and I dropped it.
Why did the gate fail? Its label loss kept falling in training but not on validation, so it memorised when the training speakers talked. It needs to be trained on the two-speaker case specifically.
How do gradients reach the gate through a 0/1 sample? I use a soft binary Concrete draw, the reparameterisation trick, with the temperature annealed from 1 to 0.5.

---

## Old notes with no slide (not in the PDF)

**Pipeline**

Reading left to right: the mixture and the voice sample go into the extractor. A speech gate drops clips with no speech, and Gemini writes down what it hears.

That transcript is scored against *both* speakers' scripts. That's how I tell leaked words apart from invented ones. The bottom path computes the conventional scores, which I need for the first question.

Gemini is a closed API, so I can't train through it. The model learns from a proxy loss, and Gemini picks the checkpoint and grades the output.

**RQ2: one person talking**

When the target is alone, every extractor makes things worse. There's nobody to remove, so it can only add artefacts.

When the other talker is alone, the right answer is silence. The extension fully silenced 58 of 109 clips; WeSep only 18. Training on target-absent trials pays off.
