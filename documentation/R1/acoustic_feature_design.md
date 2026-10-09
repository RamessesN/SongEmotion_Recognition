# Research Hypotheses and Traditional Feature Design (Liankun Chen · R1)

**Project:** Song emotion recognition based on Matadata and specturm graph
**Dataset:** MERGE Audio Complete (3,554 30-second audio clips)
**Paper** Louro et al., *MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition*, arXiv:2407.06060v3
**Writer** Liangkun, Chen

---

## 1.Pure audio baseline (methods and results comparison)

Paper(IV-V) makes 2 baselines for audio: **Feature engineer + Classic Machine Learning(CML)** and **Deep Learning(DL)**
The table followed will show the method and result and then gives out the implementation differences compared to our project.

### 1.1 Paper

| Dimension | CML | DL |
|---|---|---|
| Input representation | handcrafted features | wav2vec2 large  |
| Specific features | melody, harmony, rhythm, dynamics, expressivity, texture, form (Details see reference[7] in the paper) | 25 layers × 1024 dimensions, average over time steps → 1024×25 matrix → Conv1D + flatten → 1024-dimensional vector |
| Feature selection | ReliefF | none |
| Classifier | SVM, RBF kernel; Bayesian search is used for hyper param | 2 layers dense (1024→…→4), optimized: Optuna Bayesian ∈ {SGD, Adam, Adamax}, lr ∈ [1e-5, 1e-2], batch ∈ [32, 256]) |
| Regression | SVR (RBF kernel) Bayesian  | Same network A/V |
| Early stopping | — | 15 epoch |
| Implementation | scikit-learn (SVM + Bayesian search); ReliefF in R | Optuna |

Try other method (KNN, Random Forest), but **SVM shows the best**.

### 1.2 Evaluation

- **10x10-fold Cross Validation**, **TVT split (70-15-15 and 40-30-30)**.
- Optimize the hyper param by Bayesian search method; The paper did a statistical significance test on the classification results (p < 0.05).
- Suggestion: **Use TVT spilt** to ensure the results are reproducible. -- This is agree in our project.


### 1.3 Result (MERGE Audio Complete)

**Table III (Page 14, Audio Best Results):**

| Dataset | Method | CV F1 | TVT 70-15-15 F1 | TVT 40-30-30 F1 |
|---|---|---:|---:|---:|
| 4QAED ( | HF + SVM (CML) | 71.71% ± 4.50 | — | — |
| **MERGE Audio Complete** | **HF + SVM (CML)** | **71.01% ± 2.31** | **70.12%** | 66.38% |
| MERGE Audio Complete | AE + DNN (DL) | 67.88% ± 3.04 | 68.90% | 64.69% |

**A/V Regression (TVT 70-15-15, Table III):**

| Dataset | Method | Rg F1 | R² (A / V) | RMSE (A / V) |
|---|---|---:|---|---|
| MERGE Audio Complete | HF + SVM | 70.18% | 0.479 / 0.364 | 0.281 / 0.375 |
| MERGE Audio Complete | AE + DNN | 66.71% | 0.475 / 0.314 | 0.241 / 0.390 |

**Other Dataset (Table III):**

| Dataset | Method | CV F1 | TVT 70-15-15 F1 | TVT 40-30-30 F1 |
|---|---|---:|---:|---:|
| MERGE Audio Balanced | HF + SVM (CML) | 70.91% ± 2.32 | 68.52% | 68.20% |
| MERGE Audio Balanced | AE + DNN (DL) | 67.12% ± 2.26 | 66.75% | 67.79% |
| MERGE Bimodal Complete | HF + SVM (CML) | 71.03% ± 2.62 | 67.61% | 69.22% |
| MERGE Bimodal Complete | AE + DNN (DL) | 70.57% ± 3.18 | 70.84% | 67.97% |
| MERGE Bimodal Balanced | HF + SVM (CML) | 71.02% ± 2.79 | 66.13% | 67.70% |
| MERGE Bimodal Balanced | AE + DNN (DL) | 65.38% ± 4.81 | 66.81% | 68.84% |

**Conclusion (V-A):**


1. **Handdraft feature + SVM is better than wav2vec2 embed + DNN**(In most config) on audio. There remain improvement space for embed method.

2. **TVT is a little lower than CV**(For example, 71.03% vs 70.84%), this shows the official split is stable and good for benchmarking; 70-15-15 is better than 40-30-30 (bigger training set). 
3. **A/V regression is about 2–3% lower than classification**; valence is harder to predict than arousal (R² 0.255–0.379 vs 0.475–0.538).
4. **The obvious impact of class imbalance**: The results for the Complete and Balanced datasets are similar.


**Table IV (Page 14) — A udio Confusion Matrix(MERGE BC + TVT 70-15-15, DL)**

| actual \ predict | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| Q1 | 76.3% | 5.0% | 5.0% | 13.8% |
| Q2 | 7.0% | **93.0%** | 0.0% | 0.0% |
| Q3 | 6.9% | 0.0% | **55.5%** | 37.6% |
| Q4 | 9.8% | 2.0% | 33.3% | **54.9%** |

Q2 is the best (93.0%), followed by Q1; **Q3 and Q4 are heavily confused with each other** (37.6% of Q3 was judged as Q4, and 33.3% of Q4 was judged as Q3). The paper explains this as: **it's hard to tell the valence of low arousal areas using only acoustic information**, which matches what was observed in reference [7]. → This directly supports the testable hypothesis H2 in Section 3.

### 1.4 Difference 

| Compare | MERGE  | This project(R1–R3) | Influence |
|---|---|---|---|
| Feature | Dedicated acoustic features covering 8 music dimensions (**about 1,700 mentioned in the paper**), defined in [7] | A more compact **librosa** feature set: MFCC, chroma, RMS, ZCR, spectral centroid/bandwidth/contrast/rolloff, tempo (mean/std aggregation) | **We don't reproduce the result of the paper**. It's for reference only |
| Feature choose | ReliefF (CORElearn R ) | Compared by Kaiyuan Zhang between 'no filtering / low variance / mutual information', evaluated with a small Logistic Regression using CV within the train set | Different selection algorithms that can't just compare absolute values directly |
| Classifier | SVM(RBF)| At least 4 traditional classifiers (Decision Tree / Gaussian NB / Logistic Regression / RBF SVM) are used for the 'practical application discussion' of R3. | There are more classifiers, but they all need a unified evaluation protocol. |
| DeepLearning | wav2vec2 + dense |  **2D CNN**(Yiheng Wang), no pretrain/self-supervised | The structure is completely different, so DL comparison doesn’t count as replication |
| Output | Four-quadrant classification **+** continuous A/V regression | **Only do four-quadrant discrete classification** |  R²/RMSE is not suitable |
| Evaluaiton | 10×10-fold CV +  TVT | **TVT 70-15-15** (validation parameter tuning, freezing then using test), main metric Macro-F1 | One last evaluaiton on test |
|  Standardization | The paper doesn't fully disclose the standardization details | Loader (mono, 16 kHz, 30 s) + Clearly recorded normalization strategy |   |

---

## 2. Meaning, units, and intended function of traditional acoustic features

**What each feature group describes** and their **expected direction of effect** on the valence–arousal plane.
The specific calculation parameters (`n_fft`, `hop_length`, `n_mfcc`, etc.) are fixed in the feature dictionary of R2; the parameters in the table below are **librosa's default values**, just as a starting point, **not the final configuration**.

### 2.1 Overall

| Feature group | Music/Physic Feature | units | Expectations with arousal | Expectations with valence | Main risks |
|---|---|---|---|---|---|
| MFCC | Short-time spectral envelope → Timbre / Instrument texture | Dimensionless coefficients (`c0` approximates total energy) | Medium (`c0`/`c1` related to energy) | Weak (indirect through timbre) | Sensitive to recording and mastering differences; coefficients highly correlated |
| chroma | 12 pitch-class energies → Harmony / Tonality | Normalized energy (0–1 when `norm=inf`) | Weak | **Medium to strong** (Major ↔ positive, Minor ↔ negative) | Percussion and heavy compression can make pitch-class energies "blur" together |
| RMS energy | Short-time loudness / Dynamic intensity | Linear amplitude (float audio 0–1) | **Strong** | Weak | Confused with mastering loudness; **feature fails after normalization** |
| ZCR | Zero-crossing rate → Noisiness / Percussiveness | Zero-cross rate per sample (dimensionless) | Medium | Weak | Easily affected by background noise; insensitive to low-frequency content |
| spectral centroid | Spectral "center of mass" → Brightness | Hz | **Strong** | Medium | Affected by high-frequency hiss / encoding artifacts |
| spectral bandwidth | Spread of spectrum around centroid | Hz (`p=2`) | Medium | Weak | Highly collinear with centroid (redundant) |
| spectral contrast | Peak-to-valley differences in sub-bands → Harmonic vs Percussive/Noise | dB (`norm=1`) | Medium | Medium (Consonant/Dissonant) | High dimensionality; sensitive to reverb |
| spectral rolloff | Frequency at which cumulative energy reaches 85% | Hz | Medium to strong | Weak | Collinear with centroid; limited by 16 kHz upper bound |
| tempo | Dominant beat rate | BPM | **Strong** | Weak | **Octave/half-octave errors**; unstable estimation for 30 s clips |
| (optional) tonnetz | Tonal network → Harmonic relationships | Dimensionless | Weak | Medium | Depends on the quality of key estimation |

> Expectation is a predict not a conclusion.

### 2.2 MFCC (Mel-frequency cepstral coefficients)

- **What:** The set of coefficients obtained by applying DCT to the log-Mel spectrogram describes the **short-term spectral envelope**, which means the timbre, instrumentation, and sound quality. It's a compact, compressed representation of the 'spectral shape,' not pitch or rhythm.
- **Units and Param:** Dimensionless (coefficients). `c0` roughly reflects the total energy of the frame (related to loudness), while higher-order coefficients capture finer spectral shape fluctuations. Typical settings: `n_mfcc=13` (or 20), `n_mels=128`, `n_fft=1024–2048`, `hop_length=512`, 25 ms window.
- **Relation to Emotions:** Timbre and arrangement (acoustic/electric, instrumentation density) have a moderate correlation with arousal, but only an indirect effect on valence. So, MFCCs aren't expected to be the main source for distinguishing valence.
- **Limitation:** Sensitive to recording conditions, mastering, bit depth/bitrate differences (the coefficient changes for different versions of the same song); the coefficients are highly correlated.

### 2.3 Chroma (chroma STFT / CQT)

- **What:** Fold the energy into **12 pitch class**. It describes the harmonic content and tonality (which scale degrees are dominant), and it has nothing to do with octaves.

- **Units and parameters:** Normalized energy (`chroma_stft` defaults to `n_chroma=12`); computing it with CQT (`bins_per_octave=12`) gives better frequency resolution for music, but costs more.
- **Relation to emotion:** This is the **only family in our feature set that points directly at valence** — major/consonant harmony usually corresponds to positive valence, minor/dissonant to negative. It is the main source of the assumption "why purely acoustic information can still predict valence", and it is the core of H2.
- **Limitations:** For tracks with dense percussion or heavy dynamic compression, the pitch-class energies get "smoothed out"; A minor and C major share the same set of pitch classes (relative major/minor ambiguity); and the **temporal evolution** of the chord progression is essentially lost after mean/std aggregation.

### 2.4 RMS energy

- **What:** The root mean square of the per-frame sample values — a direct measure of **loudness / dynamic intensity**.
- **Units and parameters:** Linear amplitude, roughly 0–1 for float audio; `frame_length=2048`, `hop_length=512`.
- **Relation to emotion:** Expected to be **one of the strongest arousal-correlated features** (loud ↔ intense), with a weak relationship to valence.
- **Limitations and a key convention:** ⚠️ If the audio has been **RMS/peak normalized**, the loudness information has been removed and the RMS feature becomes invalid or degraded. It **must therefore be recorded explicitly whether RMS was extracted before or after normalization** — this is the same requirement as C's acceptance criterion "the RMS feature used to analyse loudness must state which normalization it was extracted before", and it has to be written into the feature dictionary once R2 has aligned with C. In addition, the mastering loudness war makes RMS partly reflect the production era rather than the emotion, a confounding factor that must be acknowledged in the limitations.

### 2.5 ZCR (zero-crossing rate)

- **What:** The number of times the waveform crosses zero per frame — it reflects how "jittery" the signal is in the time domain, and is related to high-frequency content and to noisiness/percussiveness.
- **Units and parameters:** Zero-crossings per sample (dimensionless); `frame_length=2048`, `hop_length=512`.
- **Relation to emotion:** Rising noisiness/percussiveness usually comes with rising arousal (e.g. rock, electronic, intense passages); the expectation for valence is very weak.
- **Limitations:** Very sensitive to background noise (hiss, audience noise, codec noise); a purely low-frequency signal (bass-led) has a very low ZCR and can easily be misread as "calm".

### 2.6 The spectral trio: spectral centroid / bandwidth / rolloff

- **spectral centroid (Hz)**: The first moment of the spectrum, i.e. its "centre of mass", which corresponds perceptually to **brightness**. Expected to correlate strongly with arousal and moderately with valence; the limitation is that it is easily pushed up by high-frequency noise or codec artifacts.
- **spectral bandwidth (Hz, `p=2`)**: The weighted standard deviation of the spectrum around the centroid, i.e. **how spread out the spectrum is**. Wide (cymbals, noise, distortion) ↔ high arousal; narrow (pure tones, solo voice) ↔ low arousal. **Highly collinear with centroid** — the pair most likely to be flagged as redundant in the heatmap.
- **spectral rolloff (Hz, default `roll_percent=0.85`)**: The frequency at which cumulative energy reaches 85%, a measure of the share of high-frequency energy. High rolloff ↔ bright, noisy, intense.
- **Shared key limitation (this project's sample-rate constraint):** C's loader standardizes on **16 kHz**, so the Nyquist limit is only **8 kHz**, and low-bitrate MP3s are themselves low-pass filtered in the high band. The **upper range of centroid / rolloff is therefore constrained by both hardware and codec**, and tracks from different sources carry high-frequency differences unrelated to emotion. This must go into the feature dictionary's limitations, to avoid mistaking codec artifacts for emotion features.

### 2.7 Spectral contrast

- **What:** The spectrum is divided into octave sub-bands, and the **difference between peak and valley** within each sub-band is computed, distinguishing **harmonic content (clear peaks)** from **percussive/noisy content (flat spectrum)**.
- **Units and parameters:** dB (`norm=1`) or amplitude; `n_bands=6`, `fmin=200`, giving an output dimension of **7** (`n_bands+1`).
- **Relation to emotion:** Music with clear harmonics and consonant intervals usually correlates with major/positive, so this is **one of the few families besides chroma that may contribute to valence**; at the same time, strong peaks also rise with arousal.
- **Limitations:** Fairly high dimensionality (7 sub-bands × aggregation statistics), and sensitive to reverb and mixing style.

### 2.8 Tempo

- **What:** The **dominant beat rate** (beats per minute) estimated by autocorrelation of the onset strength / beat tracking — the only rhythmic feature in our feature set.
- **Units and parameters:** BPM (a scalar, one per song). ⚠️ librosa's tempo interface has changed between versions (`librosa.beat.tempo` has moved to `librosa.feature.rhythm.tempo`), and parameters such as `start_bpm`/`prior`/`normalize` change the output scale — **the librosa version and all parameters must be recorded in the feature dictionary**, otherwise absolute BPM values are not comparable (echoing the library-version warning in Section 1.4).
- **Relation to emotion:** Expected to be a **strong predictor of arousal** (fast ↔ energetic), with a weak expectation for valence.
- **Limitations:** ① **Octave error** (double/half tempo) is a classic problem in rhythm estimation and can confuse 70 BPM with 140 BPM; ② tempo estimation is unstable for 30-second clips (especially intro/fade sections); ③ quiet tracks, or ones with no clear beat, may yield degenerate values (such as 0 or a prior value). → R2 needs to check the anomalous distribution of tempo rather than silently accepting it.

### 2.9 (Optional) Tonnetz

- **What:** A representation of harmonic relationships based on key estimation, characterizing the functional relationships between pitch classes (circles of fifths and thirds).
- **Relation to emotion:** Similar to chroma, it mainly points in the harmony/valence direction.
- **Limitations:** Depends on the quality of key estimation, and is unreliable on atonal or heavily percussive tracks. **Listed as optional**, to be included only if time allows and it genuinely helps on validation.

### 2.10 Aggregation and dimensionality estimate

- **Frame-level features** (MFCC, chroma, RMS, ZCR, centroid, bandwidth, contrast, rolloff) are first aggregated along the time axis into one fixed-length vector per song: the plan is to use **mean + std for MFCC and chroma** (plan v1.1 §7.1); whether the remaining features also get std has to be settled and recorded in R2.
- **Song-level features** (tempo) are scalars to begin with and do not take part in temporal aggregation.
- **Dimensionality estimate:** MFCC 13×2=26, chroma 12×2=24, RMS 2, ZCR 2, centroid 2, bandwidth 2, contrast 7 (or 14), rolloff 2, tempo 1 → **about 60–80 dimensions**. The final dimensionality is settled in the R2 feature dictionary and handed to B for feature selection.
- **Known trade-off (must go into the limitations):** mean/std aggregation **discards temporal evolution information** (chorus vs verse, emotional turning points), which is the inherent disadvantage of purely tabular features relative to spectrogram CNNs; it also makes every feature other than tempo completely insensitive to "structure".

### 2.11 Why valence is expected to be harder (the explanation for H2)

Among purely acoustic features, **the evidence pointing to arousal far outweighs the evidence pointing to valence**: loudness (RMS), brightness (centroid/rolloff) and tempo all have clear psychological grounding, whereas valence shows up only indirectly through the tonal cues of chroma/contrast.
This explains the paper's observation (Section 1.3) at the **feature level**: in the low-arousal region (Q3/Q4) valence is the hardest to discriminate, because there both loudness and tempo are low and only unstable tonal cues remain. → This reasoning forms the theoretical basis of hypothesis H2.

---

## 3. Hypothesis

Every hypothesis gives **Falsifiable expectations**, **Experiment and Figure for verify** and **Demostration**.

| Number | Hypothesis | Verify | Evidence | Demostraion |
|---|---|---|---|---|
| **H1** | Traditional acoustic features perform significantly better than the random baseline in Q1–Q4 classification (Macro-F1 ≫ 25%), but the performance across the four categories is uneven. |  Macro-F1 + Category-wise indicators; Distribution charts for each category's features | The paper's CML reaches 71.01% CV on MERGE AC | If it is close to random, the features or the label mapping have a problem; we should go back and check A's manifest and C's preprocessing rather than keep tuning the model |
| **H2** | **Q3 and Q4 are the hardest to distinguish** (the low-arousal region lacks reliable acoustic cues for valence), **Q2 is the easiest**, and the errors consist mainly of two-way Q3↔Q4 confusion | R3 confusion matrix (mandatory); R2 inter-class overlap analysis and PCA (E) | Paper Table IV: Q3↔Q4 mutual confusion 33–38%, Q2 reaches 93%; the mechanism explanation in Section 2.11 | If the confusion is concentrated in other quadrant pairs, the cues come from different feature families, and the feature interpretation and limitations need to be redone |
| **H3** | Arousal-related features (RMS, tempo, spectral centroid/rolloff) have higher discriminative power / importance than valence-related features (chroma, contrast) | R2 correlation heatmap + feature importance ranking; R3 per-class metrics | In the paper's regression, arousal R² (0.48–0.54) is far higher than valence (0.26–0.38) | If chroma/contrast turn out to be the strongest instead, then valence in this dataset can be captured well by harmonic information, and the preprocessing of the harmonic features needs to be re-evaluated (e.g. CQT vs STFT) |
| **H4** | A compact librosa feature set + traditional classifiers will **not necessarily** reach the paper's ~70–71%; **the direction and magnitude of the gap are themselves part of the conclusion** | Compare the R3 results table against the paper's Table III, and explain the sources of difference in the report (number of features, ReliefF vs our selection, library versions) | The paper uses about 1,700 dedicated features + ReliefF; the paper itself also dropped from 76.4% to 71.71% because of library updates (footnote 21) | If it is higher instead, we need to check whether leakage occurred (e.g. tuning on test, fitting standardization on the full dataset) rather than treating it as good news |
| **H5** | The direction of the difference between the spectrogram CNN and traditional features + traditional models **is not fixed** — we do not presuppose that the CNN is better | Compare R4 and R3 under the same manifest / split / evaluation protocol | In the paper, audio DL (68.90%) was not better than CML (70.12%) | Either direction is a valid conclusion; the key is comparing error patterns (e.g. whether the CNN also confuses Q3/Q4, corresponding to RQ2) |
| **H6** (secondary) | The feature set contains group-wise redundancy (centroid↔bandwidth↔rolloff, and among the MFCC coefficients), and removing it costs almost no Macro-F1 | R2 correlation heatmap; R3 compares the validation Macro-F1 of "all features vs filtered features" | The collinearity discussion in Section 2.6 | If performance clearly degrades after removal, these features each carry independent information, and the selection strategy needs to be more conservative (affecting B's selection results) |

**Two design constraints (to be written into the conclusion framing):**

1. Verification of hypotheses H1–H6 **does not use the test results** — feature selection, parameters, and the k value are all decided inside train/fold.
2. H5 is a **symmetric hypothesis**: this project does not assume the CNN must win, nor that the traditional method must win.

---

## 4. API

- **Input**: Use **audio loader**(Yuwei Zhao).
- **Manifest**: All features align with manifest(Guandu ZHao) by **Song ID**
- **Output**:The feature table of each song `audio_features`(Including feature dictionary: field name, definition, unit, calculation parameters, library version).
- **Downstream**: Kaiyuan Zhang(Feature selection), Yiheng, Wang (PCA
- **Data security**: `label`, `split`, `song_id` exclude from input
- Raw dataset.
---

## 5. Deliverable (Liangkun Chen · R1)

Deliverable:

- [x] `documentation/R1/acoustic_feature_design.md`
- [ ] feature moudle (`scripts/audio_features.py`)
- [ ] `audio_features` table + feature dict
- [ ] Distribution map of acoustic features, correlation heatmap, and analysis explanation

R1:

- [x] Organize the methods and results of the MERGE paper's pure audio baseline, and note the differences from the implementation in this project.
- [x] Explain what MFCC, chroma, RMS, tempo, and spectral features each describe (Section 2, including units, parameters, and limitations)
- [x] Come up with testable hypotheses and explain which experiments will be used to verify them; don’t assume CNN is always better (Section 3, H1–H6)

**R1 Phase Pending Items (to be handled in R2/R3, won’t affect this R1 delivery):**

- Confirm the audio loader interface with **YuWei Zhao** (including RMS normalization timing) and then finalize the parameters in the feature dictionary;
- Confirm the feature selection interface with **Kaiyuan Zhang** (feature table column names and alignment keys);
- Confirm the correlation heatmap and PCA chart specifications with **Yiheng Wang** (unified colors, axes, category colors only for display).

## 6. Reference

- Louro, P. L., Redinho H., Ribeiro T., Santos R., Malheiro R., Panda R. & Paiva R. P. (2026). "MERGE: A Bimodal Audio-Lyrics Dataset For Static Music Emotion Recognition". *IEEE Transactions on Affective Computing* (early access). DOI: 10.1109/TAFFC.2026.3668037. arXiv:2407.06060v3.

## 7. Confirmation

- [ ] This document has been checked with A (problem definition), C (audio interface), B (feature selection), and E (evaluation protocol) with no conflicts.
