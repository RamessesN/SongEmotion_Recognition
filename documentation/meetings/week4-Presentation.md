# Group 13 — Week 4 Pitch 

## Slide 1 — Song Emotion Recognition

Good morning. We are Group 13: Yuwei, Liangkun, Kaiyuan, Guandu and Yiheng.

Our project is **Song Emotion Recognition**, which follows Topic 5 of the coursework: predicting the emotion of a song from audio features and metadata. Given a thirty-second music excerpt, we want to predict which of four emotion quadrants it belongs to.

A practical use is **mood-based music discovery** — helping listeners find songs by how they feel, not only by genre or artist.

In the next few minutes we will cover our dataset, our objectives, our approach, and how we plan to evaluate the work. Since this is a proposal, we don't have any model results yet.

## Slide 2 — MERGE Audio Complete

Our dataset is **MERGE Audio Complete**, published on Zenodo together with a 2026 paper in *IEEE Transactions on Affective Computing*.

It contains **3,554 thirty-second excerpts**, each linked to song metadata such as duration, release year and genre.

The labels follow the **valence–arousal model**, shown in the circle. Valence is whether the music feels positive or negative; arousal is how energetic it is. Together they give four quadrants: **Q1 happy, Q2 angry, Q3 sad, and Q4 relaxed**.

As the folder tree shows, the classes are fairly balanced, from 808 clips in Q3 to 956 in Q4.

The dataset also comes with an **official split: 2,490 training, 532 validation and 532 test songs**. We will keep it, so every model is tested on the same songs and our results stay comparable with the paper.

The data comes from AllMusic and private collections under a **CC BY-NC 4.0** licence, so we will cite it, use it only for non-commercial coursework, and keep the raw audio out of our public repository.

## Slide 3 — Project Objectives

We have three objectives.

**First, acoustic classification baselines.** How well can compact, handcrafted audio features — such as MFCCs, energy and tempo — predict the four quadrants?

**Second, classical machine learning versus a neural network.** Beyond the overall score, we want to see where their errors differ, especially between **Q3 and Q4**. Both are low-arousal, so sad and relaxed music can sound similar, and we expect this to be the hardest boundary.

**Third, the predictive value of safe metadata.** By "safe" we mean fields that do not reveal the label — so no mood tags, no valence or arousal values, and no artist names. We especially want to know how much of the signal comes from genre.

Overall, our target is not just the highest score, but **a fair, reproducible comparison with explained errors**.

## Slide 4 — Approach Overview

This slide shows how our plan has changed.

Our **earlier plan**, on the left, used the bimodal version of MERGE, with audio, lyrics and metadata. Each part would be encoded separately and then fused — through concatenation, gated fusion or audio–lyrics alignment — into a single classifier.

After discussing the scope with our instructor, we decided this was too complex for the time we have, so we **simplified** it.

Our **current plan**, on the right, uses MERGE Audio Complete with three independent routes. Handcrafted acoustic features go into classical models: Decision Tree, Gaussian Naive Bayes, Logistic Regression and an SVM — which gives us both generative and discriminative methods. Log-Mel spectrograms, an image-like view of the audio, go into a 2D CNN. And safe metadata goes into a small MLP.

Each route predicts Q1 to Q4 on its own, **with no fusion**, so we can compare them directly.

## Slide 5 — Evaluation and delivery plan

Finally, evaluation and delivery.

All models use the **official 70/15/15 split**, with exactly the same songs. Our main score is **Macro-F1**, which gives each quadrant equal weight. We will also report per-class F1 and confusion matrices to see where models fail, plus accuracy and computation cost. We tune on the validation set and use the test set only once, at the very end.

For context, **random guessing gives about 25%**, and the **MERGE paper reports 70.1% F1** using handcrafted features with an SVM. We treat that as a reference point, not a target, because our feature set is smaller than theirs.

On the right is our **timeline**: data analysis in weeks 3 to 4, classical baselines in weeks 5 to 6, the CNN and metadata MLP in weeks 7 to 8, evaluation, report and code in weeks 9 to 11, and the mini-viva in week 12.

Thank you. We'd welcome your feedback, especially on whether this plan covers the coursework requirements.

---

## Q&A prepare

| Q | A |
|---|---|
| Why Macro-F1 rather than accuracy? | Classes are slightly imbalanced (808–956). Macro-F1 weights each quadrant equally, so a model can't score well by favouring the largest class. |
| Why did you drop lyrics? | Scope and time. Lyrics also reduce the dataset to 2,216 songs. Audio-only keeps all 3,554 and lets us focus on a fair comparison. |
| The coursework suggests an image dataset for the CNN. | We use log-Mel spectrograms as an image-like 2D input to the CNN. We are open about the fact that they come from the audio, not from a separate image dataset. |
| Which metadata do you exclude, and why? | Mood tags, valence/arousal values, quadrant, artist, title and IDs — they would leak the label or let the model memorise songs. We keep duration, year and genre. |
| Could the same artist appear in train and test? | Yes, the official split has artist overlap. We will report it as a limitation, and may run an artist-grouped check if time allows. |
| What if the CNN does worse than the SVM? | That's an acceptable result — the paper itself found its deep model slightly below the SVM. We'll analyse why rather than force the CNN to win. |
| Where is the generative method? Any unsupervised learning? | Gaussian Naive Bayes is generative. In the data analysis phase we may also run K-Means clustering on the acoustic features. |
| Can you really reach 70.1%? | It's a reference, not a target. The paper used about 1,700 specialised features; we use a smaller librosa set. The paper also doesn't state which F1 average it uses. |
| EDA is in weeks 3–4. What have you done so far? | We have already downloaded and checked the data: all 3,554 MP3s and metadata rows match, the file checksum is verified, and the official splits have no song overlap. |
