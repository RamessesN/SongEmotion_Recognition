# This code was made with the help of Generative AI.
"""Project scripts, grouped by stage.

data_prep/  index, split, audio quality, EDA   (R2)
features/   acoustic features, log-Mel, PCA, clustering, metadata selection   (R2)
baselines/  classical models and the unified evaluation   (R3)
neural/     CNN, metadata MLP and the unified evaluation   (R4)

audio_loader.py stays at this level on purpose: the log-Mel statistics and the R4 cache signature
hash its source, so moving or editing it would invalidate them.
"""
