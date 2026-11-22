# This code was made with the help of Generative AI.
"""
R4: Shared interface of the neural network stages
Author: Yuwei ZHAO

@brief Every R4 stage (CNN, CNN ablation, metadata MLP) reads its data, builds its reference
       model, trains it and writes its results through this module, so that the stages are
       comparable and the evaluation protocol is applied in one place.

@par What it provides
    load_config()                    reference settings of scripts/configs/nn_common.yaml
    set_seed(seed), select_device()  reproducibility and device choice (cuda, mps, cpu)
    load_song_table(split)           Song IDs and class codes of the train or validation split
    make_logmel_loader(), build_logmel_cache()   standardised 128 x 938 log-Mel, optionally cached
    LogMelDataset                    (1, 128, 938) tensors; optional augmentation on train only
    load_metadata(split, variant)    29-dimensional (M1) or 4-dimensional (M0) metadata arrays
    build_cnn(), build_mlp(), count_parameters()   the reference networks
    make_loader(), class_weights()   data loaders and train-only class weights
    fit(), predict()                 training loop with early stopping and checkpoint on validation Macro-F1
    add_neural_run(), write_training_tables()      result files of the protocol plus training curves
    freeze_config()                  freeze a stage configuration after its complete run

@par Rules enforced here
    - The test split is never returned and never cached; the metrics, the result files and the
      refusal of the test split are those of scripts/baselines/baseline_common.py.
    - Epoch selection, checkpointing and early stopping use validation Macro-F1 only.
    - Random augmentation is applied only when the dataset is built with train=True; a fixed
      seed, epoch and sample index give the same augmentation.
    - Saved floats are rounded to 6 decimals.

@par Usage (from the repository root)
    python scripts/neural/nn_common.py --build-cache --jobs 4     # once per machine; train and validation songs only
    from scripts.neural import nn_common as nc
    cfg = nc.load_config()
    nc.set_seed(42); device = nc.select_device(cfg["device"])
    model = nc.build_cnn(cfg["cnn"]["blocks"], cfg["cnn"]["base_channels"], cfg["cnn"]["dropout"])
    result = nc.fit(model, train_loader, val_loader, device, lr=1e-3, weight_decay=1e-4, max_epochs=40, patience=8)

@see documentation/overview/R4-allocation.md (sections 7 and 9), scripts/baselines/baseline_common.py
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.baselines.baseline_common import CLASSES, MANIFEST, ROOT, SEEDS, ResultWriter, evaluate, timer, to_codes

CONFIG = ROOT / "scripts" / "configs" / "nn_common.yaml"
SPLITS = ("train", "validation")
METADATA_DIR = "data/processed/metadata_selection"
LOGMEL_SHAPE = (128, 938)

__all__ = ["CLASSES", "SEEDS", "ResultWriter", "evaluate", "timer", "ROOT"]


def load_config(path: Path = CONFIG) -> dict:
    """@brief Read the shared settings.

    @param path  YAML file (changed only in tests).
    @return Dictionary of settings.
    """
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------
# Reproducibility and device
# ----------------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """@brief Seed Python, NumPy and PyTorch (CPU and CUDA) and request deterministic algorithms.

    Results on cuda, mps and cpu can still differ slightly; use one device for all reported runs.

    @param seed           Seed.
    @param deterministic  Use deterministic algorithms (warn only when an operation has none).
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def select_device(name: str = "auto") -> torch.device:
    """@brief Choose the compute device.

    @param name  "auto" (cuda, then mps, then cpu), "cuda", "mps" or "cpu".
    @return torch.device; raises RuntimeError when the requested device is not available.
    """
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if name not in available:
        raise ValueError("device must be auto, cuda, mps or cpu")
    if not available[name]:
        raise RuntimeError(f"device {name} is not available")
    return torch.device(name)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def load_song_table(split: str, root: Path = ROOT, allow_test: bool = False) -> pd.DataFrame:
    """@brief Song IDs, audio paths and class codes of the train or validation split.

    @param split       "train" or "validation"; "test" is refused unless allow_test is True.
    @param root        Repository root (changed only in tests).
    @param allow_test  Only Yuwei's one-time test evaluation (scripts/neural/nn_test_evaluation.py) passes True.
    @return DataFrame with columns song_id, audio_path, label (Q1..Q4) and y (0..3), in manifest order.
    """
    if split == "test" and not allow_test:
        raise ValueError("the test split is not available to members; only Yuwei evaluates it, once, on frozen configurations")
    if split not in SPLITS + ("test",):
        raise ValueError(f"split must be one of {SPLITS}")
    manifest = pd.read_csv(Path(root) / MANIFEST, dtype=str)
    table = manifest[manifest["split"] == split].reset_index(drop=True)
    table["y"] = to_codes(table["label"].to_numpy())
    return table[["song_id", "audio_path", "label", "y"]]


def _logmel_context(root: Path):
    """@brief Load the log-Mel settings, manifest and train statistics once (the checks of load_logmel)."""
    from scripts.features import logmel_spectrogram as lm
    config, audio = lm.load_settings(lm.CONFIG)
    manifest = lm.load_manifest(Path(root) / MANIFEST)
    stats = json.loads(Path(lm.STATS).read_text(encoding="utf-8"))
    lm.verify_training_ids(manifest, stats)
    if stats["signature"] != lm.signature(config, audio):
        raise ValueError("Preprocessing changed; regenerate training statistics.")
    return lm, config, audio, stats, manifest.set_index("song_id")


def _generate_standardised(context, song_id: str) -> np.ndarray:
    """@brief Standardised float32 spectrogram of one song, generated from the audio."""
    lm, config, audio, stats, manifest = context
    row = manifest.loc[song_id].to_dict()
    row["song_id"] = song_id
    matrix, _ = lm.generate_row(row, config, audio)
    return lm.apply_statistics(matrix, stats, config, audio)


def make_logmel_loader(cache_dir: Optional[Path] = None, root: Path = ROOT) -> Callable[[str], np.ndarray]:
    """@brief Return a function song_id -> standardised float32 spectrogram (128 x 938).

    With a cache folder the function reads the float16 copy written by build_logmel_cache and falls
    back to generating the spectrogram when a song is not cached. The statistics are the train-only
    global statistics of R2; nothing is refitted.

    @param cache_dir  Cache folder or None for on-demand generation.
    @param root       Repository root (changed only in tests).
    @return Loader function; the audio-dependent context is created on first use.
    """
    state = {"context": None}
    cache = Path(cache_dir) if cache_dir else None

    def load(song_id: str) -> np.ndarray:
        if cache is not None and (cache / f"{song_id}.npy").is_file():
            return np.load(cache / f"{song_id}.npy").astype(np.float32)
        if state["context"] is None:
            state["context"] = _logmel_context(root)
        return _generate_standardised(state["context"], song_id)
    return load


def _cache_task(task: tuple) -> str:
    """@brief Process-pool task: generate and store one spectrogram."""
    song_id, cache_dir, root = task
    context = _logmel_context(root)
    matrix = _generate_standardised(context, song_id)
    np.save(Path(cache_dir) / f"{song_id}.npy", matrix.astype(np.float16))
    return song_id


def build_logmel_cache(cache_dir: Path, splits=SPLITS, jobs: int = 1, root: Path = ROOT) -> int:
    """@brief Store float16 copies of the standardised spectrograms of the train and validation songs.

    The test songs are never cached. A signature file records the preprocessing the copies belong to,
    and an existing cache with another signature is refused.

    @param cache_dir  Cache folder (not committed).
    @param splits     Splits to cache; "test" is refused.
    @param jobs       Worker processes.
    @param root       Repository root (changed only in tests).
    @return Number of spectrograms written in this call.
    """
    if "test" in splits or not set(splits) <= set(SPLITS):
        raise ValueError("only the train and validation splits can be cached")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    context = _logmel_context(root)
    stats = context[3]
    state_path = cache_dir / "cache_state.json"
    if state_path.is_file():
        if json.loads(state_path.read_text())["signature"] != stats["signature"]:
            raise ValueError(f"{cache_dir} belongs to other preprocessing settings; delete it and rebuild")
    else:
        state_path.write_text(json.dumps({"signature": stats["signature"], "dtype": "float16", "shape": list(LOGMEL_SHAPE)}))
    ids = [s for split in splits for s in load_song_table(split, root)["song_id"]]
    todo = [(s, str(cache_dir), root) for s in ids if not (cache_dir / f"{s}.npy").is_file()]
    if jobs > 1 and todo:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(_cache_task, todo, chunksize=16))
    else:
        for s, _, _ in todo:
            np.save(cache_dir / f"{s}.npy", _generate_standardised(context, s).astype(np.float16))
    return len(todo)


class LogMelDataset(Dataset):
    """@brief Dataset of standardised log-Mel spectrograms as (1, 128, 938) float32 tensors.

    Random augmentation runs only when train=True and an augment function is given. The function
    receives (spectrogram tensor, torch.Generator) and returns a tensor of the same shape; the
    generator is seeded from (seed, epoch, sample index), so a run repeats exactly. Call set_epoch
    before every training epoch.
    """

    def __init__(self, song_ids, labels, loader: Callable[[str], np.ndarray], train: bool = False,
                 augment: Optional[Callable] = None, seed: int = 0):
        """@param song_ids  Song IDs.
        @param labels    Class codes aligned with the Song IDs.
        @param loader    Function song_id -> (128, 938) array (make_logmel_loader()).
        @param train     True for the training set (the only one that may be augmented).
        @param augment   Optional augmentation function (see above).
        @param seed      Base seed of the augmentation.
        """
        self.song_ids, self.labels = list(song_ids), np.asarray(labels, dtype=np.int64)
        if len(self.song_ids) != len(self.labels):
            raise ValueError("song_ids and labels must have the same length")
        self.loader, self.train, self.augment, self.seed, self.epoch = loader, train, augment, seed, 0

    def set_epoch(self, epoch: int) -> None:
        """@brief Set the epoch used to seed the augmentation."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.song_ids)

    def __getitem__(self, index: int):
        x = torch.from_numpy(np.ascontiguousarray(self.loader(self.song_ids[index]), dtype=np.float32))[None]
        if self.train and self.augment is not None:
            generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch * 10_007 + int(index))
            x = self.augment(x, generator)
        return x, int(self.labels[index])


def load_metadata(split: str, variant: str = "M1", root: Path = ROOT, config: Optional[dict] = None,
                  allow_test: bool = False):
    """@brief Load the encoded metadata arrays (train-fitted in R2) of the train or validation split.

    @param split       "train" or "validation"; "test" is refused unless allow_test is True.
    @param variant     "M1" (all 29 columns) or "M0" (Duration and ActualYear columns only).
    @param root        Repository root (changed only in tests).
    @param config      Shared settings (read from the YAML file when None).
    @param allow_test  Only Yuwei's one-time test evaluation passes True.
    @return Tuple (X float32, y int64, song_id, column names).
    """
    if split == "test" and not allow_test:
        raise ValueError("the test split is not available to members; only Yuwei evaluates it, once, on frozen configurations")
    if split not in SPLITS + ("test",):
        raise ValueError(f"split must be one of {SPLITS}")
    variants = (config or load_config())["metadata_variants"]
    if variant not in variants:
        raise ValueError(f"variant must be one of {tuple(variants)}")
    base = Path(root) / METADATA_DIR
    try:
        with np.load(base / f"metadata_{split}.npz", allow_pickle=False) as data:
            X, y, ids = data["X"].astype(np.float32), data["y"].astype(np.int64), data["song_id"].astype(str)
        names = json.loads((base / "metadata_state.json").read_text())["feature_names"]
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error.filename} is missing; run `python scripts/run_pipeline.py` (step metadata_cache) first") from None
    if X.shape[1] != len(names):
        raise ValueError("column names do not match the array")
    wanted = variants[variant]
    if wanted != "all":
        missing = [c for c in wanted if c not in names]
        if missing:
            raise ValueError(f"columns {missing} are not in the metadata encoding")
        columns = [names.index(c) for c in wanted]
        X, names = X[:, columns], list(wanted)
    return X, y, ids, list(names)


def class_weights(y_train, device: Optional[torch.device] = None) -> torch.Tensor:
    """@brief Inverse-frequency class weights from the train labels only (mean weight 1).

    @param y_train  Class codes of the training rows.
    @param device   Optional device of the returned tensor.
    @return Float tensor of 4 weights.
    """
    counts = np.bincount(to_codes(y_train), minlength=4).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("every class needs at least one training example")
    weights = counts.sum() / (4 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 0, num_workers: int = 0) -> DataLoader:
    """@brief DataLoader whose shuffling is fixed by the seed (and by set_epoch for LogMelDataset).

    @param dataset      Dataset.
    @param batch_size   Batch size.
    @param shuffle      True for the training set.
    @param seed         Seed of the shuffling.
    @param num_workers  Worker processes.
    @return DataLoader.
    """
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=num_workers)


def make_tensor_loader(X, y, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """@brief DataLoader over in-memory arrays (the metadata MLP).

    @param X,y        Features (float) and class codes.
    @param batch_size Batch size.
    @param shuffle    True for the training set.
    @param seed       Seed of the shuffling.
    """
    dataset = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.int64))
    return make_loader(dataset, batch_size, shuffle, seed)


# ----------------------------------------------------------------------------------------------
# Reference networks
# ----------------------------------------------------------------------------------------------
def build_cnn(blocks: int = 4, base_channels: int = 32, dropout: float = 0.3, n_classes: int = 4) -> nn.Module:
    """@brief 2D CNN of master plan section 8.2 for (batch, 1, 128, 938) log-Mel input.

    `blocks` x [Conv2D 3x3 + BatchNorm + ReLU + MaxPool 2x2] with the channels doubling at every block,
    global average pooling, dropout and Dense(n_classes logits).

    @param blocks         Number of convolution blocks (at least 1).
    @param base_channels  Channels of the first block.
    @param dropout        Dropout before the final layer.
    @param n_classes      Number of classes.
    @return nn.Module returning logits.
    """
    if blocks < 1:
        raise ValueError("blocks must be at least 1")
    layers, channels_in = [], 1
    for i in range(blocks):
        channels_out = base_channels * 2 ** i
        layers += [nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(), nn.MaxPool2d(2)]
        channels_in = channels_out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels_in, n_classes)]
    return nn.Sequential(*layers)


def build_mlp(in_dim: int = 29, hidden: int = 64, dropout: float = 0.3, norm: str = "batch", n_classes: int = 4) -> nn.Module:
    """@brief Metadata MLP of master plan section 9.4.

    Dense + ReLU, BatchNorm or LayerNorm, Dropout, Dense + ReLU, Dense(n_classes logits).

    @param in_dim      Input dimension (29 for M1, 4 for M0).
    @param hidden      Hidden width.
    @param dropout     Dropout probability.
    @param norm        "batch" or "layer".
    @param n_classes   Number of classes.
    @return nn.Module returning logits.
    """
    if norm not in ("batch", "layer"):
        raise ValueError("norm must be batch or layer")
    normalisation = nn.BatchNorm1d(hidden) if norm == "batch" else nn.LayerNorm(hidden)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), normalisation, nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def count_parameters(model: nn.Module) -> int:
    """@brief Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
@dataclass
class FitResult:
    """@brief Outcome of fit().

    @var history          One dict per epoch: epoch, train_loss, val_loss, val_macro_f1, seconds.
    @var best_epoch       Epoch (1-based) of the best validation Macro-F1; the model holds those weights.
    @var best_macro_f1    Validation Macro-F1 of the best epoch.
    @var epochs_run       Number of epochs that were run.
    @var stopped_early    True when patience ran out before max_epochs.
    @var training_seconds Wall-clock seconds of the whole loop (including the validation passes).
    """
    history: list = field(default_factory=list)
    best_epoch: int = 0
    best_macro_f1: float = -1.0
    epochs_run: int = 0
    stopped_early: bool = False
    training_seconds: float = 0.0


def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    """@brief Predict a loader in its order, without augmentation or gradients.

    @param model   Network.
    @param loader  DataLoader that does not shuffle.
    @param device  Device.
    @return Tuple (y_pred codes, y_true codes, mean cross-entropy loss, logits as float32 array).
    """
    model.eval()
    logits, truth = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x.to(device)).float().cpu())
            truth.append(y)
    logits, truth = torch.cat(logits), torch.cat(truth)
    loss = float(nn.functional.cross_entropy(logits, truth))
    return logits.argmax(1).numpy(), truth.numpy(), loss, logits.numpy()


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, *, lr: float,
        weight_decay: float, max_epochs: int, patience: int, weights: Optional[torch.Tensor] = None,
        checkpoint_path: Optional[Path] = None, on_epoch: Optional[Callable] = None) -> FitResult:
    """@brief Train with AdamW and cross-entropy; keep the epoch with the best validation Macro-F1.

    Early stopping and the choice of the epoch use validation Macro-F1 only (a tie keeps the earlier
    epoch). After the loop the model holds the best weights. If the training dataset has a set_epoch
    method it is called before every epoch.

    @param model            Network (moved to the device).
    @param train_loader     Training loader (shuffling, augmentation).
    @param val_loader       Validation loader (no shuffling).
    @param device           Device.
    @param lr,weight_decay  AdamW settings.
    @param max_epochs       Maximum number of epochs.
    @param patience         Epochs without improvement before stopping.
    @param weights          Optional class weights for the loss (class_weights()).
    @param checkpoint_path  Optional file for the best weights (write it outside git).
    @param on_epoch         Optional callback called with the epoch's history row.
    @return FitResult.
    """
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(device))
    result, best_state, waited = FitResult(), None, 0
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        began = time.perf_counter()
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(y)
            count += len(y)
        y_pred, y_true, val_loss, _ = predict(model, val_loader, device)
        macro_f1 = evaluate(y_true, y_pred)["overall"]["macro_f1"]
        row = {"epoch": epoch, "train_loss": total / count, "val_loss": val_loss, "val_macro_f1": macro_f1,
               "seconds": time.perf_counter() - began}
        result.history.append(row)
        result.epochs_run = epoch
        if on_epoch is not None:
            on_epoch(row)
        if macro_f1 > result.best_macro_f1:
            result.best_macro_f1, result.best_epoch, waited = macro_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)
        else:
            waited += 1
            if waited >= patience:
                result.stopped_early = True
                break
    result.training_seconds = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)
    return result


def freeze_config(path: Path, selected: dict) -> None:
    """@brief Freeze a stage configuration: set `frozen: true` and write the `selected:` block.

    The stage YAML files declare a top-level `frozen:` and `selected:` key, so the file is edited as
    text: only those two entries change and every comment is kept. A configuration that is already frozen is refused.

    @param path      Stage configuration file.
    @param selected  Selected settings (a flat or nested dictionary of numbers, strings and lists).
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("selected:")), None)
    flag = next((i for i, line in enumerate(lines) if line.startswith("frozen:")), None)
    if start is None or flag is None:
        raise ValueError(f"{path} needs `frozen:` and `selected:` keys")
    if lines[flag].split("#")[0].split(":")[1].strip().lower() == "true":
        raise ValueError(f"{path} is already frozen; do not retune")
    block = yaml.safe_dump({"selected": selected}, sort_keys=False, default_flow_style=False).rstrip("\n")
    lines[flag] = "frozen: true                   ##< frozen by the stage script after a complete run; do not change"
    end = start + 1
    while end < len(lines) and (lines[end].startswith((" ", "\t")) or not lines[end].strip()):
        end += 1
    lines = lines[:start] + block.splitlines() + lines[end:]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------
def add_neural_run(writer: ResultWriter, model_name: str, input_name: str, split: str, seed: int, y_true, y_pred,
                   song_id, model: nn.Module, device: torch.device, batch_size: int, input_type: str,
                   config_id: str = "", training_seconds: Optional[float] = None,
                   prediction_seconds: Optional[float] = None, preprocessing_seconds: Optional[float] = None) -> dict:
    """@brief Add one neural run to a ResultWriter with trainable parameters, device and batch size filled in.

    @param writer      ResultWriter of the stage.
    @param model_name  Model name in the result files.
    @param input_name  Value of the feature_set column (for example "logmel", "M0", "M1").
    @param split,seed,y_true,y_pred,song_id  As in ResultWriter.add_run.
    @param model       Trained network (parameters are counted).
    @param device      Device used.
    @param batch_size  Training batch size.
    @param input_type  Value of the input_type column ("log_mel_spectrogram" or "metadata").
    @param config_id   Short identifier of the hyperparameters.
    @return Overall metrics of the run.
    """
    return writer.add_run(model_name, input_name, split, seed, y_true, y_pred, song_id, config_id=config_id,
                          input_type=input_type, device=str(device), preprocessing_seconds=preprocessing_seconds,
                          training_seconds=training_seconds, prediction_seconds=prediction_seconds,
                          batch_size=batch_size, trainable_parameters=count_parameters(model))


def write_training_tables(out_dir: Path, runs: list) -> list:
    """@brief Write training_curves.csv (one row per epoch) and training_runs.csv (one row per run).

    @param out_dir  Results folder of the stage.
    @param runs     List of dicts with keys model, input, seed, config_id, device, trainable_parameters and
                    fit (a FitResult).
    @return Paths of the two files.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves, summary = [], []
    for run in runs:
        ident = {"model": run["model"], "input": run["input"], "seed": run["seed"], "config_id": run.get("config_id", "")}
        fit_result = run["fit"]
        curves += [{**ident, **row} for row in fit_result.history]
        summary.append({**ident, "epochs_run": fit_result.epochs_run, "best_epoch": fit_result.best_epoch,
                        "best_val_macro_f1": fit_result.best_macro_f1, "stopped_early": fit_result.stopped_early,
                        "device": run["device"], "trainable_parameters": run["trainable_parameters"],
                        "training_seconds": fit_result.training_seconds})
    paths = []
    for name, rows in (("training_curves.csv", curves), ("training_runs.csv", summary)):
        path = out_dir / name
        pd.DataFrame(rows).round(6).to_csv(path, index=False, lineterminator="\n")
        paths.append(path)
    return paths


def main() -> None:
    """@brief Command-line entry point: build the log-Mel cache of the train and validation songs."""
    import argparse
    parser = argparse.ArgumentParser(description="Shared helpers of the R4 stages.")
    parser.add_argument("--build-cache", action="store_true", help="write the float16 log-Mel cache (not committed)")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    args = parser.parse_args()
    if not args.build_cache:
        parser.print_help()
        return
    cache = ROOT / load_config()["logmel"]["cache_dir"]
    with timer() as clock:
        written = build_logmel_cache(cache, jobs=args.jobs)
    print(f"{written} spectrograms written to {cache.relative_to(ROOT)} in {clock.seconds:.1f} s")


if __name__ == "__main__":
    main()
