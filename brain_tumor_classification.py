# Brain tumor classification from MRI scans (EfficientNetB0 and ResNet50)
# CC511 Introduction to Artificial Intelligence, term project
# Team: Ahmed Sameh (231017506), Ahmed Ibrahim Hassan (231007519), Mazen Magdy (231007503)
# Script version of brain_tumor_classification.ipynb (code cells only, in order).
# Run in Google Colab with a T4 GPU, or on Kaggle. See README.md.

from IPython.display import display   # used for table display in notebook cells

import os, sys, gc, glob, json, time, random, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import tensorflow as tf
import keras
from keras import layers

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

SEED = 42
keras.utils.set_random_seed(SEED)   # seeds python, numpy and tensorflow
keras.mixed_precision.set_global_policy("mixed_float16")

print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))

QUICK = False            # True = small smoke test (a few minutes)

IMG_SIZE = 224           # both networks were pretrained on 224x224 images
BATCH_SIZE = 32
N_FOLDS = 5
TEST_SIZE = 0.15         # held-out test set, never used for training or model choice

WARMUP_EPOCHS = 3        # phase 1: only the new classifier head is trained
FINETUNE_EPOCHS = 20     # phase 2: upper part of the backbone is unfrozen (upper limit)
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
FINETUNE_FRACTION = 0.3  # share of backbone layers unfrozen in phase 2
PATIENCE = 4             # early stopping patience on validation loss
DROPOUT = 0.3

# hyperparameter study (requirement e)
EXP_BASE = dict(batch_size=32, lr=1e-4, epochs=10, patience=3)

if QUICK:
    N_FOLDS, WARMUP_EPOCHS, FINETUNE_EPOCHS = 2, 1, 1
    EXP_BASE = dict(batch_size=32, lr=1e-4, epochs=1, patience=1)

IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
IN_COLAB = "google.colab" in sys.modules
if IN_KAGGLE:
    OUT_DIR = "/kaggle/working/results"
elif IN_COLAB:
    # save to Google Drive so the results survive a Colab disconnect
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = "/content/drive/MyDrive/brain_tumor_results"
else:
    OUT_DIR = "results"
if QUICK:
    OUT_DIR += "_quick"
os.makedirs(OUT_DIR, exist_ok=True)
print("Saving results to", OUT_DIR)

RESULTS = {"config": dict(IMG_SIZE=IMG_SIZE, BATCH_SIZE=BATCH_SIZE, N_FOLDS=N_FOLDS,
                          TEST_SIZE=TEST_SIZE, WARMUP_EPOCHS=WARMUP_EPOCHS,
                          FINETUNE_EPOCHS=FINETUNE_EPOCHS, LR_HEAD=LR_HEAD,
                          LR_FINETUNE=LR_FINETUNE, FINETUNE_FRACTION=FINETUNE_FRACTION,
                          PATIENCE=PATIENCE, DROPOUT=DROPOUT, SEED=SEED, QUICK=QUICK),
           "models": {}}

# resume: stages that already finished in an earlier session are loaded, not retrained
if os.path.exists(f"{OUT_DIR}/results.json"):
    with open(f"{OUT_DIR}/results.json") as f:
        RESULTS["models"] = json.load(f).get("models", {})
    print("Loaded earlier results for:", {m: list(r) for m, r in RESULTS["models"].items()})

def save_results():
    with open(f"{OUT_DIR}/results.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)

def savefig(name):
    plt.savefig(f"{OUT_DIR}/{name}.png", dpi=150, bbox_inches="tight")

if IN_KAGGLE:
    data_root = "/kaggle/input"
else:
    try:
        import kagglehub
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True)
        import kagglehub
    data_root = kagglehub.dataset_download("rm1000/brain-tumor-mri-scans")

hits = glob.glob(os.path.join(data_root, "**", "glioma"), recursive=True)
assert hits, "Dataset not found (rm1000/brain-tumor-mri-scans)."
DATA_DIR = os.path.dirname(hits[0])
print("Data folder:", DATA_DIR)

paths = sorted(p for p in glob.glob(os.path.join(DATA_DIR, "*", "*"))
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
df = pd.DataFrame({"path": paths,
                   "label": [os.path.basename(os.path.dirname(p)) for p in paths]})

CLASS_NAMES = sorted(df["label"].unique())
NUM_CLASSES = len(CLASS_NAMES)
df["y"] = df["label"].map({c: i for i, c in enumerate(CLASS_NAMES)})

if QUICK:
    df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(150, random_state=SEED))

print(f"{len(df)} images, {NUM_CLASSES} classes: {CLASS_NAMES}")
df.head()

counts = df["label"].value_counts().reindex(CLASS_NAMES)
print(counts.to_string())
print(f"\nLargest / smallest class ratio: {counts.max() / counts.min():.2f}")

plt.figure(figsize=(7, 4))
ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
for i, v in enumerate(counts.values):
    ax.text(i, v + 20, str(v), ha="center")
plt.title("Images per class"); plt.ylabel("Images"); plt.xlabel("")
savefig("class_distribution"); plt.show()

RESULTS["dataset"] = {"total": int(len(df)), "classes": CLASS_NAMES,
                      "counts": {k: int(v) for k, v in counts.items()}}

fig, axes = plt.subplots(NUM_CLASSES, 6, figsize=(13, 9))
for r, cls in enumerate(CLASS_NAMES):
    sample = df[df["label"] == cls].sample(6, random_state=SEED)
    for c, p in enumerate(sample["path"]):
        axes[r, c].imshow(Image.open(p), cmap="gray")
        axes[r, c].axis("off")
    axes[r, 0].set_title(cls, loc="left", fontsize=12)
plt.tight_layout(); savefig("sample_images"); plt.show()

sizes, modes = [], []
for p in df["path"]:
    with Image.open(p) as im:      # reads only the header, so this is fast
        sizes.append(im.size); modes.append(im.mode)
df["width"] = [s[0] for s in sizes]
df["height"] = [s[1] for s in sizes]
df["mode"] = modes

print("Color modes:", df["mode"].value_counts().to_dict())
print(df[["width", "height"]].describe().round(1))

plt.figure(figsize=(6, 5))
plt.scatter(df["width"], df["height"], s=6, alpha=0.4)
plt.xlabel("Width (px)"); plt.ylabel("Height (px)"); plt.title("Image dimensions")
savefig("image_sizes"); plt.show()

RESULTS["dataset"]["modes"] = {k: int(v) for k, v in df["mode"].value_counts().items()}
RESULTS["dataset"]["width"] = {"min": int(df.width.min()), "max": int(df.width.max()), "median": float(df.width.median())}
RESULTS["dataset"]["height"] = {"min": int(df.height.min()), "max": int(df.height.max()), "median": float(df.height.median())}

rows = []
for cls in CLASS_NAMES:
    for p in df[df["label"] == cls].sample(100, random_state=SEED, replace=True)["path"]:
        a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        rows.append({"label": cls, "mean": a.mean(), "std": a.std()})
bright = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=bright, x="label", y="mean", ax=axes[0]); axes[0].set_title("Mean pixel intensity")
sns.boxplot(data=bright, x="label", y="std", ax=axes[1]); axes[1].set_title("Pixel intensity std (contrast)")
for a in axes: a.set_xlabel("")
plt.tight_layout(); savefig("intensity_per_class"); plt.show()

def build_augmentation():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")

aug = build_augmentation()
img = np.asarray(Image.open(df["path"].iloc[0]).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
fig, axes = plt.subplots(1, 6, figsize=(14, 3))
axes[0].imshow(img.astype("uint8")); axes[0].set_title("original")
for i in range(1, 6):
    out = aug(img[None], training=True)[0].numpy()
    axes[i].imshow(np.clip(out, 0, 255).astype("uint8")); axes[i].set_title(f"augmented {i}")
for a in axes: a.axis("off")
plt.tight_layout(); savefig("augmentation_examples"); plt.show()

trainval_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df["y"], random_state=SEED)
trainval_df = trainval_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

split_table = pd.DataFrame({"train+val": trainval_df["label"].value_counts(),
                            "test": test_df["label"].value_counts()}).reindex(CLASS_NAMES)
split_table.loc["total"] = split_table.sum()
print(split_table)
RESULTS["dataset"]["n_trainval"] = int(len(trainval_df))
RESULTS["dataset"]["n_test"] = int(len(test_df))
RESULTS["dataset"]["split"] = split_table.astype(int).to_dict()
save_results()

AUTOTUNE = tf.data.AUTOTUNE

def load_image(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), label

def make_dataset(frame, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((frame["path"].values, frame["y"].values))
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

test_ds = make_dataset(test_df, BATCH_SIZE, training=False)

class ResNetPreprocess(layers.Layer):
    # same as keras.applications.resnet50.preprocess_input ("caffe" mode), written as a layer
    def call(self, x):
        x = x[..., ::-1]                                   # RGB -> BGR
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x - mean

BACKBONES = {
    "EfficientNetB0": (keras.applications.EfficientNetB0, None),   # preprocessing is built in
    "ResNet50": (keras.applications.ResNet50, ResNetPreprocess),
}

def build_model(name):
    backbone_fn, preprocess = BACKBONES[name]
    base = backbone_fn(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = build_augmentation()(inputs)
    if preprocess is not None:
        x = preprocess(name="preprocess")(x)
    x = base(x, training=False)          # keeps batch-norm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=name), base

def unfreeze_top(base, fraction):
    base.trainable = True
    cut = int(len(base.layers) * (1 - fraction))
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, layers.BatchNormalization)

def count_params(model):
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    frozen = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return {"total": trainable + frozen, "trainable": trainable, "non_trainable": frozen}

for name in BACKBONES:
    keras.backend.clear_session()
    model, base = build_model(name)
    print("=" * 90)
    model.summary()
    p1 = count_params(model)
    unfreeze_top(base, FINETUNE_FRACTION)
    p2 = count_params(model)
    print(f"\n{name}: backbone layers = {len(base.layers)}")
    print(f"  total parameters              : {p1['total']:,}")
    print(f"  trainable in phase 1 (head)   : {p1['trainable']:,}")
    print(f"  trainable in phase 2 (top 30%): {p2['trainable']:,}")
    RESULTS["models"].setdefault(name, {})["params"] = {
        "total": p1["total"], "trainable_phase1": p1["trainable"],
        "trainable_phase2": p2["trainable"], "backbone_layers": len(base.layers)}
    del model, base; gc.collect()
save_results()

HIST_KEYS = ["loss", "accuracy", "val_loss", "val_accuracy"]

def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

def train_model(name, train_df, val_df, batch_size=BATCH_SIZE, lr=LR_FINETUNE,
                finetune_epochs=FINETUNE_EPOCHS, patience=PATIENCE, verbose=2):
    keras.backend.clear_session(); gc.collect()
    model, base = build_model(name)
    train_ds = make_dataset(train_df, batch_size, training=True)
    val_ds = make_dataset(val_df, batch_size, training=False)
    start = time.time()

    # phase 1: train the head only
    compile_model(model, LR_HEAD)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=WARMUP_EPOCHS, verbose=verbose)

    # phase 2: fine-tune the top of the backbone
    unfreeze_top(base, FINETUNE_FRACTION)
    compile_model(model, lr)
    callbacks = []
    if patience is not None:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                       restore_best_weights=True))
    h2 = model.fit(train_ds, validation_data=val_ds, initial_epoch=WARMUP_EPOCHS,
                   epochs=WARMUP_EPOCHS + finetune_epochs, callbacks=callbacks, verbose=verbose)

    history = {k: [float(v) for v in h1.history.get(k, []) + h2.history.get(k, [])] for k in HIST_KEYS}
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    info = {"seconds": round(time.time() - start, 1), "epochs_run": len(history["loss"]),
            "best_epoch": best_epoch}
    return model, history, val_ds, info

def test_metrics(probs):
    y_true, y_pred = test_df["y"].values, probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f)}

def plot_cv_curves(name, histories, best_fold):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, h in enumerate(histories, 1):
        ep = range(1, len(h["loss"]) + 1)
        lw, alpha = (2.5, 1.0) if i == best_fold else (1.0, 0.45)
        for ax, key in zip(axes, ["accuracy", "loss"]):
            ax.plot(ep, h[key], color=f"C{i-1}", lw=lw, alpha=alpha, label=f"fold {i} train")
            ax.plot(ep, h["val_" + key], color=f"C{i-1}", lw=lw, alpha=alpha, ls="--", label=f"fold {i} val")
    for ax, key in zip(axes, ["Accuracy", "Loss"]):
        ax.axvline(WARMUP_EPOCHS + 0.5, color="gray", ls=":", lw=1)
        ax.set_title(f"{name}: training (solid) vs validation (dashed) {key.lower()}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(key); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    plt.tight_layout(); savefig(f"{name}_cv_curves"); plt.show()

def plot_confusion(name, probs):
    cm = confusion_matrix(test_df["y"].values, probs.argmax(1))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{name}: test confusion matrix")
    savefig(f"{name}_confusion_matrix"); plt.show()
    return cm

def run_cross_validation(name):
    probs_file = f"{OUT_DIR}/{name}_test_probs.npy"
    done = RESULTS["models"].get(name, {})
    if "cv" in done and os.path.exists(probs_file):
        print(f"{name}: cross-validation already finished, loading saved results")
        return pd.DataFrame(done["cv"]), done["histories"], list(np.load(probs_file))

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds, histories, probs_per_fold = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(trainval_df, trainval_df["y"]), 1):
        print(f"\n========== {name} | fold {fold}/{N_FOLDS} ==========")
        model, history, val_ds, info = train_model(name, trainval_df.iloc[tr_idx], trainval_df.iloc[va_idx])
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        probs = model.predict(test_ds, verbose=0)
        row = {"fold": fold, "val_loss": float(val_loss), "val_acc": float(val_acc),
               "train_acc_last": history["accuracy"][-1], "test_acc": test_metrics(probs)["accuracy"], **info}
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        folds.append(row); histories.append(history); probs_per_fold.append(probs)
        model.save(f"{OUT_DIR}/{name}_fold{fold}.keras")   # keep the trained weights for later reuse
        del model; gc.collect()

    res = RESULTS["models"].setdefault(name, {})
    res["cv"] = folds
    res["histories"] = histories
    np.save(probs_file, np.stack(probs_per_fold))
    save_results()
    return pd.DataFrame(folds), histories, probs_per_fold

def report_test(name, folds_df, histories, probs_per_fold):
    best = int(folds_df["val_acc"].idxmax())     # model choice uses validation, never test
    best_fold = best + 1
    probs = probs_per_fold[best]

    print(f"Cross-validation accuracy: {folds_df.val_acc.mean():.4f} +/- {folds_df.val_acc.std():.4f}")
    print(f"Best fold by validation accuracy: {best_fold}\n")
    plot_cv_curves(name, histories, best_fold)

    gap = [h["accuracy"][-1] - h["val_accuracy"][-1] for h in histories]
    print("Train minus validation accuracy at the last epoch, per fold:", np.round(gap, 4))

    cm = plot_confusion(name, probs)
    metrics = test_metrics(probs)
    print(f"\nTest results ({name}, fold {best_fold} model)")
    for k, v in metrics.items():
        print(f"  {k:16s}: {v:.4f}")
    print("\n" + classification_report(test_df["y"].values, probs.argmax(1), target_names=CLASS_NAMES, digits=4))

    res = RESULTS["models"][name]
    res["best_fold"] = best_fold
    res["cv_summary"] = {"val_acc_mean": float(folds_df.val_acc.mean()), "val_acc_std": float(folds_df.val_acc.std()),
                         "test_acc_mean": float(folds_df.test_acc.mean()), "test_acc_std": float(folds_df.test_acc.std())}
    res["overfit_gap_last_epoch"] = [float(g) for g in gap]
    res["test"] = metrics
    res["test_report"] = classification_report(test_df["y"].values, probs.argmax(1),
                                               target_names=CLASS_NAMES, output_dict=True)
    res["confusion_matrix"] = cm.tolist()
    save_results()

EXPERIMENTS = {
    "Batch size": ("batch_size", [16, 32, 64], {}),
    "Learning rate (fine-tuning)": ("lr", [1e-3, 1e-4, 1e-5], {}),
    "Number of epochs (no early stopping)": ("epochs", [3, 8, 15], {"patience": None}),
    "Early stopping patience": ("patience", [1, 3, None], {"epochs": 15}),
}

def run_experiments(name):
    if "experiments" in RESULTS["models"].get(name, {}):
        print(f"{name}: experiments already finished, loading saved results")
        return RESULTS["models"][name]["experiments"]
    # every run uses the same split (fold 1) so the only difference is the setting under test
    tr_idx, va_idx = next(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                          .split(trainval_df, trainval_df["y"]))
    tr_df, va_df = trainval_df.iloc[tr_idx], trainval_df.iloc[va_idx]
    done, rows = {}, []

    for group, (param, values, fixed) in EXPERIMENTS.items():
        for v in values:
            cfg = {**EXP_BASE, **fixed, param: v}
            if QUICK and cfg["epochs"] is not None:
                cfg["epochs"] = min(cfg["epochs"], 2)
            key = tuple(sorted(cfg.items(), key=lambda kv: kv[0]))
            if key not in done:      # identical settings are trained once and reused
                model, hist, val_ds, info = train_model(name, tr_df, va_df, batch_size=cfg["batch_size"],
                                                        lr=cfg["lr"], finetune_epochs=cfg["epochs"],
                                                        patience=cfg["patience"], verbose=0)
                done[key] = {"history": hist, "test": test_metrics(model.predict(test_ds, verbose=0)), **info}
                del model; gc.collect()
            r = done[key]
            rows.append({"group": group, "setting": f"{param}={v}", **{k: cfg[k] for k in cfg},
                         "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                         "best_val_acc": max(r["history"]["val_accuracy"]),
                         "last_train_acc": r["history"]["accuracy"][-1],
                         "last_val_acc": r["history"]["val_accuracy"][-1],
                         "min_val_loss": min(r["history"]["val_loss"]),
                         "test_acc": r["test"]["accuracy"], "test_f1": r["test"]["f1_macro"],
                         "seconds": r["seconds"], "history": r["history"]})
            print(f"{group:40s} {param}={v!s:8s} epochs={r['epochs_run']:3d} "
                  f"best val acc={rows[-1]['best_val_acc']:.4f} test acc={rows[-1]['test_acc']:.4f} "
                  f"time={r['seconds']:.0f}s")

    RESULTS["models"][name]["experiments"] = rows
    save_results()
    return rows

def plot_experiments(name, rows):
    groups = list(EXPERIMENTS)
    fig, axes = plt.subplots(len(groups), 2, figsize=(14, 4 * len(groups)))
    for g_i, group in enumerate(groups):
        for i, r in enumerate([r for r in rows if r["group"] == group]):
            h = r["history"]; ep = range(1, len(h["loss"]) + 1)
            axes[g_i, 0].plot(ep, h["val_accuracy"], color=f"C{i}", label=f"{r['setting']} val")
            axes[g_i, 0].plot(ep, h["accuracy"], color=f"C{i}", ls=":", alpha=0.6, label=f"{r['setting']} train")
            axes[g_i, 1].plot(ep, h["val_loss"], color=f"C{i}", label=f"{r['setting']} val")
            axes[g_i, 1].plot(ep, h["loss"], color=f"C{i}", ls=":", alpha=0.6, label=f"{r['setting']} train")
        axes[g_i, 0].set_title(f"{name} | {group}: accuracy"); axes[g_i, 1].set_title(f"{name} | {group}: loss")
        for ax in axes[g_i]:
            ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(); savefig(f"{name}_experiments"); plt.show()

    table = pd.DataFrame(rows).drop(columns=["history"])
    cols = ["group", "setting", "epochs_run", "best_epoch", "best_val_acc", "last_train_acc",
            "last_val_acc", "min_val_loss", "test_acc", "test_f1", "seconds"]
    return table[cols].round(4)

folds_9, hist_9, probs_9 = run_cross_validation("EfficientNetB0")
folds_9

report_test("EfficientNetB0", folds_9, hist_9, probs_9)

rows_9 = run_experiments("EfficientNetB0")
exp_table_9 = plot_experiments("EfficientNetB0", rows_9)
exp_table_9

folds_10, hist_10, probs_10 = run_cross_validation("ResNet50")
folds_10

report_test("ResNet50", folds_10, hist_10, probs_10)

rows_10 = run_experiments("ResNet50")
exp_table_10 = plot_experiments("ResNet50", rows_10)
exp_table_10

rows = []
for name, r in RESULTS["models"].items():
    if "test" not in r:
        continue
    rows.append({"model": name,
                 "parameters": r["params"]["total"],
                 "CV val acc (mean)": r["cv_summary"]["val_acc_mean"],
                 "CV val acc (std)": r["cv_summary"]["val_acc_std"],
                 "test accuracy": r["test"]["accuracy"],
                 "test precision (macro)": r["test"]["precision_macro"],
                 "test recall (macro)": r["test"]["recall_macro"],
                 "test F1 (macro)": r["test"]["f1_macro"],
                 "avg time per fold (s)": float(np.mean([f["seconds"] for f in r["cv"]]))})
comparison = pd.DataFrame(rows).set_index("model")
display(comparison.round(4))

metrics = ["test accuracy", "test precision (macro)", "test recall (macro)", "test F1 (macro)"]
comparison[metrics].T.plot(kind="bar", figsize=(9, 4), rot=0)
plt.ylim(max(0, comparison[metrics].values.min() - 0.05), 1.0)
plt.title("Test metrics"); plt.grid(axis="y", alpha=0.3)
savefig("model_comparison"); plt.show()

RESULTS["comparison"] = comparison.reset_index().to_dict(orient="records")
save_results()

def check_saved_model(name):
    best = RESULTS["models"][name]["best_fold"]
    path = f"{OUT_DIR}/{name}_fold{best}.keras"
    model = keras.models.load_model(path, custom_objects={"ResNetPreprocess": ResNetPreprocess})
    probs = model.predict(test_ds, verbose=0)     # test_ds is not shuffled, so order matches test_df
    acc = float((probs.argmax(1) == test_df["y"].values).mean())
    saved = RESULTS["models"][name]["test"]["accuracy"]
    print(f"{name}: reloaded test accuracy {acc:.4f} | saved {saved:.4f} | match: {abs(acc - saved) < 1e-4}")
    del model; gc.collect()

for name in BACKBONES:
    path = f"{OUT_DIR}/{name}_fold{RESULTS['models'][name]['best_fold']}.keras"
    if os.path.exists(path):
        check_saved_model(name)
    else:
        print(f"{name}: no saved model at {path}")

shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
print("Saved", OUT_DIR + ".zip")
print(sorted(os.listdir(OUT_DIR)))

