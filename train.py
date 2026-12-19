"""
Driver drowsiness detection - step 1: train an open/closed eye CNN on the MRL Eye Dataset.

Usage:
    python train.py --data_dir path/to/mrlEyes_2018_01 --epochs 15

MRL file names look like: s0001_00123_0_0_1_0_0_01.png
    fields: subject, image id, gender, glasses, eye state (0 = closed, 1 = open), reflections, lighting, sensor
We split by SUBJECT (not by image) so the test set contains people the model never saw.
"""
import argparse
import glob
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from tensorflow import keras
from tensorflow.keras import layers

IMG = 64
SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="folder containing the MRL eye images (searched recursively)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--max_images", type=int, default=0, help="debug: limit number of images (0 = all)")
    return p.parse_args()


def load_dataset(data_dir, max_images=0):
    files = glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True)
    if not files:
        raise SystemExit(f"No .png files found under {data_dir}")
    random.Random(SEED).shuffle(files)
    if max_images:
        files = files[:max_images]
    X, y, subjects = [], [], []
    for f in files:
        parts = os.path.basename(f).split("_")
        if len(parts) < 5:
            continue
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        X.append(cv2.resize(img, (IMG, IMG)))
        y.append(int(parts[4]))        # 1 = open, 0 = closed
        subjects.append(parts[0])
    X = np.array(X, dtype=np.uint8)[..., None]
    return X, np.array(y, dtype=np.float32), np.array(subjects)


def split_by_subject(subjects, train=0.7, val=0.15):
    uniq = sorted(set(subjects))
    random.Random(SEED).shuffle(uniq)
    n = len(uniq)
    tr = set(uniq[: int(n * train)])
    va = set(uniq[int(n * train): int(n * (train + val))])
    idx = lambda S: np.array([i for i, s in enumerate(subjects) if s in S])
    te = set(uniq) - tr - va
    return idx(tr), idx(va), idx(te)


def build_model():
    """Small CNN. Augmentation layers are only active during training."""
    inp = keras.Input((IMG, IMG, 1))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomBrightness(0.25, value_range=(0, 255))(x)
    x = layers.RandomContrast(0.25)(x)
    x = layers.Rescaling(1.0 / 255)(x)          # the demo can feed raw 0-255 pixels
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)   # P(eye is open)
    model = keras.Model(inp, out, name="eye_state_cnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.Precision(name="precision"),
                           keras.metrics.Recall(name="recall")])
    return model


def plot_history(h, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.history["loss"], label="train"); ax[0].plot(h.history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.history["accuracy"], label="train"); ax[1].plot(h.history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    print("Loading images ...")
    X, y, subjects = load_dataset(args.data_dir, args.max_images)
    tr, va, te = split_by_subject(subjects)
    print(f"images={len(X)}  subjects={len(set(subjects))}  train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    print(f"open fraction (train) = {y[tr].mean():.2f}")

    model = build_model()
    model.summary()

    cbs = [
        keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
        keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, verbose=1),
    ]
    hist = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]),
                     epochs=args.epochs, batch_size=args.batch, callbacks=cbs)
    plot_history(hist, os.path.join(args.out_dir, "training_curves.png"))

    # ---- evaluation on unseen subjects ----
    prob = model.predict(X[te], batch_size=256).ravel()
    pred = (prob >= 0.5).astype(int)
    yt = y[te].astype(int)
    print("\nTEST RESULTS (unseen subjects)")
    print(classification_report(yt, pred, target_names=["closed", "open"], digits=4))
    auc = roc_auc_score(yt, prob)
    print(f"ROC AUC = {auc:.4f}")

    cm = confusion_matrix(yt, pred)
    ConfusionMatrixDisplay(cm, display_labels=["closed", "open"]).plot(cmap="Blues")
    plt.title("Confusion matrix (test)"); plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(yt, prob)
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}"); plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC (test)"); plt.legend()
    plt.savefig(os.path.join(args.out_dir, "roc_curve.png"), dpi=150); plt.close()

    # sample of mistakes, useful for the "error analysis" slide
    wrong = np.where(pred != yt)[0][:16]
    if len(wrong):
        fig, axes = plt.subplots(2, 8, figsize=(14, 4))
        for a, i in zip(axes.ravel(), wrong):
            a.imshow(X[te][i, ..., 0], cmap="gray"); a.axis("off")
            a.set_title(f"true {'open' if yt[i] else 'closed'}\np={prob[i]:.2f}", fontsize=8)
        for a in axes.ravel()[len(wrong):]:
            a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "misclassified.png"), dpi=150); plt.close(fig)

    model.save(os.path.join(args.out_dir, "eye_state_cnn.keras"))
    print(f"\nSaved model and plots to {args.out_dir}/")


if __name__ == "__main__":
    main()