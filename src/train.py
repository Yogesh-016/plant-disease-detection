"""
Plant Disease Detection - Training Script
Dataset : kaggle.com/datasets/abdallahalidev/plantvillage-dataset
Folder  : plantvillage-dataset/color/  (38 sub-folders, 163k images)
Model   : MobileNetV2 Transfer Learning
Naming  : Apple__Apple_scab  (double-underscore separator)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ─────────────────────────────────────────────────────────────
# CONFIG  — only change DATA_DIR if needed
# ─────────────────────────────────────────────────────────────
CONFIG = {
    # Point to the "color" subfolder inside the extracted dataset
    "data_dir"        : "data/plantvillage-dataset/color",
    "img_size"        : (224, 224),
    "batch_size"      : 32,
    "epochs_warmup"   : 5,
    "epochs_finetune" : 15,
    "learning_rate"   : 1e-3,
    "finetune_lr"     : 1e-5,
    "val_split"       : 0.20,   # 80% train / 20% val
    "model_save_path" : "models/plant_disease_model.h5",
    "history_path"    : "models/training_history.json",
    "seed"            : 42,
}

tf.random.set_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

# ─────────────────────────────────────────────────────────────
# ALL 38 CLASS NAMES  (exact folder names from your dataset)
# ─────────────────────────────────────────────────────────────
ALL_CLASSES = [
    "Apple__Apple_scab",
    "Apple__Black_rot",
    "Apple__Cedar_apple_rust",
    "Apple__healthy",
    "Blueberry__healthy",
    "Cherry_(including_sour)__Powdery_mildew",
    "Cherry_(including_sour)__healthy",
    "Corn_(maize)__Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)__Common_rust_",
    "Corn_(maize)__Northern_Leaf_Blight",
    "Corn_(maize)__healthy",
    "Grape__Black_rot",
    "Grape__Esca_(Black_Measles)",
    "Grape__Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape__healthy",
    "Orange__Haunglongbing_(Citrus_greening)",
    "Peach__Bacterial_spot",
    "Peach__healthy",
    "Pepper,_bell__Bacterial_spot",
    "Pepper,_bell__healthy",
    "Potato__Early_blight",
    "Potato__Late_blight",
    "Potato__healthy",
    "Raspberry__healthy",
    "Soybean__healthy",
    "Squash__Powdery_mildew",
    "Strawberry__Leaf_scorch",
    "Strawberry__healthy",
    "Tomato__Bacterial_spot",
    "Tomato__Early_blight",
    "Tomato__Late_blight",
    "Tomato__Leaf_Mold",
    "Tomato__Septoria_leaf_spot",
    "Tomato__Spider_mites Two-spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__healthy",
]


# ─────────────────────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────────────────────
def build_data_generators():
    """
    Reads directly from the 'color' folder.
    No pre-made split — we use Keras validation_split.
    """
    train_datagen = ImageDataGenerator(
        rescale            = 1.0 / 255,
        validation_split   = CONFIG["val_split"],
        rotation_range     = 30,
        width_shift_range  = 0.2,
        height_shift_range = 0.2,
        shear_range        = 0.15,
        zoom_range         = 0.2,
        horizontal_flip    = True,
        brightness_range   = [0.8, 1.2],
        fill_mode          = "nearest",
    )

    val_datagen = ImageDataGenerator(
        rescale          = 1.0 / 255,
        validation_split = CONFIG["val_split"],
    )

    train_gen = train_datagen.flow_from_directory(
        CONFIG["data_dir"],
        target_size = CONFIG["img_size"],
        batch_size  = CONFIG["batch_size"],
        class_mode  = "categorical",
        subset      = "training",
        seed        = CONFIG["seed"],
        shuffle     = True,
    )

    val_gen = val_datagen.flow_from_directory(
        CONFIG["data_dir"],
        target_size = CONFIG["img_size"],
        batch_size  = CONFIG["batch_size"],
        class_mode  = "categorical",
        subset      = "validation",
        seed        = CONFIG["seed"],
        shuffle     = False,
    )

    print(f"\n✅ Classes found  : {train_gen.num_classes}  (expected 38)")
    print(f"   Train samples  : {train_gen.samples:,}")
    print(f"   Val   samples  : {val_gen.samples:,}")
    print(f"\n   Sample class names:")
    for name in list(train_gen.class_indices.keys())[:5]:
        print(f"     • {name}")
    print()

    assert train_gen.num_classes == 38, \
        f"⚠️  Expected 38 classes, got {train_gen.num_classes}. Check DATA_DIR."

    return train_gen, val_gen


# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────
def build_model(num_classes: int):
    base_model = MobileNetV2(
        input_shape = (*CONFIG["img_size"], 3),
        include_top = False,
        weights     = "imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*CONFIG["img_size"], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="PlantDiseaseNet_MobileNetV2")
    return model, base_model


# ─────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────
def get_callbacks(phase: str):
    os.makedirs(f"logs/{phase}", exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            filepath       = f"models/best_{phase}.h5",
            monitor        = "val_accuracy",
            save_best_only = True,
            verbose        = 1,
        ),
        callbacks.EarlyStopping(
            monitor              = "val_loss",
            patience             = 5,
            restore_best_weights = True,
            verbose              = 1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.3,
            patience = 3,
            min_lr   = 1e-7,
            verbose  = 1,
        ),
        callbacks.TensorBoard(log_dir=f"logs/{phase}"),
    ]


# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────
def train():
    os.makedirs("models", exist_ok=True)

    train_gen, val_gen = build_data_generators()
    num_classes = train_gen.num_classes
    model, base_model = build_model(num_classes)
    model.summary()

    # Phase 1 — Warm-up (frozen backbone)
    print("\n" + "="*55)
    print("  PHASE 1 — Warm-up  (backbone frozen, 5 epochs)")
    print("="*55)
    model.compile(
        optimizer = optimizers.Adam(CONFIG["learning_rate"]),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    h1 = model.fit(
        train_gen,
        validation_data = val_gen,
        epochs          = CONFIG["epochs_warmup"],
        callbacks       = get_callbacks("warmup"),
    )

    # Phase 2 — Fine-tuning (unfreeze top 50 layers)
    print("\n" + "="*55)
    print("  PHASE 2 — Fine-tuning  (top 50 layers unfrozen)")
    print("="*55)
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer = optimizers.Adam(CONFIG["finetune_lr"]),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    h2 = model.fit(
        train_gen,
        validation_data = val_gen,
        epochs          = CONFIG["epochs_finetune"],
        callbacks       = get_callbacks("finetune"),
    )

    # Save model
    model.save(CONFIG["model_save_path"])
    print(f"\n✅ Model saved  →  {CONFIG['model_save_path']}")

    # Merge histories & save
    full_history = {
        k: h1.history.get(k, []) + h2.history.get(k, [])
        for k in h2.history
    }
    with open(CONFIG["history_path"], "w") as f:
        json.dump(full_history, f, indent=2)

    with open("models/class_indices.json", "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)
    print("✅ class_indices.json saved  →  models/class_indices.json")

    return model, full_history, val_gen


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate(model, val_gen):
    print("\n🔍 Evaluating on validation set ...")
    loss, acc = model.evaluate(val_gen, verbose=1)
    print(f"\n   Val Loss     : {loss:.4f}")
    print(f"   Val Accuracy : {acc * 100:.2f}%\n")

    val_gen.reset()
    y_pred = np.argmax(model.predict(val_gen, verbose=1), axis=1)
    y_true = val_gen.classes
    names  = list(val_gen.class_indices.keys())

    print("📊 Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=names))
    _plot_confusion_matrix(y_true, y_pred, names)


def _plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(22, 20))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.4, annot_kws={"size": 7},
    )
    plt.title("Confusion Matrix — PlantVillage 38 Classes", fontsize=14)
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.show()
    print("✅ Saved → models/confusion_matrix.png")


# ─────────────────────────────────────────────────────────────
# PLOT TRAINING CURVES
# ─────────────────────────────────────────────────────────────
def plot_history(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs     = range(1, len(history["accuracy"]) + 1)
    warmup_end = CONFIG["epochs_warmup"]

    for ax, (tk, vk), title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(epochs, history[tk], label="Train",      color="#2ecc71", linewidth=2)
        ax.plot(epochs, history[vk], label="Validation", color="#e74c3c", linewidth=2)
        ax.axvline(warmup_end, color="gray", linestyle="--",
                   label="Fine-tune starts", linewidth=1.5)
        ax.set_title(f"Model {title}", fontsize=13)
        ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle("PlantVillage — MobileNetV2 Training Curves", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("models/training_curves.png", dpi=150)
    plt.show()
    print("✅ Saved → models/training_curves.png")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, history, val_gen = train()
    plot_history(history)
    evaluate(model, val_gen)
