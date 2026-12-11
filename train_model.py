
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 35
SEED = 42

INITIAL_LR = 0.001
FINE_TUNE_LR = 0.00001

DATA_DIR = Path("data/raw/latte-art/latte-art")

TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

Path("models").mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["heart", "rosetta"],
    shuffle=True,
    seed=SEED
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["heart", "rosetta"],
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["heart", "rosetta"],
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
valid_ds = valid_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
])

# ==========================================
# 4. LOAD MOBILENETV2
# ==========================================

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ==========================================
# 5. BUILD MODEL
# ==========================================

inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = tf.keras.layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# ==========================================
# 6. CALLBACKS
# ==========================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_model_v3.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ==========================================
# 7. STAGE 1: FEATURE EXTRACTION
# ==========================================

print("\n" + "=" * 50)
print("STAGE 1: FEATURE EXTRACTION")
print("=" * 50)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LR
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_1 = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=15,
    callbacks=callbacks
)

# ==========================================
# 8. STAGE 2: FINE-TUNING
# ==========================================

print("\n" + "=" * 50)
print("STAGE 2: FINE-TUNING")
print("=" * 50)

base_model.trainable = True

# Freeze all but the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("\nTrainable base-model layers:")

for layer in base_model.layers:
    if layer.trainable:
        print(layer.name)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_TUNE_LR
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history_2 = model.fit(
    train_ds,
    validation_data=valid_ds,
    initial_epoch=len(history_1.history["loss"]),
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 9. LOAD BEST CHECKPOINT
# ==========================================

print("\nLoading best checkpoint...")

best_model = tf.keras.models.load_model(
    "models/best_model_v3.keras"
)

# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

print("\n" + "=" * 55)
print("FINAL TEST EVALUATION")
print("=" * 55)

test_loss, test_accuracy = best_model.evaluate(test_ds)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
])

predictions = best_model.predict(test_ds)
y_pred = (predictions.ravel() >= 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Heart", "Rosetta"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# ==========================================
# 12. SAVE FINAL MODEL
# ==========================================

best_model.save("models/latte_art_model_v3.keras")

print("\nBest model saved successfully!")

# ==========================================
# 13. VISUALIZE TRAINING
# ==========================================

acc = history_1.history["accuracy"] + history_2.history["accuracy"]
val_acc = history_1.history["val_accuracy"] + history_2.history["val_accuracy"]

loss = history_1.history["loss"] + history_2.history["loss"]
val_loss = history_1.history["val_loss"] + history_2.history["val_loss"]

fine_tune_start = len(history_1.history["accuracy"])

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)

plt.plot(acc, label="Training")
plt.plot(val_acc, label="Validation")

plt.axvline(
    x=fine_tune_start,
    linestyle="--",
    label="Fine-tuning starts"
)

plt.title("Training and Fine-tuning Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)

plt.plot(loss, label="Training")
plt.plot(val_loss, label="Validation")

plt.axvline(
    x=fine_tune_start,
    linestyle="--",
    label="Fine-tuning starts"
)

plt.title("Training and Fine-tuning Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "models/training_results_v3.png",
    dpi=150
)

plt.show()

print("\n" + "=" * 55)
print("TRAINING COMPLETED!")
print("=" * 55)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print("Best checkpoint: models/best_model_v3.keras")
print("Final model: models/latte_art_model_v3.keras")
