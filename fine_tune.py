
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

DATA_DIR = Path("data/raw/latte-art/latte-art")

TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

MODEL_PATH = "models/best_model.keras"

Path("models").mkdir(exist_ok=True)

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
# 3. LOAD EXISTING MODEL
# ==========================================

print("\nLoading pretrained classification model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# ==========================================
# 4. UNFREEZE MOBILENETV2
# ==========================================

print("\nPreparing MobileNetV2 for fine-tuning...")

base_model = model.get_layer("mobilenetv2_1.00_224")

# First, enable training for MobileNetV2
base_model.trainable = True

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze only the last 30 layers
for layer in base_model.layers[-30:]:
    layer.trainable = True

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("\nFine-tuning configuration:")
print("Total MobileNetV2 layers:", len(base_model.layers))

print(
    "Trainable layers:",
    sum(layer.trainable for layer in base_model.layers)
)

print(
    "Trainable parameters:",
    sum(
        tf.size(v).numpy()
        for v in model.trainable_variables
    )
)

# ==========================================
# 5. COMPILE WITH LOW LEARNING RATE
# ==========================================

print("\nCompiling fine-tuned model...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ==========================================
# 6. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_fine_tuned_model.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

# ==========================================
# 7. FINE-TUNE MODEL
# ==========================================

print("\nStarting fine-tuning...\n")

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 8. EVALUATE FINE-TUNED MODEL
# ==========================================

print("\nLoading best fine-tuned model...")

best_model = tf.keras.models.load_model(
    "models/best_fine_tuned_model.keras"
)

print("\nEvaluating on test dataset...")

test_loss, test_accuracy = best_model.evaluate(test_ds)

print("\n========== FINE-TUNING RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 9. SAVE FINAL MODEL
# ==========================================

best_model.save("models/latte_art_fine_tuned.keras")

print("\nFine-tuned model saved successfully!")

# ==========================================
# 10. VISUALIZE TRAINING RESULTS
# ==========================================

plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)

plt.plot(
    history.history["accuracy"],
    label="Training"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation"
)

plt.title("Fine-tuned Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# Loss
plt.subplot(1, 2, 2)

plt.plot(
    history.history["loss"],
    label="Training"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title("Fine-tuned Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    "models/fine_tuning_results.png",
    dpi=150
)

plt.show()

print("\nFine-tuning completed!")
