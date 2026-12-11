
import tensorflow as tf
import numpy as np

original = tf.keras.models.load_model(
    "models/best_model.keras"
)

fine_tuned = tf.keras.models.load_model(
    "models/latte_art_fine_tuned.keras"
)

print("\nWEIGHT COMPARISON")
print("=" * 50)

for layer_name in [
    "mobilenetv2_1.00_224",
    "dense"
]:

    w1 = original.get_layer(layer_name).get_weights()
    w2 = fine_tuned.get_layer(layer_name).get_weights()

    print(f"\nLayer: {layer_name}")

    for i, (a, b) in enumerate(zip(w1, w2)):

        difference = np.mean(np.abs(a - b))

        print(
            f"Weight {i}: "
            f"Mean absolute difference = {difference:.10f}"
        )
