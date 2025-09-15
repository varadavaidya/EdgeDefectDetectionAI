import tensorflow as tf

# Load model
model = tf.keras.models.load_model("qc_model_tf.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("qc_model_tf.tflite", "wb") as f:
    f.write(tflite_model)

print("Exported qc_model_tf.tflite")
