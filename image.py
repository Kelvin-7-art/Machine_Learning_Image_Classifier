import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.preprocessing import image
from PIL import Image

st.title("🖊️ Handwritten Digit Recognition (MNIST CNN)")

# -------------------
# Load MNIST dataset
# -------------------
st.header("1. Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preview dataset shape
st.write("Training data shape:", x_train.shape)
st.write("Testing data shape:", x_test.shape)

# Preview sample image
image_index = st.slider("Select an MNIST sample index", 0, 59999, 333)
st.write("True Label:", y_train[image_index])
st.image(x_train[image_index], caption=f"MNIST Digit: {y_train[image_index]}", use_container_width=False)

# -------------------
# Preprocessing
# -------------------
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype('float32') / 255
x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype('float32') / 255
input_shape = (28, 28, 1)

# -------------------
# Build Model
# -------------------
st.header("2. Building CNN Model")
model = Sequential([
    Conv2D(28, kernel_size=(3,3), input_shape=input_shape, activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(10, activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# -------------------
# Train Model
# -------------------
if st.button("🚀 Train Model"):
    with st.spinner("Training model... this may take a few minutes"):
        history = model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
    st.success("Model trained!")

    st.line_chart(history.history["accuracy"])
    st.line_chart(history.history["val_accuracy"])

# -------------------
# Evaluate Model
# -------------------
if st.button("📊 Evaluate Model"):
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    st.write(f"Test Accuracy: {acc:.4f}")

# -------------------
# Test Prediction on MNIST test set
# -------------------
st.header("3. Test Prediction on MNIST Data")
test_index = st.slider("Select test index", 0, 9999, 1234)
st.image(x_test[test_index].reshape(28,28), caption="MNIST Test Sample", use_container_width=False)
pred = model.predict(x_test[test_index].reshape(1, 28, 28, 1), verbose=0)
st.write("Predicted Label:", np.argmax(pred))

# -------------------
# Upload Custom Image
# -------------------
st.header("4. Upload Your Own Handwritten Digit")
uploaded_file = st.file_uploader("Upload an image (digit, .png/.jpg)", type=["png","jpg","jpeg"])

if uploaded_file is not None:
    # Load uploaded image
    pil_img = Image.open(uploaded_file).convert("L")  # grayscale
    pil_img = pil_img.resize((28,28))                # resize
    img_array = np.array(pil_img)

    # Normalize and invert (MNIST is white on black)
    img_array = 1 - (img_array.astype("float32") / 255.0)

    st.image(img_array, caption="Processed Digit", use_container_width=False, clamp=True)

    # Reshape for model
    img_array = img_array.reshape(1,28,28,1)

    pred = model.predict(img_array, verbose=0)
    st.write("Predicted Digit:", np.argmax(pred))
