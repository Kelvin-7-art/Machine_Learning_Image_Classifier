import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from PIL import Image

st.title("🖊️ Handwritten Digit Recognition (MNIST CNN)")

# Load MNIST dataset
@st.cache_data
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    return x_train, y_train, x_test, y_test

x_train, y_train, x_test, y_test = load_data()

# Build and compile CNN model
@st.cache_resource
def build_model():
    model = Sequential([
        Conv2D(28, (3,3), activation="relu", input_shape=(28,28,1)),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=1, verbose=0)  # Train 1 epoch for speed
    return model

model = build_model()

st.subheader("Upload a handwritten digit (.png/.jpg)")

uploaded_file = st.file_uploader("", type=["png", "jpg", "jpeg"])
if uploaded_file:
    # Load image with PIL and convert to grayscale 28x28
    img = Image.open(uploaded_file).convert("L").resize((28,28))
    img_array = 1 - (np.array(img).astype("float32") / 255.0)
    
    st.image(img_array, caption="Processed Digit", use_column_width=False)
    
    # Predict digit
    pred = model.predict(img_array.reshape(1,28,28,1), verbose=0)
    st.success(f"Predicted Digit: {np.argmax(pred)}")
