# app.py
# ----------------------------------------------
# 🎓 Student Score Predictor using ANN + Streamlit
# Single file project (Train + Predict + UI)
# ----------------------------------------------

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ----------------------------------------------
# 1️⃣ Title and Description
# ----------------------------------------------
st.title("🎓 Student Score Predictor (ANN + Streamlit)")
st.write("This app uses an Artificial Neural Network (ANN) model to predict a student's final exam score.")

# ----------------------------------------------
# 2️⃣ Create or Load Sample Data
# ----------------------------------------------
st.subheader("📊 Auto-generated Training Data")
st.write("We are generating random sample data with features: Hours Studied, Attendance, and Previous Score.")

np.random.seed(42)
hours = np.random.randint(1, 10, 50)
attendance = np.random.randint(50, 100, 50)
previous_score = np.random.randint(40, 95, 50)

# Create a final score based on a simple relation
final_score = hours * 5 + attendance * 0.3 + previous_score * 0.4 + np.random.randint(0, 5, 50)

data = pd.DataFrame({
    "Hours": hours,
    "Attendance": attendance,
    "Previous_Score": previous_score,
    "Final_Score": final_score
})

st.dataframe(data.head())

# ----------------------------------------------
# 3️⃣ Split + Scale data
# ----------------------------------------------
X = data[["Hours", "Attendance", "Previous_Score"]]
y = data["Final_Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------
# 4️⃣ Build & Train ANN model
# ----------------------------------------------
st.subheader("⚙️ Model Training")

model = Sequential([
    Dense(8, activation='relu', input_shape=(3,)),  # Input + hidden layer
    Dense(4, activation='relu'),
    Dense(1)  # Output layer (for regression)
])

# Compile model with optimizer and loss
model.compile(optimizer=Adam(0.01), loss='mse', metrics=['mae'])

# Train model
history = model.fit(X_train_scaled, y_train, epochs=50, verbose=0, validation_data=(X_test_scaled, y_test))

st.success("✅ Model training complete!")

# ----------------------------------------------
# 5️⃣ Plot training performance
# ----------------------------------------------
fig, ax = plt.subplots()
ax.plot(history.history['loss'], label='Training Loss')
ax.plot(history.history['val_loss'], label='Validation Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (MSE)')
ax.legend()
st.pyplot(fig)

# ----------------------------------------------
# 6️⃣ Take user input for prediction
# ----------------------------------------------
st.subheader("🔮 Predict Student Score")

hours_input = st.number_input("Hours Studied per week:", min_value=1.0, max_value=15.0, value=5.0)
attendance_input = st.number_input("Attendance (%):", min_value=50.0, max_value=100.0, value=80.0)
previous_input = st.number_input("Previous Score:", min_value=0.0, max_value=100.0, value=70.0)

if st.button("Predict Final Score"):
    input_data = np.array([[hours_input, attendance_input, previous_input]])
    scaled_input = scaler.transform(input_data)
    pred = model.predict(scaled_input)[0][0]
    st.success(f"Predicted Final Score: {pred:.2f} / 100")
    st.write("💡 Tip: Higher study hours and attendance improve performance!")

# ----------------------------------------------
# 7️⃣ Evaluate model
# ----------------------------------------------
loss, mae = model.evaluate(X_test_scaled, y_test, verbose=0)
st.info(f"📉 Test Mean Absolute Error (MAE): {mae:.2f}")
