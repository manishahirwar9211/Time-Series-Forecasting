# import streamlit as st
# import numpy as np
# import onnxruntime as ort
# import matplotlib.pyplot as plt

# # 1. Page Configuration (UI Setup)
# st.set_page_config(page_title="Time Series LSTM Predictor", page_icon="📈", layout="centered")

# st.title("📈 Time Series Forecasting")
# st.write("Pichle 10 dino ka data enter kijiye aur agle din ka prediction live dekhiye!")

# # 2. Load ONNX Model Securely
# @st.cache_resource  # Isse model baar-baar reload nahi hoga aur app fast chalegi
# def load_onnx_model():
#     try:
#         # Aapke model ka conversion functional wrapper se hua hai, isliye input_layer dhyan se select hoga
#         session = ort.InferenceSession("my_lstm_model.onnx")
#         input_name = session.get_inputs()[0].name
#         output_name = session.get_outputs()[0].name
#         return session, input_name, output_name
#     except Exception as e:
#         st.error(f"❌ ONNX Model load karne mein dikkat aayi: {e}")
#         return None, None, None

# session, input_name, output_name = load_onnx_model()

# # 3. Streamlit Interface par User Input Lena (10 Steps)
# st.subheader("📋 Enter Past 10 Days Values")

# # Default values jo ek sine wave ka sequence follow karti hain
# default_values = [0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.70, 0.50, 0.30, 0.10]
# user_sequence = []

# # 2 columns banayein taaki inputs screen par clean aur professional dikhein
# col1, col2 = st.columns(2)

# for i in range(10):
#     if i < 5:
#         with col1:
#             val = st.number_input(f"Day {i+1} Value", value=default_values[i], step=0.01, key=f"day_{i}")
#     else:
#         with col2:
#             val = st.number_input(f"Day {i+1} Value", value=default_values[i], step=0.01, key=f"day_{i}")
#     user_sequence.append(val)

# # 4. Predict Button aur Inference Logic
# if st.button("🔮 Predict Next Day Value", type="primary"):
#     if session is not None:
#         try:
#             # Data ko LSTM ke input shape mein badalna: [batch_size, time_steps, features] -> [1, 10, 1]
#             input_data = np.array(user_sequence, dtype=np.float32).reshape(1, 10, 1)
            
#             # ONNX Runtime se forward pass (prediction) chalayein
#             raw_prediction = session.run([output_name], {input_name: input_data})
#             final_output = float(raw_prediction[0])
            
#             # Output ko screen par highlight karke dikhana
#             st.success(f"### 🎉 Next Day Prediction: **{final_output:.4f}**")
            
#             # 5. Live Graph Plotting using Matplotlib
#             st.subheader("📊 Data Visualization Graph")
            
#             fig, ax = plt.subplots(figsize=(8, 4))
            
#             # User ke past 10 days ke data ko blue line se dikhayein
#             ax.plot(range(1, 11), user_sequence, label="Past Data (Your Input)", marker='o', color='blue', linewidth=2)
            
#             # Predicted Day 11 data ko red dot aur dotted line se jodna
#             ax.scatter(11, final_output, label="Predicted Day 11", color='red', s=150, zorder=5)
#             ax.plot([10, 11], [user_sequence[-1], final_output], color='red', linestyle='--', linewidth=2)
            
#             ax.set_xticks(range(1, 12))
#             ax.set_xticklabels([f"D{i}" for i in range(1, 11)] + ["D11 (Pred)"], rotation=0)
#             ax.set_ylabel("Values")
#             ax.legend()
#             ax.grid(True, linestyle='--', alpha=0.5)
            
#             # Graph ko Streamlit Web UI par display karein
#             st.pyplot(fig)
            
#         except Exception as inference_error:
#             st.error(f"❌ Prediction run karne mein error aaya: {inference_error}")
#     else:
#         st.error("Model successfully loaded nahi hai. Kripya file check karein!")

















import streamlit as st
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

# 1. Page Configuration (UI Setup)
st.set_page_config(page_title="Time Series LSTM Predictor", page_icon="📈", layout="centered")

st.title("📈 Time Series Forecasting using LSTM & ONNX")
st.write("Pichle 10 dino ka data enter kijiye aur agle din ka prediction live dekhiye!")

# 2. Load ONNX Model Securely
@st.cache_resource  # Isse model baar-baar reload nahi hoga aur app fast chalegi
def load_onnx_model():
    try:
        session = ort.InferenceSession("my_lstm_model.onnx")
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        return session, input_name, output_name
    except Exception as e:
        st.error(f"❌ ONNX Model load karne mein dikkat aayi: {e}")
        return None, None, None

session, input_name, output_name = load_onnx_model()

# 3. Streamlit Interface par User Input Lena (10 Steps)
st.subheader("📋 Enter Past 10 Days Values")

# Default values jo ek sine wave ka sequence follow karti hain
default_values = [0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.70, 0.50, 0.30, 0.10]
user_sequence = []

# 2 columns banayein taaki inputs screen par clean aur professional dikhein
col1, col2 = st.columns(2)

for i in range(10):
    if i < 5:
        with col1:
            val = st.number_input(f"Day {i+1} Value", value=default_values[i], step=0.01, key=f"day_{i}")
    else:
        with col2:
            val = st.number_input(f"Day {i+1} Value", value=default_values[i], step=0.01, key=f"day_{i}")
    user_sequence.append(val)

# 4. Predict Button aur Inference Logic
if st.button("🔮 Predict Next Day Value", type="primary"):
    if session is not None:
        try:
            # Data ko LSTM ke input shape mein badalna: [batch_size, time_steps, features]
            input_data = np.array(user_sequence, dtype=np.float32).reshape(1, 10, 1)
            
            # ONNX Runtime se forward pass (prediction) chalayein
            raw_prediction = session.run([output_name], {input_name: input_data})
            
            # --- FIXED SECTION: Array to Scalar Conversion ---
            prediction_array = np.array(raw_prediction)
            final_output = float(prediction_array.flatten()[0])
            # -------------------------------------------------
            
            # Output ko screen par highlight karke dikhana
            st.success(f"### 🎉 Next Day Prediction: **{final_output:.4f}**")
            
            # 5. Live Graph Plotting using Matplotlib
            st.subheader("📊 Data Visualization Graph")
            
            fig, ax = plt.subplots(figsize=(8, 4))
            
            # User ke past 10 days ke data ko blue line se dikhayein
            ax.plot(range(1, 11), user_sequence, label="Past Data (Your Input)", marker='o', color='blue', linewidth=2)
            
            # Predicted Day 11 data ko red dot aur dotted line se jodna
            ax.scatter(11, final_output, label="Predicted Day 11", color='red', s=150, zorder=5)
            ax.plot([10, 11], [user_sequence[-1], final_output], color='red', linestyle='--', linewidth=2)
            
            ax.set_xticks(range(1, 12))
            ax.set_xticklabels([f"D{i}" for i in range(1, 11)] + ["D11 (Pred)"], rotation=0)
            ax.set_ylabel("Values")
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.5)
            
            # Graph ko Streamlit Web UI par display karein
            st.pyplot(fig)
            
        except Exception as inference_error:
            st.error(f"❌ Prediction run karne mein error aaya: {inference_error}")
    else:
        st.error("Model successfully loaded nahi hai. Kripya file check karein!")
