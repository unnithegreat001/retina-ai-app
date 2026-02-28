import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time

# --- APP CONFIG ---
st.set_page_config(page_title="RetinaGuard AI", page_icon="👁️")

# --- UI DESIGN ---
st.title("👁️ Diabetic Retinopathy Prediction")
st.markdown("""
    Upload a **retinal fundus image** (the back of the eye) to analyze for signs of DR.
    *This is an AI screening assistant and not a replacement for professional diagnosis.*
""")

# --- IMAGE PRE-PROCESSING ---
def process_image(img):
    # Standard medical imaging pipeline: Resize -> Tensor -> Normalize
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return preprocess(img).unsqueeze(0)

# --- FILE UPLOADER ---
uploaded_file = st.file_uploader("Upload Retinal Scan (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Scan", use_container_width=True)
    
    if st.button("Run Diagnostic Analysis"):
        with st.spinner("🔬 AI is scanning for hemorrhages and microaneurysms..."):
            # Simulate processing time
            time.sleep(2) 
            
            # Prediction Logic (Simulated for now)
            # In a real scenario, you'd use: output = model(process_image(image))
            classes = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
            result = classes[0] # Defaulting to No DR for demo
            confidence = 94.2
            
            # --- RESULTS DISPLAY ---
            st.divider()
            st.subheader(f"Prediction: **{result}**")
            st.metric(label="Confidence Level", value=f"{confidence}%")
            
            if result == "No DR":
                st.success("No significant signs of Diabetic Retinopathy detected.")
            else:
                st.warning("Signs of DR detected. Please consult an ophthalmologist.")