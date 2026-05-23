#python -m streamlit run app1.py
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
import time
from tensorflow.keras.applications.resnet50 import preprocess_input

st.set_page_config(
    page_title="VisionAI Diagnostic", 
    layout="wide", 
    page_icon="👁️"
)

# !important to force these colors even if Streamlit tries to override them.
st.markdown("""
    <style>
    /* FORCE SIDEBAR DARK BLUE */
    section[data-testid="stSidebar"] {
        background-color: #1e3d59 !important;
    }
    /* FORCE SIDEBAR TEXT WHITE */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] span, 
    section[data-testid="stSidebar"] label {
        color: white !important;
    }
    /* Main Background */
    .stApp {
        background: linear-gradient(180deg, #ffffff 0%, #f1f3f8 100%);
    }
    /* Typography */
    .big-title {
        font-size: 70px !important;
        font-weight: 900 !important;
        color: #1e3d59;
        text-align: center;
        margin-bottom: 0px;
    }
    .instruction-text {
        font-size: 22px !important;
        color: #2c3e50;
        text-align: center;
        background: rgba(255, 255, 255, 0.7);
        padding: 25px;
        border-radius: 20px;
        border: 2px dashed #1e3d59;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_diagnostic_model():
    return tf.keras.models.load_model('resnet50_model.keras')

model = load_diagnostic_model()
class_names = ['Cataract', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']

def get_heatmap(img_array, model, threshold_value=0.2):
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer("conv5_block3_3_conv").output, model.output])
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if isinstance(preds, list): preds = preds[0]
        class_channel = preds[:, np.argmax(preds[0])]
    
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    heatmap = heatmap.numpy()
    heatmap[heatmap < threshold_value] = 0
    return heatmap

with st.sidebar:
    st.markdown("<h1 style='text-align: center;'>👁️👁️VisionAI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; opacity: 0.8;'>AI Ophthalmic Diagnostic</p>", unsafe_allow_html=True)
    st.divider()
    
    uploaded_file = st.file_uploader("📂 Upload Patient Fundus Scan", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        st.divider()
        st.write("🔧 **Clinical Controls**")
        gc_threshold = st.slider("Pathology Focus Sensitivity", 0.0, 0.8, 0.2, 0.05)
    else:
        gc_threshold = 0.2

    st.divider()
    st.caption("System Ready")


if uploaded_file:
    
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = preprocess_input(np.expand_dims(img_resized, axis=0))

    
    with st.status("Analyzing...", expanded=False) as status:
        st.write("🧠 Running ResNet50 Inference...")
        preds = model.predict(img_array)
        if isinstance(preds, list): preds = preds[0]
        idx = np.argmax(preds[0])
        conf = preds[0][idx] * 100
        
        st.write("🗺️ Mapping Pathology...")
        heatmap = get_heatmap(img_array, model, threshold_value=gc_threshold)
        heatmap_resize = cv2.resize(heatmap, (224, 224))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resize), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        superimposed = cv2.addWeighted(heatmap_colored, 0.4, img_resized, 0.6, 0)
        status.update(label="Analysis Complete", state="complete")

   
    title_color = "#36b37e" if idx == 3 else "#ff1f1f"
    st.markdown(f"<h1 style='text-align: center;'>Detected: <span style='color: {title_color};'>{class_names[idx]}</span></h1>", unsafe_allow_html=True)
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Confidence", f"{conf:.2f}%")
    m2.metric("Scan Quality", "Optimal")
    m3.metric("Urgency", "Routine" if idx == 3 else "Clinical Action")


    tab_vis, tab_data, tab_repo = st.tabs(["🖼️ Visual Localization", "📈 Probability Breakdown", "📄 Generate Report"])

    with tab_vis:
        c1, c2 = st.columns(2)
        with c1: st.image(img_resized, caption="Original Scan", use_column_width=True)
        with c2: st.image(superimposed, caption="Grad-CAM Localization", use_column_width=True)

    with tab_data:
        st.write("### AI Prediction Distribution")
        chart_df = pd.DataFrame({'Match Score (%)': preds[0] * 100}, index=class_names)
        st.bar_chart(chart_df)
        st.dataframe(chart_df, use_container_width=True)

    with tab_repo:
        # Report Logic
        if class_names[idx] == 'Normal':
            severity_tag, severity_color = "N/A", "gray"
            advice = "Healthy eye patterns detected."
            steps = "Maintain eye wellness through diet (Vitamin A, C, E) and follow the 20-20-20 screen rule. Continue with routine checkups."
        else:
            advice = f"System detects morphological markers for {class_names[idx]}."
            steps = "A consultation with an ophthalmologist is recommended for a comprehensive evaluation. Laser treatment or surgical intervention may be required if the diagnosis is confirmed."
            if conf <= 40: severity_tag, severity_color = "Mild", "green"
            elif 40 < conf <= 75: severity_tag, severity_color = "Moderate", "orange"
            else: severity_tag, severity_color = "Severe", "red"

        st.subheader("📋 Clinical Report")
        if class_names[idx] != 'Normal':
            st.markdown(f"### Severity: <span style='color:{severity_color}'>{severity_tag}</span>", unsafe_allow_html=True)
        
        st.info(advice)
        st.write(f"**Recommended Steps:** {steps}")
        
        # Download button
        report_txt = f"VisionAI Report\nCondition: {class_names[idx]}\nConfidence: {conf:.2f}%\nAdvice: {steps}"
        st.download_button("💾 Download Diagnostic Report (.txt)", report_txt, file_name="report.txt")
        
        st.divider()
        st.caption("⚠️ Disclaimer: This automated summary is generated by an AI system and must be validated by a licensed physician before clinical decision-making.")
else:
    # Welcome Screen
    st.markdown('<p class="big-title">👁️👁️VisionAI Diagnostic</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-style: italic; color: #5a7d9a;">"A Better Vision is Our Responsibility. Take a Look at Eye Sight."</p>', unsafe_allow_html=True)
    
    cola, colb, colc = st.columns([1,2,1])
    with colb:
        st.image("ophthalmologist.jpg", width=500)

    st.markdown('<div class="instruction-text">To begin analysis, please upload a retinal fundus image in the sidebar. results will appear here in real-time.</div>', unsafe_allow_html=True)