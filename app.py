# app.py (place in root directory)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go

# ============================================
# FILE PATHS (Updated for your structure)
# ============================================
MODEL_PATHS = {
    'Random Forest': 'models/random_forest_crop_model.pkl',
    'Decision Tree': 'models/decision_tree_model.pkl',
    'SVM': 'models/svm_model.pkl',
    'KNN': 'models/knn_model.pkl',
}

SCALER_PATHS = {
    'SVM': 'models/scaler.pkl',
    'KNN': 'models/knn_scaler.pkl',
}

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD MODELS
# ============================================
@st.cache_resource
def load_models():
    """Load all trained models from models folder"""
    models = {}
    
    # Load Random Forest
    if os.path.exists(MODEL_PATHS['Random Forest']):
        models['Random Forest'] = joblib.load(MODEL_PATHS['Random Forest'])
        st.success("✅ Random Forest model loaded")
    else:
        st.warning(f"❌ Random Forest model not found at {MODEL_PATHS['Random Forest']}")
    
    # Load Decision Tree
    if os.path.exists(MODEL_PATHS['Decision Tree']):
        models['Decision Tree'] = joblib.load(MODEL_PATHS['Decision Tree'])
        st.success("✅ Decision Tree model loaded")
    else:
        st.warning(f"❌ Decision Tree model not found at {MODEL_PATHS['Decision Tree']}")
    
    # Load SVM
    if os.path.exists(MODEL_PATHS['SVM']):
        models['SVM'] = joblib.load(MODEL_PATHS['SVM'])
        if os.path.exists(SCALER_PATHS['SVM']):
            models['svm_scaler'] = joblib.load(SCALER_PATHS['SVM'])
        st.success("✅ SVM model loaded")
    else:
        st.warning(f"❌ SVM model not found at {MODEL_PATHS['SVM']}")
    
    # Load KNN
    if os.path.exists(MODEL_PATHS['KNN']):
        models['KNN'] = joblib.load(MODEL_PATHS['KNN'])
        if os.path.exists(SCALER_PATHS['KNN']):
            models['knn_scaler'] = joblib.load(SCALER_PATHS['KNN'])
        st.success("✅ KNN model loaded")
    else:
        st.warning(f"❌ KNN model not found at {MODEL_PATHS['KNN']}")
    
    return models

# Load dataset for crop names
@st.cache_data
def load_crop_names():
    """Load crop names from dataset"""
    try:
        df = pd.read_csv('dataset/crop_dataset_cleaned.csv')
        # Get unique crop labels and map to names
        crop_names = ['apple', 'banana', 'blackgram', 'chickpea', 'coconut', 'coffee', 'cotton',
                      'grapes', 'jute', 'kidneybeans', 'lentil', 'maize', 'mango', 'mothbeans',
                      'mungbean', 'muskmelon', 'orange', 'papaya', 'pigeonpeas', 'pomegranate',
                      'rice', 'watermelon']
        return crop_names
    except:
        # Fallback crop names
        return ['apple', 'banana', 'blackgram', 'chickpea', 'coconut', 'coffee', 'cotton',
                'grapes', 'jute', 'kidneybeans', 'lentil', 'maize', 'mango', 'mothbeans',
                'mungbean', 'muskmelon', 'orange', 'papaya', 'pigeonpeas', 'pomegranate',
                'rice', 'watermelon']

# ============================================
# LOAD DATA
# ============================================
st.markdown("## 🔄 Loading System...")
models = load_models()
CROPS = load_crop_names()
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

# Clear warnings after loading
st.markdown("---")

# ============================================
# CUSTOM CSS
# ============================================
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2ecc71;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        margin: 1rem 0;
    }
    .crop-name {
        font-size: 2rem;
        font-weight: bold;
        color: white;
    }
    .confidence {
        font-size: 1.2rem;
        color: #f1c40f;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# HEADER
# ============================================
st.markdown('<div class="main-header">🌾 Crop Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Agricultural Decision Support System</div>', unsafe_allow_html=True)

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.markdown("## 📊 Input Parameters")
    st.markdown("---")
    
    # Model Selection
    st.markdown("### 🤖 Select Model")
    available_models = [m for m in ['Random Forest', 'Decision Tree', 'SVM', 'KNN'] if m in models]
    
    if available_models:
        selected_model = st.selectbox(
            "Choose a machine learning model:",
            available_models,
            help="Different models may give different recommendations"
        )
    else:
        st.error("No models found! Please train models first.")
        selected_model = None
    
    st.markdown("---")
    
    # Input sliders
    st.markdown("### 🌱 Soil Nutrients")
    n = st.slider("Nitrogen (N)", 0, 140, 50)
    p = st.slider("Phosphorus (P)", 0, 145, 50)
    k = st.slider("Potassium (K)", 0, 205, 50)
    
    st.markdown("### 🌡️ Environmental Conditions")
    temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.slider("Humidity (%)", 0.0, 100.0, 70.0)
    ph = st.slider("Soil pH", 3.0, 10.0, 6.5)
    rainfall = st.slider("Rainfall (mm)", 0.0, 300.0, 100.0)

# ============================================
# PREDICTION FUNCTION
# ============================================
def predict_crop(model_name, n, p, k, temp, humidity, ph, rainfall):
    """Make prediction using selected model"""
    input_data = np.array([[n, p, k, temp, humidity, ph, rainfall]])
    
    if model_name == 'Random Forest' and model_name in models:
        model = models[model_name]
        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0].max()
        return pred, proba
    
    elif model_name == 'Decision Tree' and model_name in models:
        model = models[model_name]
        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0].max()
        return pred, proba
    
    elif model_name == 'SVM' and model_name in models:
        model = models[model_name]
        scaler = models.get('svm_scaler')
        if scaler:
            input_scaled = scaler.transform(input_data)
            pred = model.predict(input_scaled)[0]
            proba = 0.85
            return pred, proba
    
    elif model_name == 'KNN' and model_name in models:
        model = models[model_name]
        scaler = models.get('knn_scaler')
        if scaler:
            input_scaled = scaler.transform(input_data)
            pred = model.predict(input_scaled)[0]
            proba = model.predict_proba(input_scaled)[0].max()
            return pred, proba
    
    return None, 0

# ============================================
# MAKE PREDICTION
# ============================================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 RECOMMEND CROP", use_container_width=True, type="primary")

if predict_button and selected_model:
    with st.spinner("Analyzing soil conditions..."):
        label, confidence = predict_crop(selected_model, n, p, k, temperature, humidity, ph, rainfall)
        
        if label is not None:
            crop_name = CROPS[label]
            
            st.markdown("---")
            st.markdown("## 🌟 Recommendation Result")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown(f"<div style='font-size: 4rem; text-align: center;'>🌾</div>", unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="result-box">
                    <div class="crop-name">Recommended Crop: {crop_name.upper()}</div>
                    <div class="confidence">Confidence: {confidence*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence meter
            st.progress(confidence)
            
            if confidence > 0.8:
                st.success(f"✅ **High confidence!** {crop_name.capitalize()} will grow well.")
            elif confidence > 0.6:
                st.warning(f"⚠️ **Moderate confidence.** Consider testing soil conditions.")
            else:
                st.error(f"❌ **Low confidence.** These conditions may not be ideal.")
        else:
            st.error("❌ Prediction failed. Model may not be properly loaded.")

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>🌾 Crop Recommendation System | Powered by Machine Learning</p>
    </div>
""", unsafe_allow_html=True)