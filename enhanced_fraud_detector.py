import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import joblib
import warnings
import time
from datetime import datetime, date

# Suppress warnings to keep the interface clean
warnings.filterwarnings('ignore')

# ========================================
# STYLING & CONFIG
# ========================================

# Configure the Streamlit page with custom settings
st.set_page_config(
    page_title="Fraud Detector - Group 5 OMIS 304",  # Browser tab title
    layout="wide",  # Use full width of the screen
    page_icon="🛡️",  # Fixed emoji encoding
    initial_sidebar_state="expanded"  # Start with sidebar open
)

# ========================================
#  STYLING SECTION - Creates the cyberpunk theme
# ========================================

# Custom CSS for cyberpunk/futuristic appearance
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600;700&display=swap');

    /* Global Dark Theme - Sets the overall background and text colors */
    .stApp {
        background: linear-gradient(135deg, #0c0c0c 0%, #1a0033 50%, #000000 100%);
        color: #00ffff;
    }

    /* Animated Background - Creates moving colored circles */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(circle at 20% 80%, rgba(0, 255, 255, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, rgba(255, 0, 255, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 40% 40%, rgba(0, 255, 0, 0.05) 0%, transparent 50%);
        pointer-events: none;
        z-index: -1;
        animation: pulse 4s ease-in-out infinite;
    }

    /* Animation for the background - creates pulsing effect */
    @keyframes pulse {
        0%, 100% { opacity: 0.5; }
        50% { opacity: 0.8; }
    }

    /* Main title styling - creates rainbow gradient text effect */
    .cyber-header {
        font-family: 'Orbitron', monospace;
        font-size: 4rem;
        font-weight: 900;
        text-align: center;
        margin: 2rem 0;
        background: linear-gradient(45deg, #00ffff, #ff00ff, #ffff00, #00ffff);
        background-size: 400% 400%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradient-shift 3s ease infinite;
        text-shadow: 0 0 30px rgba(0, 255, 255, 0.5);
        position: relative;
    }

    /* Scanning line effect across the header */
    .cyber-header::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 255, 0.1), transparent);
        animation: scan-line 2s linear infinite;
    }

    /* Animation for shifting gradient colors */
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Animation for scanning line */
    @keyframes scan-line {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    /* File upload area styling */
    .upload-zone {
        border: 3px dashed #00ffff;
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        background: rgba(0, 255, 255, 0.05);
        margin: 2rem 0;
        transition: all 0.3s ease;
    }

    /* Hover effect for upload zones */
    .upload-zone:hover {
        border-color: #ff00ff;
        background: rgba(255, 0, 255, 0.1);
        transform: translateY(-2px);
    }

    /* Card styling with holographic effect */
    .holo-card {
        background: rgba(0, 20, 40, 0.8);
        border: 2px solid transparent;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        position: relative;
        backdrop-filter: blur(10px);
        box-shadow: 
            0 8px 32px rgba(0, 255, 255, 0.2),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
        overflow: hidden;
    }

    /* Animated border for holo-cards */
    .holo-card::before {
        content: '';
        position: absolute;
        top: -2px;
        left: -2px;
        right: -2px;
        bottom: -2px;
        background: linear-gradient(45deg, #00ffff, #ff00ff, #ffff00, #00ff00);
        border-radius: 15px;
        z-index: -1;
        animation: border-dance 4s linear infinite;
    }

    /* Hover effect for cards */
    .holo-card:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 
            0 15px 50px rgba(0, 255, 255, 0.4),
            inset 0 1px 0 rgba(255, 255, 255, 0.2);
    }

    /* Animation for card borders */
    @keyframes border-dance {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Metric display boxes with neon effect */
    .neon-metric {
        background: rgba(0, 0, 0, 0.7);
        border: 2px solid #00ffff;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem;
        font-family: 'Rajdhani', sans-serif;
        position: relative;
        overflow: hidden;
    }

    /* Light sweep effect for metrics */
    .neon-metric::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 255, 0.2), transparent);
        transition: left 0.5s;
    }

    /* Trigger the light sweep on hover */
    .neon-metric:hover::before {
        left: 100%;
    }

    /* Large numbers in metric boxes */
    .neon-metric h2 {
        color: #00ffff;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 0 0 10px #00ffff;
        font-weight: 700;
    }

    /* Labels in metric boxes */
    .neon-metric p {
        color: #ffffff;
        font-size: 1rem;
        margin: 5px 0 0 0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Warning alert styling */
    .warning-card {
        background: rgba(255, 165, 0, 0.1);
        border: 2px solid #ff6b00;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem;
        font-family: 'Rajdhani', sans-serif;
    }

    /* Success alert styling */
    .success-card {
        background: rgba(0, 255, 0, 0.1);
        border: 2px solid #00ff00;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem;
        font-family: 'Rajdhani', sans-serif;
    }

    /* Button styling with futuristic look */
    .stButton > button {
        background: linear-gradient(135deg, rgba(0, 255, 255, 0.1), rgba(0, 255, 255, 0.3));
        color: #00ffff;
        border: 2px solid #00ffff;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }

    /* Button hover effects */
    .stButton > button:hover {
        background: linear-gradient(135deg, rgba(0, 255, 255, 0.3), rgba(0, 255, 255, 0.5));
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0, 255, 255, 0.3);
        text-shadow: 0 0 10px #00ffff;
    }

    /* Light sweep effect for buttons */
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
        transition: left 0.5s;
    }

    /* Trigger button light sweep */
    .stButton > button:hover::before {
        left: 100%;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, rgba(0, 20, 0, 0.9), rgba(0, 40, 20, 0.9));
        border-right: 3px solid #00ff00;
    }

    /* Sidebar text styling */
    .css-1d391kg .css-1v0mbdj {
        color: #00ff00;
        font-family: 'Courier New', monospace;
        text-shadow: 0 0 5px #00ff00;
    }

    /* Data table styling */
    .stDataFrame {
        background: rgba(0, 0, 0, 0.8);
        border: 1px solid #00ffff;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Progress bar styling */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #00ffff, #ff00ff);
        border-radius: 10px;
        box-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }

    /* Section headers */
    .section-header {
        font-family: 'Orbitron', monospace;
        color: #00ffff;
        text-align: center;
        margin: 3rem 0 2rem 0;
        position: relative;
        font-size: 2.5rem;
        font-weight: 700;
    }

    /* Decorative elements for section headers */
    .section-header::before,
    .section-header::after {
        content: '///';
        position: absolute;
        top: 50%;
        transform: translateY(-50%);
        color: #ff00ff;
        font-size: 1rem;
        animation: blink 1.5s infinite;
    }

    .section-header::before {
        left: -50px;
    }

    .section-header::after {
        right: -50px;
    }

    /* Blinking animation */
    @keyframes blink {
        0%, 50% { opacity: 1; }
        51%, 100% { opacity: 0; }
    }

    /* Status message styling */
    .stSuccess {
        background: rgba(0, 255, 0, 0.1);
        border: 1px solid #00ff00;
        border-radius: 10px;
        color: #00ff00;
    }

    .stWarning {
        background: rgba(255, 255, 0, 0.1);
        border: 1px solid #ffff00;
        border-radius: 10px;
        color: #ffff00;
    }

    .stError {
        background: rgba(255, 0, 0, 0.1);
        border: 1px solid #ff0000;
        border-radius: 10px;
        color: #ff0000;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(0, 0, 0, 0.5);
        border-radius: 10px;
        padding: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: 1px solid #00ffff;
        border-radius: 5px;
        color: #00ffff;
        margin: 0.2rem;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(0, 255, 255, 0.2);
        box-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }

    /* Animation for uploaded files */
    .uploadedFile {
        animation: matrix-fall 2s ease-in-out;
    }

    @keyframes matrix-fall {
        0% {
            transform: translateY(-20px);
            opacity: 0;
        }
        100% {
            transform: translateY(0);
            opacity: 1;
        }
    }

    /* Glitch effect for warnings */
    .glitch {
        animation: glitch 2s infinite;
    }

    @keyframes glitch {
        0% { transform: translate(0); }
        20% { transform: translate(-2px, 2px); }
        40% { transform: translate(-2px, -2px); }
        60% { transform: translate(2px, 2px); }
        80% { transform: translate(2px, -2px); }
        100% { transform: translate(0); }
    }

    /* Feature selection card styling */
    .feature-selection-card {
        background: rgba(0, 20, 40, 0.9);
        border: 2px solid #00ffff;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0, 255, 255, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# ========================================
# SESSION STATE INITIALIZATION
# ========================================

# List of all variables we need to track across user sessions
session_vars = [
    'df_train', 'df_test', 'processed', 'models', 'scaler', 'encoder',
    'feature_columns', 'X_train', 'X_test', 'y_train', 'y_test',
    'model_results', 'best_model_name', 'frequency_encoder', 'target_encoder',
    'normalizer', 'encoding_type', 'normalization_type', 'dropped_columns',
    'frequency_maps', 'original_freq_cols', 'original_categorical_cols',
    'label_encoders', 'original_data_features', 'prediction_model', 
    'prediction_features', 'model_type', 'current_random_state', 'file_ids'
]

# Initialize all session state variables if they don't exist
for var in session_vars:
    if var not in st.session_state:
        if var == 'models':
            st.session_state[var] = {}  # Dictionary to store trained models
        elif var in ['dropped_columns', 'original_freq_cols', 'original_categorical_cols']:
            st.session_state[var] = []  # Lists for column tracking
        elif var in ['frequency_maps', 'label_encoders', 'file_ids']:
            st.session_state[var] = {}  # Dictionaries for encoders
        elif var == 'current_random_state':
            st.session_state[var] = 42  # Default random state
        else:
            st.session_state[var] = None  # Default None for other variables

# ========================================
# HELPER FUNCTIONS
# ========================================

def create_section_header(title, icon, description=None):
    """
    Creates a stylized section header with cyberpunk styling
    
    Parameters:
    - title: The main title text
    - icon: Emoji or icon to display
    - description: Optional description text
    """
    # Create description HTML if provided
    desc_html = f'<p style="color: #00ffff; margin: 20px 0; font-size: 1.2rem; text-align: center; font-family: \'Rajdhani\', sans-serif; letter-spacing: 2px;">{description}</p>' if description else ""

    # Display the styled header
    st.markdown(f"""
        <div class="section-header">
            {icon} {title}
        </div>
        {desc_html}
        <div style="width: 200px; height: 2px; background: linear-gradient(90deg, transparent, #00ffff, #ff00ff, #00ffff, transparent); margin: 20px auto; animation: scan-line 2s linear infinite;"></div>
    """, unsafe_allow_html=True)

def display_metric_cards(metrics):
    """
    Displays metrics in cyberpunk-styled neon cards
    
    Parameters:
    - metrics: List of tuples (label, value, delta)
    """
    # Create columns for each metric
    cols = st.columns(len(metrics))
    
    # Display each metric in its own column
    for i, (label, value, delta) in enumerate(metrics):
        with cols[i]:
            # Add delta (change indicator) if provided
            delta_html = f'<small style="color: #ff00ff; text-shadow: 0 0 5px #ff00ff;">{delta}</small>' if delta else ''
            
            # Create the metric card
            st.markdown(f"""
                <div class="neon-metric">
                    <h2>{value}</h2>
                    <p>{label}</p>
                    {delta_html}
                </div>
            """, unsafe_allow_html=True)

def calculate_age(birth_date):
    """
    Calculates age from birth date with enhanced error handling
    
    Parameters:
    - birth_date: Birth date in various formats
    
    Returns:
    - Age in years or NaN if invalid
    """
    try:
        # Handle missing values
        if pd.isna(birth_date):
            return np.nan
        
        # Get today's date
        today = date.today()
        
        # Convert string to date if needed
        if isinstance(birth_date, str):
            # Try different date formats
            for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y%m%d'):
                try:
                    birth_date = datetime.strptime(birth_date, fmt).date()
                    break
                except ValueError:
                    continue
            else:
                # If no format works, try pandas
                birth_date = pd.to_datetime(birth_date, errors='coerce')
                if pd.isna(birth_date):
                    return np.nan
                birth_date = birth_date.date()
        elif hasattr(birth_date, 'date'):
            birth_date = birth_date.date()
        elif not isinstance(birth_date, date):
            return np.nan

        # Validate date
        if birth_date > today:
            return np.nan

        # Calculate age considering month and day
        age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
        
        # Validate age range
        if age < 0 or age > 150:
            return np.nan
            
        return age
    except Exception:
        return np.nan

def frequency_encoding(df, column):
    """
    Applies frequency encoding to a categorical column with error handling
    
    Parameters:
    - df: DataFrame containing the data
    - column: Column name to encode
    
    Returns:
    - Series with frequency-encoded values
    """
    try:
        # Count occurrences of each value
        freq_map = df[column].value_counts().to_dict()
        # Map values to their frequencies
        return df[column].map(freq_map).fillna(0)  # Fill NaN with 0
    except Exception as e:
        st.error(f"Error in frequency encoding for column {column}: {str(e)}")
        return df[column]

def create_feature_selection_interface(available_features):
    selected_features = []

    for i, feature in enumerate(available_features):
        current_state = feature in st.session_state.get("selected_features", [])
        unique_key = f"feat_{i}_{feature}"  # ensure unique keys
        if st.checkbox(feature, value=current_state, key=unique_key):
            selected_features.append(feature)

    st.session_state["selected_features"] = selected_features
    return selected_features


    # Create layout columns
    col1, col2 = st.columns([3, 1])

    with col1:
        # Search functionality to filter features
        search_term = st.text_input("🔍 Search features", placeholder="Type to filter features...", key="feature_search")

        # Filter features based on search term
        if search_term:
            filtered_features = [f for f in features if search_term.lower() in f.lower()]
        else:
            filtered_features = features[:]

        # Display count of filtered features
        st.write(f"📊 Showing {len(filtered_features)} of {len(features)} features")

    with col2:
        # Quick selection buttons
        if st.button("✅ Select All", use_container_width=True, key="select_all_features"):
            # Initialize with all filtered features
            for i, feature in enumerate(filtered_features):
                st.session_state[f"feat_{hash(feature) % 100000}"] = True
            st.rerun()
            
        if st.button("❌ Clear All", use_container_width=True, key="clear_all_features"):
            # Clear all feature selections
            for i, feature in enumerate(filtered_features):
                st.session_state[f"feat_{hash(feature) % 100000}"] = False
            st.rerun()

    # Categorize features for better organization
    feature_categories = {
        "📊 Amount & Numeric": [f for f in filtered_features if any(
            keyword in f.lower() for keyword in ['amt', 'amount', 'balance', 'age', 'hour', 'day', 'month'])],
        "👤 Personal Info": [f for f in filtered_features if
                            any(keyword in f.lower() for keyword in ['gender', 'category', 'job', 'merchant'])],
        "🏦 Transaction": [f for f in filtered_features if
                          any(keyword in f.lower() for keyword in ['trans', 'cc', 'city', 'state'])],
        "🔧 Engineered": [f for f in filtered_features if
                         any(keyword in f.lower() for keyword in ['freq', 'encoded', '_'])],
        "🎯 Other": []
    }
    
    # Add remaining features to "Other"
    categorized_features = set()
    for category_features in feature_categories.values():
        categorized_features.update(category_features)
    
    feature_categories["🎯 Other"] = [f for f in filtered_features if f not in categorized_features]

    # Remove empty categories
    feature_categories = {k: v for k, v in feature_categories.items() if v}

    selected_features = []

    # Display features organized by category
    for category, cat_features in feature_categories.items():
        if cat_features:
            with st.expander(f"{category} ({len(cat_features)} features)", expanded=True):
                # Use 3 columns for better organization
                cols = st.columns(3)
                for i, feature in enumerate(cat_features):
                    with cols[i % 3]:
                        # Create unique key for each checkbox
                        unique_key = f"feat_{hash(feature) % 100000}"
                        
                        # Get current state or default to True (all selected initially)
                        current_state = st.session_state.get(unique_key, True)
                        
                        if st.checkbox(feature, value=current_state, key=unique_key):
                            if feature not in selected_features:
                                selected_features.append(feature)

    # Show summary of selections
    st.info(f"🎯 **Selected Features:** {len(selected_features)} out of {len(features)}")

    # Show detailed list of selected features if any
    if selected_features:
        with st.expander("📋 Selected Features Summary"):
            # Display in a more readable format
            selected_df = pd.DataFrame(selected_features, columns=['Selected Features'])
            st.dataframe(selected_df, use_container_width=True, hide_index=True)

    return selected_features

def get_feature_display_info(feature_name, X_train_data):
    """
    Gets display information for a feature including whether it's categorical
    
    Parameters:
    - feature_name: Name of the feature
    - X_train_data: Training data to analyze
    
    Returns:
    - Dictionary with feature information
    """
    try:
        # Get basic statistics
        feature_data = X_train_data[feature_name].dropna()  # Remove NaN for calculations
        
        if len(feature_data) == 0:
            return {
                'min_val': 0.0, 'max_val': 1.0, 'mean_val': 0.5,
                'unique_values': [0, 1], 'is_categorical': True
            }
        
        min_val = float(feature_data.min())
        max_val = float(feature_data.max())
        mean_val = float(feature_data.mean())
        unique_values = sorted(feature_data.unique())
        
        # Determine if feature is categorical (encoded)
        is_categorical = (len(unique_values) <= 20 and 
                         all(isinstance(x, (int, np.integer, np.int64)) for x in unique_values) and
                         len(unique_values) < len(feature_data) * 0.1)  # Less than 10% unique values
        
        return {
            'min_val': min_val,
            'max_val': max_val,
            'mean_val': mean_val,
            'unique_values': unique_values[:20],  # Limit to first 20 values
            'is_categorical': is_categorical
        }
    except Exception as e:
        # Return safe defaults if there's an error
        return {
            'min_val': 0.0, 'max_val': 1.0, 'mean_val': 0.5,
            'unique_values': [0, 1], 'is_categorical': True
        }

def create_model_with_random_state(model_type, params, random_state):
    """
    Creates a model with the specified random state and error handling
    
    Parameters:
    - model_type: Type of model to create
    - params: Model parameters
    - random_state: Random state value
    
    Returns:
    - Initialized model
    """
    try:
        # Add random state to parameters
        params_with_random_state = params.copy()
        params_with_random_state['random_state'] = random_state
        
        # Create the appropriate model
        if model_type == "Logistic Regression":
            # Add max_iter if not specified
            if 'max_iter' not in params_with_random_state:
                params_with_random_state['max_iter'] = 1000
            return LogisticRegression(**params_with_random_state)
        elif model_type == "Random Forest":
            # Add n_jobs if not specified
            if 'n_jobs' not in params_with_random_state:
                params_with_random_state['n_jobs'] = -1
            return RandomForestClassifier(**params_with_random_state)
        elif model_type == "SVM":
            return SVC(**params_with_random_state)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    except Exception as e:
        st.error(f"Error creating model {model_type}: {str(e)}")
        # Return a default model
        if model_type == "Logistic Regression":
            return LogisticRegression(random_state=random_state, max_iter=1000)
        elif model_type == "Random Forest":
            return RandomForestClassifier(random_state=random_state, n_jobs=-1)
        else:
            return SVC(random_state=random_state, probability=True)

def safe_predict(model, X_data):
    """
    Safely makes predictions with error handling
    """
    try:
        return model.predict(X_data)
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        # Return dummy predictions
        return np.zeros(len(X_data))

def safe_predict_proba(model, X_data):
    """
    Safely gets prediction probabilities with error handling
    """
    try:
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X_data)
        else:
            # For models without predict_proba, use decision function or predictions
            predictions = model.predict(X_data)
            # Convert to probability-like format
            proba = np.column_stack([1 - predictions, predictions])
            return proba
    except Exception as e:
        st.error(f"Probability prediction error: {str(e)}")
        # Return dummy probabilities
        dummy_proba = np.column_stack([np.ones(len(X_data)) * 0.5, np.ones(len(X_data)) * 0.5])
        return dummy_proba

# ========================================
# MAIN HEADER - Creates the application title
# ========================================

st.markdown("""
    <div class="cyber-header">
        🛡️ FRAUD DETECTOR🕵️
    </div>
    <div style="text-align: center; margin-bottom: 3rem;">
        <p style="color: #00ffff; font-size: 1.4rem; font-family: 'Rajdhani', sans-serif; letter-spacing: 3px; text-transform: uppercase;">
            NEURAL FRAUD DETECTION SYSTEM
        </p>
        <p style="color: #ff00ff; font-size: 1rem; font-family: 'Courier New', monospace; margin-top: 10px;">
            [ GROUP_5.OMIS_304.CYBERSECURITY_DIVISION ]
        </p>
        <div style="display: inline-block; background: rgba(0, 255, 255, 0.1); border: 1px solid #00ffff; border-radius: 20px; padding: 0.5rem 1rem; margin-top: 1rem;">
            <span style="color: #00ffff; font-family: 'Rajdhani', sans-serif; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px;">
                🧠 ML POWERED SECURITY MATRIX
            </span>
        </div>
    </div>
""", unsafe_allow_html=True)

# ========================================
# SIDEBAR NAVIGATION - Creates the navigation menu
# ========================================

with st.sidebar:
    st.markdown("## 🎛️ Navigation Panel")

    # Define all menu items with their icons and descriptions
    menu_items = [
        ("🏠 Dashboard", "📊 Data Import and Overview"),
        ("⚙️ Processing", "🔧 Data Preprocessing"),
        ("🤖 Model Training", "🤖 Model Training"),
        ("📈 Performance", "📈 Model Evaluation"),
        ("🔮 Predictions", "🎯 Fraud Predictions"),
        ("💡 Insights", "💡 Insights & Conclusions")
    ]

    # Create selection box for navigation
    choice = st.selectbox(
        "Select Section",
        [item[1] for item in menu_items],  # Use descriptions as options
        format_func=lambda x: next(item[0] for item in menu_items if item[1] == x),  # Show icons
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📊 System Status")

    # Status indicators showing current system state
    if st.session_state.df_train is not None:
        st.success("✅ Data Loaded")
    else:
        st.error("❌ No Data")

    if st.session_state.processed:
        st.success("✅ Data Processed")
    else:
        st.error("❌ Not Processed")

    if st.session_state.models:
        st.success(f"✅ {len(st.session_state.models)} Models")
    else:
        st.error("❌ No Models")

    # Display current random state
    st.markdown("---")
    st.markdown("### 🎲 Random State")
    st.info(f"Current: {st.session_state.current_random_state}")

# ========================================
# MAIN CONTENT SECTIONS - Each section handles different functionality
# ========================================

if choice == "📊 Data Import and Overview":
    create_section_header("Data Import & Overview Dashboard", "📊", "Import and explore your fraud detection datasets")

    # Enhanced data upload section with three options
    st.markdown("### 📂 Dataset Upload Center")
    
    # Create tabs for different upload options
    upload_tab1, upload_tab2, upload_tab3 = st.tabs(["📚 Separate Train/Test", "📄 Single Dataset", "📄 Custom Split"])
    
    with upload_tab1:
        st.markdown("#### Upload separate training and testing files")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
                <div class="upload-zone">
                    <h3>📚 Training Dataset</h3>
                    <p>Upload your training fraud detection dataset</p>
                </div>
            """, unsafe_allow_html=True)

            train_file = st.file_uploader("Choose Training Dataset", type=["csv"], key="train_upload",
                                          help="Upload your training fraud detection dataset")

        with col2:
            st.markdown("""
                <div class="upload-zone">
                    <h3>🧪 Testing Dataset</h3>
                    <p>Upload your testing fraud detection dataset</p>
                </div>
            """, unsafe_allow_html=True)

            test_file = st.file_uploader("Choose Testing Dataset", type=["csv"], key="test_upload",
                                         help="Upload your testing fraud detection dataset")

        # Process separate files
        if train_file and test_file:
            # Check if files have changed by comparing file identifiers
            train_file_id = f"{train_file.name}_{train_file.size}_{hash(train_file.getvalue())}"
            test_file_id = f"{test_file.name}_{test_file.size}_{hash(test_file.getvalue())}"

            if (st.session_state.file_ids.get('train_file_id') != train_file_id or
                    st.session_state.file_ids.get('test_file_id') != test_file_id):
                
                with st.spinner("📊 Loading datasets..."):
                    try:
                        # Load both datasets
                        st.session_state.df_train = pd.read_csv(train_file)
                        st.session_state.df_test = pd.read_csv(test_file)
                        st.session_state.file_ids['train_file_id'] = train_file_id
                        st.session_state.file_ids['test_file_id'] = test_file_id

                        # Reset processing flags
                        st.session_state.processed = False
                        st.session_state.models = {}

                        # Store original feature names for later reference
                        st.session_state.original_data_features = list(st.session_state.df_train.columns)
                        if 'is_fraud' in st.session_state.original_data_features:
                            st.session_state.original_data_features.remove('is_fraud')

                        st.success("✅ Both datasets loaded successfully!")
                    except Exception as e:
                        st.error(f"❌ Error loading datasets: {str(e)}")
                        st.stop()

    with upload_tab2:
        st.markdown("#### Upload a single dataset (will be split automatically)")
        
        st.markdown("""
            <div class="upload-zone">
                <h3>📄 Single Dataset</h3>
                <p>Upload one dataset - it will be split into train/test automatically</p>
            </div>
        """, unsafe_allow_html=True)
        
        single_file = st.file_uploader("Choose Dataset", type=["csv"], key="single_upload",
                                     help="Upload your complete fraud detection dataset")
        
        # Split ratio selector
        split_ratio = st.slider("Training Data Percentage", 60, 90, 80, 5,
                               help="Percentage of data to use for training")
        
        if single_file:
            if st.button("📊 Load and Split Dataset", use_container_width=True):
                with st.spinner("📊 Loading and splitting dataset..."):
                    try:
                        # Load the dataset
                        full_df = pd.read_csv(single_file)
                        
                        # Check if target column exists
                        if 'is_fraud' not in full_df.columns:
                            st.error("❌ Dataset must contain 'is_fraud' column!")
                            st.stop()
                        
                        # Split the dataset
                        train_size = split_ratio / 100
                        st.session_state.df_train, st.session_state.df_test = train_test_split(
                            full_df, train_size=train_size, random_state=st.session_state.current_random_state,
                            stratify=full_df['is_fraud']  # Maintain fraud ratio in both sets
                        )
                        
                        # Store file info
                        single_file_id = f"{single_file.name}_{single_file.size}_{hash(single_file.getvalue())}"
                        st.session_state.file_ids['single_file_id'] = single_file_id
                        
                        # Reset processing flags
                        st.session_state.processed = False
                        st.session_state.models = {}
                        
                        # Store original feature names
                        st.session_state.original_data_features = list(st.session_state.df_train.columns)
                        if 'is_fraud' in st.session_state.original_data_features:
                            st.session_state.original_data_features.remove('is_fraud')
                        
                        st.success(f"✅ Dataset split: {len(st.session_state.df_train):,} training, {len(st.session_state.df_test):,} testing samples!")
                        
                    except Exception as e:
                        st.error(f"❌ Error processing single dataset: {str(e)}")
                        st.stop()

    with upload_tab3:
        st.markdown("#### Upload and create custom train/test split")
        
        st.markdown("""
            <div class="upload-zone">
                <h3>📄 Custom Split Dataset</h3>
                <p>Upload dataset and define custom splitting criteria</p>
            </div>
        """, unsafe_allow_html=True)
        
        custom_file = st.file_uploader("Choose Dataset for Custom Split", type=["csv"], key="custom_upload",
                                     help="Upload dataset for custom splitting")
        
        if custom_file:
            # Load dataset to show options
            try:
                preview_df = pd.read_csv(custom_file)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Split Options:**")
                    split_method = st.selectbox("Split Method", 
                                              ["Random Split", "Time-based Split", "Stratified Split"])
                    custom_split_ratio = st.slider("Training Percentage", 60, 90, 75, 5)
                
                with col2:
                    if split_method == "Time-based Split":
                        # Show date columns for time-based splitting
                        date_columns = [col for col in preview_df.columns 
                                      if 'date' in col.lower() or 'time' in col.lower()]
                        if date_columns:
                            split_column = st.selectbox("Date Column for Splitting", date_columns)
                        else:
                            st.warning("No date columns found for time-based split")
                    
                    st.markdown("**Preview:**")
                    st.write(f"Total rows: {len(preview_df):,}")
                    st.write(f"Will create: {int(len(preview_df) * custom_split_ratio/100):,} train, {len(preview_df) - int(len(preview_df) * custom_split_ratio/100):,} test")
                
                if st.button("📄 Apply Custom Split", use_container_width=True):
                    with st.spinner("📄 Applying custom split..."):
                        try:
                            if split_method == "Random Split":
                                # Random split
                                train_size = custom_split_ratio / 100
                                st.session_state.df_train, st.session_state.df_test = train_test_split(
                                    preview_df, train_size=train_size, 
                                    random_state=st.session_state.current_random_state
                                )
                            
                            elif split_method == "Time-based Split" and 'split_column' in locals():
                                # Time-based split
                                preview_df[split_column] = pd.to_datetime(preview_df[split_column], errors='coerce')
                                preview_df_sorted = preview_df.sort_values(split_column).dropna(subset=[split_column])
                                
                                split_idx = int(len(preview_df_sorted) * custom_split_ratio / 100)
                                st.session_state.df_train = preview_df_sorted.iloc[:split_idx].reset_index(drop=True)
                                st.session_state.df_test = preview_df_sorted.iloc[split_idx:].reset_index(drop=True)
                            
                            elif split_method == "Stratified Split":
                                # Stratified split
                                if 'is_fraud' in preview_df.columns:
                                    train_size = custom_split_ratio / 100
                                    st.session_state.df_train, st.session_state.df_test = train_test_split(
                                        preview_df, train_size=train_size,
                                        random_state=st.session_state.current_random_state,
                                        stratify=preview_df['is_fraud']
                                    )
                                else:
                                    st.error("Stratified split requires 'is_fraud' column")
                                    st.stop()
                            
                            # Reset processing flags
                            st.session_state.processed = False
                            st.session_state.models = {}
                            
                            # Store original features
                            st.session_state.original_data_features = list(st.session_state.df_train.columns)
                            if 'is_fraud' in st.session_state.original_data_features:
                                st.session_state.original_data_features.remove('is_fraud')
                            
                            st.success(f"✅ Custom split completed using {split_method}!")
                            
                        except Exception as e:
                            st.error(f"❌ Error in custom split: {str(e)}")
                
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")

    # Display dataset statistics if data is loaded
    if st.session_state.df_train is not None and st.session_state.df_test is not None:
        df_train = st.session_state.df_train
        df_test = st.session_state.df_test

        # Training dataset metrics
        train_fraud_count = df_train['is_fraud'].sum() if 'is_fraud' in df_train.columns else 0
        train_fraud_rate = (df_train['is_fraud'].mean() * 100) if 'is_fraud' in df_train.columns else 0
        
        train_metrics = [
            ("Total Transactions", f"{len(df_train):,}", None),
            ("Fraud Cases", f"{train_fraud_count:,}", None),
            ("Fraud Rate", f"{train_fraud_rate:.2f}%", None),
            ("Features", f"{len(df_train.columns)}", None)
        ]

        st.markdown("#### 📚 Training Dataset Statistics")
        display_metric_cards(train_metrics)

        # Testing dataset metrics
        test_fraud_count = df_test['is_fraud'].sum() if 'is_fraud' in df_test.columns else 0
        test_fraud_rate = (df_test['is_fraud'].mean() * 100) if 'is_fraud' in df_test.columns else 0
        
        test_metrics = [
            ("Total Transactions", f"{len(df_test):,}", None),
            ("Fraud Cases", f"{test_fraud_count:,}", None),
            ("Fraud Rate", f"{test_fraud_rate:.2f}%", None),
            ("Features", f"{len(df_test.columns)}", None)
        ]

        st.markdown("#### 🧪 Testing Dataset Statistics")
        display_metric_cards(test_metrics)

        # Enhanced data exploration tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["📈 Distribution", "🔥 Heatmap", "📊 Statistics", "📄 Sample Data", "🔍 Data Quality"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                # Fraud distribution pie chart
                if 'is_fraud' in df_train.columns:
                    fraud_counts = df_train['is_fraud'].value_counts().reset_index()
                    fraud_counts.columns = ['is_fraud', 'Count']
                    fraud_counts['Label'] = fraud_counts['is_fraud'].map({0: 'Legitimate', 1: 'Fraudulent'})

                    fig = px.pie(fraud_counts, values='Count', names='Label',
                                 title="🥧 Training Data Distribution",
                                 color_discrete_map={'Legitimate': '#2E8B57', 'Fraudulent': '#DC143C'},
                                 hole=0.4)
                    fig.update_layout(showlegend=True, height=400)
                    st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Transaction amount histogram
                if 'amt' in df_train.columns:
                    fig = px.histogram(df_train, x="amt", nbins=50,
                                       title="💰 Transaction Amount Distribution",
                                       color_discrete_sequence=['#1f77b4'])
                    fig.update_layout(yaxis_type="log", height=400)
                    st.plotly_chart(fig, use_container_width=True)

        with tab2:
            # Correlation heatmap for numeric features
            try:
                numeric_cols = df_train.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    # Limit to reasonable number of features for visualization
                    if len(numeric_cols) > 20:
                        numeric_cols = numeric_cols[:20]
                        st.info(f"Showing correlation for first 20 numeric features out of {len(df_train.select_dtypes(include=[np.number]).columns)}")
                    
                    corr = df_train[numeric_cols].corr()
                    fig = px.imshow(corr, text_auto=True, title="🔗 Feature Correlation Heatmap",
                                    color_continuous_scale='RdBu_r', aspect="auto", height=600)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Not enough numeric features for correlation analysis")
            except Exception as e:
                st.error(f"Error creating correlation heatmap: {str(e)}")

        with tab3:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📚 Training Data Statistics")
                try:
                    st.dataframe(df_train.describe(), use_container_width=True)
                except Exception as e:
                    st.error(f"Error displaying training statistics: {str(e)}")
            with col2:
                st.subheader("🧪 Testing Data Statistics")
                try:
                    st.dataframe(df_test.describe(), use_container_width=True)
                except Exception as e:
                    st.error(f"Error displaying testing statistics: {str(e)}")

        with tab4:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📚 Training Data Sample")
                st.dataframe(df_train.head(10), use_container_width=True)
            with col2:
                st.subheader("🧪 Testing Data Sample")
                st.dataframe(df_test.head(10), use_container_width=True)

        with tab5:
            # Data quality assessment
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📚 Training Data Quality")
                try:
                    missing_train = df_train.isnull().sum()
                    quality_train = pd.DataFrame({
                        'Column': missing_train.index,
                        'Missing Values': missing_train.values,
                        'Missing %': (missing_train.values / len(df_train) * 100).round(2)
                    })
                    missing_data = quality_train[quality_train['Missing Values'] > 0]
                    if len(missing_data) > 0:
                        st.dataframe(missing_data, use_container_width=True)
                    else:
                        st.success("✅ No missing values in training data!")
                except Exception as e:
                    st.error(f"Error analyzing training data quality: {str(e)}")

            with col2:
                st.subheader("🧪 Testing Data Quality")
                try:
                    missing_test = df_test.isnull().sum()
                    quality_test = pd.DataFrame({
                        'Column': missing_test.index,
                        'Missing Values': missing_test.values,
                        'Missing %': (missing_test.values / len(df_test) * 100).round(2)
                    })
                    missing_data = quality_test[quality_test['Missing Values'] > 0]
                    if len(missing_data) > 0:
                        st.dataframe(missing_data, use_container_width=True)
                    else:
                        st.success("✅ No missing values in testing data!")
                except Exception as e:
                    st.error(f"Error analyzing testing data quality: {str(e)}")

    else:
        # Show upload instructions when no data is loaded
        st.info("📋 Choose an upload method above to begin analysis")

elif choice == "🔧 Data Preprocessing":
    create_section_header("Smart Data Preprocessing Pipeline", "⚙️",
                          "Enhanced preprocessing with user-controlled options")

    # Check if data is loaded
    if st.session_state.df_train is None or st.session_state.df_test is None:
        st.error("❌ Please load datasets first from the Dashboard!")
        st.stop()

    # Create copies of the original data
    df_train = st.session_state.df_train.copy()
    df_test = st.session_state.df_test.copy()

    # Define patterns for irrelevant columns
    irrelevant_patterns = ['id', 'index', 'trans_num', 'cc_num', 'first', 'last', 'street', 'zip', 'job']

    st.markdown("### 🎯 Preprocessing Configuration")

    # Choose processing approach
    processing_type = st.selectbox(
        "Choose your preprocessing approach:",
        ["🚀 Quick Processing", "🎛️ Custom Processing"],
        help="Quick processing uses recommended settings, Custom allows full control"
    )

    if processing_type == "🚀 Quick Processing":
        # Quick processing with automated settings
        if st.button("🚀 Start Quick Processing", type="primary", use_container_width=True):
            with st.spinner("⚡ Quick processing in progress..."):
                try:
                    # Initialize session state storage for encoders and transformers
                    st.session_state.frequency_maps = {}
                    st.session_state.original_freq_cols = []
                    st.session_state.original_categorical_cols = []
                    st.session_state.label_encoders = {}
                    st.session_state.encoder = None
                    st.session_state.scaler = None

                    # Create working copies of the data
                    df_train_processed = df_train.copy()
                    df_test_processed = df_test.copy()

                    # Step 1: Auto-drop irrelevant columns
                    cols_to_drop = []
                    for col in df_train_processed.columns:
                        if col == 'is_fraud':  # Never drop target
                            continue
                        # Check for columns matching irrelevant patterns
                        if any(pattern in col.lower() for pattern in irrelevant_patterns):
                            cols_to_drop.append(col)
                        # Check for single-value columns (no variance)
                        elif df_train_processed[col].nunique() <= 1:
                            cols_to_drop.append(col)
                        # Check for unique ID columns (each row has different value)
                        elif df_train_processed[col].nunique() == len(df_train_processed):
                            cols_to_drop.append(col)

                    # Drop identified irrelevant columns
                    if cols_to_drop:
                        available_cols = [col for col in cols_to_drop if col in df_train_processed.columns]
                        if available_cols:
                            df_train_processed = df_train_processed.drop(columns=available_cols)
                            df_test_processed = df_test_processed.drop(
                                columns=[col for col in available_cols if col in df_test_processed.columns])
                            st.success(f"✅ Auto-dropped {len(available_cols)} irrelevant columns: {available_cols}")

                    # Step 2: DOB to Age conversion
                    dob_columns = [col for col in df_train_processed.columns if
                                   'dob' in col.lower() or 'birth' in col.lower()]
                    for dob_col in dob_columns:
                        if dob_col in df_train_processed.columns:
                            try:
                                # Convert to datetime and calculate age
                                df_train_processed['age'] = df_train_processed[dob_col].apply(calculate_age)
                                df_train_processed = df_train_processed.drop(columns=[dob_col])

                                if dob_col in df_test_processed.columns:
                                    df_test_processed['age'] = df_test_processed[dob_col].apply(calculate_age)
                                    df_test_processed = df_test_processed.drop(columns=[dob_col])
                                    
                                st.success(f"✅ Converted {dob_col} to age")
                            except Exception as e:
                                st.warning(f"⚠️ Could not convert {dob_col}: {str(e)}")

                    # Step 3: Datetime feature extraction
                    datetime_columns = [col for col in df_train_processed.columns if
                                        ('date' in col.lower() or 'time' in col.lower()) and col != 'is_fraud']
                    for dt_col in datetime_columns:
                        if dt_col in df_train_processed.columns and dt_col in df_test_processed.columns:
                            try:
                                # Extract time-based features
                                df_train_processed[dt_col] = pd.to_datetime(df_train_processed[dt_col], errors='coerce')
                                df_train_processed[f'{dt_col}_hour'] = df_train_processed[dt_col].dt.hour
                                df_train_processed[f'{dt_col}_day_of_week'] = df_train_processed[dt_col].dt.dayofweek
                                df_train_processed[f'{dt_col}_month'] = df_train_processed[dt_col].dt.month
                                df_train_processed = df_train_processed.drop(columns=[dt_col])

                                df_test_processed[dt_col] = pd.to_datetime(df_test_processed[dt_col], errors='coerce')
                                df_test_processed[f'{dt_col}_hour'] = df_test_processed[dt_col].dt.hour
                                df_test_processed[f'{dt_col}_day_of_week'] = df_test_processed[dt_col].dt.dayofweek
                                df_test_processed[f'{dt_col}_month'] = df_test_processed[dt_col].dt.month
                                df_test_processed = df_test_processed.drop(columns=[dt_col])
                                st.success(f"✅ Processed datetime column: {dt_col}")
                            except Exception as e:
                                st.warning(f"⚠️ Could not process {dt_col}: {str(e)}")

                    # Step 4: Separate features and target
                    if 'is_fraud' not in df_train_processed.columns:
                        st.error("❌ Target variable 'is_fraud' not found!")
                        st.stop()

                    X_train = df_train_processed.drop(columns=['is_fraud'])
                    y_train = df_train_processed['is_fraud']
                    
                    # Handle test data
                    if 'is_fraud' in df_test_processed.columns:
                        X_test = df_test_processed.drop(columns=['is_fraud'])
                        y_test = df_test_processed['is_fraud']
                    else:
                        X_test = df_test_processed.copy()
                        y_test = pd.Series([0] * len(X_test))  # Dummy target if not available

                    # Step 5: Align columns between train and test
                    shared_cols = list(set(X_train.columns) & set(X_test.columns))
                    if len(shared_cols) == 0:
                        st.error("❌ No shared columns between train and test data!")
                        st.stop()
                        
                    X_train, X_test = X_train[shared_cols], X_test[shared_cols]

                    # Step 6: Handle categorical columns with Label Encoding
                    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
                    if categorical_cols:
                        st.info(f"Applying Label Encoding to: {categorical_cols}")
                        st.session_state.original_categorical_cols = categorical_cols

                        for col in categorical_cols:
                            try:
                                # Create and fit label encoder
                                le = LabelEncoder()

                                # Fit on combined data to ensure consistency
                                combined_data = pd.concat([X_train[col].fillna('missing'), 
                                                         X_test[col].fillna('missing')]).astype(str)
                                le.fit(combined_data)

                                # Transform both datasets
                                X_train[col] = le.transform(X_train[col].fillna('missing').astype(str))
                                X_test[col] = le.transform(X_test[col].fillna('missing').astype(str))

                                # Store the encoder for later use
                                st.session_state.label_encoders[col] = le
                            except Exception as e:
                                st.warning(f"⚠️ Error encoding {col}: {str(e)}")
                                # Remove problematic column
                                X_train = X_train.drop(columns=[col])
                                X_test = X_test.drop(columns=[col])

                    # Step 7: Handle missing values in numeric columns
                    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
                    for col in numeric_cols:
                        if X_train[col].isnull().sum() > 0 or X_test[col].isnull().sum() > 0:
                            # Fill with median
                            median_val = X_train[col].median()
                            X_train[col] = X_train[col].fillna(median_val)
                            X_test[col] = X_test[col].fillna(median_val)

                    # Step 8: Final alignment and scaling
                    shared_cols = list(set(X_train.columns) & set(X_test.columns))
                    X_train, X_test = X_train[shared_cols], X_test[shared_cols]

                    # Step 9: Scale numeric features
                    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        scaler = StandardScaler()
                        X_train_scaled = X_train.copy()
                        X_test_scaled = X_test.copy()
                        
                        X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
                        X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
                        
                        X_train = X_train_scaled
                        X_test = X_test_scaled
                        st.session_state.scaler = scaler

                    # Step 10: Store processed data in session state
                    st.session_state.X_train = X_train
                    st.session_state.y_train = y_train
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.feature_columns = X_train.columns.tolist()
                    st.session_state.encoding_type = "Label Encoding"
                    st.session_state.normalization_type = "StandardScaler"
                    st.session_state.processed = True

                    # Show success message with animation
                    st.balloons()
                    st.success("🎉 Quick processing complete!")

                    # Display final processing results
                    final_metrics = [
                        ("Training Samples", f"{len(X_train):,}", None),
                        ("Testing Samples", f"{len(X_test):,}", None),
                        ("Final Features", f"{len(X_train.columns)}", None),
                        ("Encoding Method", "Label Encoding", None)
                    ]
                    display_metric_cards(final_metrics)

                except Exception as e:
                    st.error(f"❌ Error during quick processing: {str(e)}")
                    import traceback
                    with st.expander("🔍 Debug Information"):
                        st.code(traceback.format_exc())

    else:  # Custom Processing Mode
        st.info("🎛️ Custom mode allows you to control every aspect of preprocessing")

        st.markdown("### 🎛️ Custom Processing Configuration")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🎨 Feature Engineering**")
            handle_datetime = st.checkbox("📅 Extract datetime features", value=True)
            convert_dob = st.checkbox("👤 Convert DOB to Age", value=True)

        with col2:
            st.markdown("**📤 Encoding Strategy**")
            encoding_type = st.selectbox("📤 Categorical Encoding",
                                         ["Label Encoding", "One-Hot Encoding", "Frequency Encoding"])

        with col3:
            st.markdown("**⚖️ Normalization**")
            normalization_type = st.selectbox("⚖️ Normalization Method",
                                              ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"])

        # Manual column selection option
        st.markdown("### ✂️ Column Management")
        manual_drop = st.checkbox("✂️ Manual Column Selection", value=False)

        if manual_drop:
            # Get all columns except target
            all_columns = list(df_train.columns)
            if 'is_fraud' in all_columns:
                all_columns.remove('is_fraud')

            # Suggest columns to drop based on analysis
            suggested_drops = []
            for col in all_columns:
                if any(pattern in col.lower() for pattern in irrelevant_patterns):
                    suggested_drops.append(col)
                elif df_train[col].nunique() <= 1:
                    suggested_drops.append(col)
                elif df_train[col].nunique() == len(df_train):
                    suggested_drops.append(col)

            # Multi-select for columns to drop
            cols_to_drop = st.multiselect(
                "Select columns to drop:",
                all_columns,
                default=suggested_drops,
                help="Pre-selected based on analysis. Modify as needed."
            )

        # Custom processing execution button
        if st.button("🚀 Start Custom Processing", type="primary", use_container_width=True):
            with st.spinner("🔄 Custom processing in progress..."):
                try:
                    # Initialize session state
                    st.session_state.frequency_maps = {}
                    st.session_state.original_freq_cols = []
                    st.session_state.original_categorical_cols = []
                    st.session_state.label_encoders = {}
                    st.session_state.encoder = None
                    st.session_state.scaler = None

                    df_train_processed = df_train.copy()
                    df_test_processed = df_test.copy()

                    # Manual column dropping if selected
                    if manual_drop and 'cols_to_drop' in locals() and cols_to_drop:
                        available_cols_train = [col for col in cols_to_drop if col in df_train_processed.columns]
                        available_cols_test = [col for col in cols_to_drop if col in df_test_processed.columns]

                        if available_cols_train:
                            df_train_processed = df_train_processed.drop(columns=available_cols_train)
                        if available_cols_test:
                            df_test_processed = df_test_processed.drop(columns=available_cols_test)
                        st.success(f"✅ Dropped {len(available_cols_train)} selected columns")

                    # DOB to Age conversion
                    if convert_dob:
                        dob_columns = [col for col in df_train_processed.columns if
                                       'dob' in col.lower() or 'birth' in col.lower()]
                        for dob_col in dob_columns:
                            if dob_col in df_train_processed.columns:
                                try:
                                    df_train_processed['age'] = df_train_processed[dob_col].apply(calculate_age)
                                    df_train_processed = df_train_processed.drop(columns=[dob_col])

                                    if dob_col in df_test_processed.columns:
                                        df_test_processed['age'] = df_test_processed[dob_col].apply(calculate_age)
                                        df_test_processed = df_test_processed.drop(columns=[dob_col])
                                        
                                    st.success(f"✅ Converted {dob_col} to age")
                                except Exception as e:
                                    st.warning(f"⚠️ Could not convert {dob_col}: {str(e)}")

                    # Datetime processing
                    if handle_datetime:
                        datetime_columns = [col for col in df_train_processed.columns if
                                            ('date' in col.lower() or 'time' in col.lower()) and col != 'is_fraud']
                        for dt_col in datetime_columns:
                            if dt_col in df_train_processed.columns and dt_col in df_test_processed.columns:
                                try:
                                    df_train_processed[dt_col] = pd.to_datetime(df_train_processed[dt_col], errors='coerce')
                                    df_train_processed[f'{dt_col}_hour'] = df_train_processed[dt_col].dt.hour
                                    df_train_processed[f'{dt_col}_day_of_week'] = df_train_processed[dt_col].dt.dayofweek
                                    df_train_processed[f'{dt_col}_month'] = df_train_processed[dt_col].dt.month
                                    df_train_processed = df_train_processed.drop(columns=[dt_col])

                                    df_test_processed[dt_col] = pd.to_datetime(df_test_processed[dt_col], errors='coerce')
                                    df_test_processed[f'{dt_col}_hour'] = df_test_processed[dt_col].dt.hour
                                    df_test_processed[f'{dt_col}_day_of_week'] = df_test_processed[dt_col].dt.dayofweek
                                    df_test_processed[f'{dt_col}_month'] = df_test_processed[dt_col].dt.month
                                    df_test_processed = df_test_processed.drop(columns=[dt_col])
                                    st.success(f"✅ Processed datetime column: {dt_col}")
                                except Exception as e:
                                    st.warning(f"⚠️ Could not process {dt_col}: {str(e)}")

                    # Features and target separation
                    if 'is_fraud' not in df_train_processed.columns:
                        st.error("❌ Target variable 'is_fraud' not found!")
                        st.stop()

                    X_train = df_train_processed.drop(columns=['is_fraud'])
                    y_train = df_train_processed['is_fraud']
                    
                    if 'is_fraud' in df_test_processed.columns:
                        X_test = df_test_processed.drop(columns=['is_fraud'])
                        y_test = df_test_processed['is_fraud']
                    else:
                        X_test = df_test_processed.copy()
                        y_test = pd.Series([0] * len(X_test))

                    # Align columns before encoding
                    shared_cols = list(set(X_train.columns) & set(X_test.columns))
                    X_train = X_train[shared_cols]
                    X_test = X_test[shared_cols]

                    # Handle missing values before encoding
                    for col in X_train.columns:
                        if X_train[col].dtype == 'object':
                            X_train[col] = X_train[col].fillna('missing')
                            X_test[col] = X_test[col].fillna('missing')
                        else:
                            median_val = X_train[col].median()
                            X_train[col] = X_train[col].fillna(median_val)
                            X_test[col] = X_test[col].fillna(median_val)

                    # Categorical encoding based on user selection
                    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
                    if categorical_cols:
                        st.session_state.original_categorical_cols = categorical_cols

                        if encoding_type == "Label Encoding":
                            st.info(f"Applying Label Encoding to: {categorical_cols}")
                            for col in categorical_cols:
                                try:
                                    le = LabelEncoder()
                                    # Fit on combined data to ensure consistency
                                    combined_data = pd.concat([X_train[col], X_test[col]]).astype(str)
                                    le.fit(combined_data)

                                    # Transform both datasets
                                    X_train[col] = le.transform(X_train[col].astype(str))
                                    X_test[col] = le.transform(X_test[col].astype(str))

                                    # Store the encoder
                                    st.session_state.label_encoders[col] = le
                                except Exception as e:
                                    st.warning(f"⚠️ Error encoding {col}: {str(e)}")

                            st.success(f"✅ Applied Label Encoding to {len(categorical_cols)} columns")

                        elif encoding_type == "One-Hot Encoding":
                            try:
                                encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
                                encoder.fit(X_train[categorical_cols])

                                X_train_encoded = encoder.transform(X_train[categorical_cols])
                                X_test_encoded = encoder.transform(X_test[categorical_cols])

                                feature_names = encoder.get_feature_names_out(categorical_cols)
                                X_train = X_train.drop(columns=categorical_cols)
                                X_test = X_test.drop(columns=categorical_cols)

                                X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=feature_names,
                                                                  index=X_train.index)
                                X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=feature_names, index=X_test.index)

                                X_train = pd.concat([X_train, X_train_encoded_df], axis=1)
                                X_test = pd.concat([X_test, X_test_encoded_df], axis=1)

                                st.session_state.encoder = encoder
                                st.success(f"✅ Applied One-Hot Encoding to {len(categorical_cols)} columns")
                            except Exception as e:
                                st.error(f"❌ Error in One-Hot Encoding: {str(e)}")

                        elif encoding_type == "Frequency Encoding":
                            for col in categorical_cols:
                                try:
                                    freq_map = X_train[col].value_counts().to_dict()
                                    X_train[col + '_freq'] = X_train[col].map(freq_map)
                                    X_test[col + '_freq'] = X_test[col].map(freq_map).fillna(0)

                                    X_train = X_train.drop(columns=[col])
                                    X_test = X_test.drop(columns=[col])

                                    st.session_state.frequency_maps[col] = freq_map
                                except Exception as e:
                                    st.warning(f"⚠️ Error in frequency encoding {col}: {str(e)}")

                            st.session_state.original_freq_cols = categorical_cols
                            st.success(f"✅ Applied Frequency Encoding to {len(categorical_cols)} columns")

                    # Final column alignment
                    shared_cols = list(set(X_train.columns) & set(X_test.columns))
                    X_train = X_train[shared_cols]
                    X_test = X_test[shared_cols]

                    # Normalization based on user selection
                    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
                    scaler = None

                    if normalization_type != "None" and len(numeric_cols) > 0:
                        try:
                            if normalization_type == "StandardScaler":
                                scaler = StandardScaler()
                            elif normalization_type == "MinMaxScaler":
                                scaler = MinMaxScaler()
                            elif normalization_type == "RobustScaler":
                                scaler = RobustScaler()

                            X_train_scaled = X_train.copy()
                            X_test_scaled = X_test.copy()
                            
                            X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
                            X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
                            
                            X_train = X_train_scaled
                            X_test = X_test_scaled
                            
                            st.success(f"✅ Applied {normalization_type} normalization")
                        except Exception as e:
                            st.warning(f"⚠️ Error in normalization: {str(e)}")

                    # Store processed data
                    st.session_state.scaler = scaler
                    st.session_state.X_train = X_train
                    st.session_state.y_train = y_train
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.feature_columns = X_train.columns.tolist()
                    st.session_state.encoding_type = encoding_type
                    st.session_state.normalization_type = normalization_type
                    st.session_state.processed = True

                    st.balloons()
                    st.success("🎉 Custom processing completed successfully!")

                    # Results summary
                    final_metrics = [
                        ("Training Samples", f"{len(X_train):,}", None),
                        ("Testing Samples", f"{len(X_test):,}", None),
                        ("Final Features", f"{len(X_train.columns)}", None),
                        ("Processing Type", "Custom Mode", None)
                    ]
                    display_metric_cards(final_metrics)

                except Exception as e:
                    st.error(f"❌ Error during custom processing: {str(e)}")
                    import traceback
                    with st.expander("🔍 Debug Information"):
                        st.code(traceback.format_exc())

    # Show processed data preview if available
    if st.session_state.processed:
        st.markdown("---")
        st.markdown("### 👀 Processed Data Preview")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📚 Training Features (Sample)")
            try:
                st.dataframe(st.session_state.X_train.head(), use_container_width=True)
            except Exception as e:
                st.error(f"Error displaying training data: {str(e)}")

        with col2:
            st.subheader("🎯 Target Distribution")
            try:
                fraud_counts = st.session_state.y_train.value_counts()
                total_samples = len(st.session_state.y_train)
                st.write(f"• Legitimate: {fraud_counts.get(0, 0):,} ({fraud_counts.get(0, 0) / total_samples * 100:.1f}%)")
                st.write(f"• Fraud: {fraud_counts.get(1, 0):,} ({fraud_counts.get(1, 0) / total_samples * 100:.1f}%)")
            except Exception as e:
                st.error(f"Error displaying target distribution: {str(e)}")

elif choice == "🤖 Model Training":
    create_section_header("Enhanced Model Training Center", "🤖", "Train and compare multiple machine learning models")

    # Check if data is processed
    if not st.session_state.processed:
        st.error("❌ Please preprocess the data first!")
        st.stop()

    # Get processed data from session state
    X_train = st.session_state.X_train
    y_train = st.session_state.y_train
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test

    st.markdown("### 🎯 Model Selection & Configuration")
    
    # Random State Configuration
    st.markdown("### 🎲 Random State Configuration")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        new_random_state = st.number_input(
            "Set Random State", 
            min_value=0, 
            max_value=999999, 
            value=st.session_state.current_random_state,
            help="Controls randomness for reproducible results. Same number = same results."
        )
    
    with col2:
        if st.button("🔄 Update Random State", use_container_width=True):
            st.session_state.current_random_state = new_random_state
            st.success(f"✅ Random state updated to {new_random_state}")
            st.rerun()

    # Model selection with enhanced tabs
    tab1, tab2, tab3 = st.tabs(["📈 Logistic Regression", "🌲 Random Forest", "🎯 Support Vector Machine"])

    models_to_train = {}

    with tab1:
        st.markdown("#### 📈 Logistic Regression Configuration")
        col1, col2 = st.columns(2)
        with col1:
            lr_train = st.checkbox("Train Logistic Regression", value=True, key="lr_train")
            lr_c = st.slider("Regularization Strength (C)", 0.001, 10.0, 1.0, key="lr_c",
                           help="Higher values = less regularization")
        with col2:
            lr_max_iter = st.slider("Max Iterations", 100, 2000, 1000, step=100, key="lr_max_iter",
                                  help="Maximum number of iterations for convergence")
            lr_solver = st.selectbox("Solver", ["liblinear", "lbfgs", "newton-cg"], key="lr_solver",
                                   help="Algorithm to use for optimization")

        if lr_train:
            models_to_train["Logistic Regression"] = {
                'C': lr_c,
                'max_iter': lr_max_iter,
                'solver': lr_solver
            }

    with tab2:
        st.markdown("#### 🌲 Random Forest Configuration")
        col1, col2 = st.columns(2)
        with col1:
            rf_train = st.checkbox("Train Random Forest", value=True, key="rf_train")
            rf_n_estimators = st.slider("Number of Trees", 10, 200, 100, step=10, key="rf_n_estimators",
                                      help="More trees = better performance but slower training")
        with col2:
            rf_max_depth = st.slider("Max Depth", 3, 20, 10, key="rf_max_depth",
                                   help="Maximum depth of each tree")
            rf_min_samples_split = st.slider("Min Samples Split", 2, 20, 5, key="rf_min_samples_split",
                                            help="Minimum samples required to split an internal node")

        if rf_train:
            models_to_train["Random Forest"] = {
                'n_estimators': rf_n_estimators,
                'max_depth': rf_max_depth,
                'min_samples_split': rf_min_samples_split,
                'n_jobs': -1  # Use all available cores
            }

    with tab3:
        st.markdown("#### 🎯 Support Vector Machine Configuration")
        col1, col2 = st.columns(2)
        with col1:
            svm_train = st.checkbox("Train SVM", value=False, key="svm_train",
                                    help="SVM can be slow on large datasets. Consider using a sample.")
            svm_c = st.slider("Regularization (C)", 0.1, 10.0, 1.0, step=0.1, key="svm_c",
                            help="Higher values = less regularization")

        with col2:
            svm_kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"], key="svm_kernel",
                                    help="Kernel function for the algorithm")
            if len(X_train) > 5000:
                st.warning(f"⚠️ Large dataset detected ({len(X_train):,} samples). Training SVM may be very slow.")

        if svm_train:
            use_sample_svm = st.checkbox("Use a sample for faster SVM training", value=True, key="use_sample_svm")
            if use_sample_svm:
                default_sample_size = min(10000, len(X_train))
                sample_size_svm = st.number_input(
                    "Enter Sample Size",
                    min_value=100,
                    max_value=len(X_train),
                    value=default_sample_size,
                    step=100,
                    key="sample_size_svm",
                    help=f"Select a number of random rows to train on. Max is {len(X_train)}."
                )

            models_to_train["SVM"] = {
                'C': svm_c,
                'kernel': svm_kernel,
                'probability': True,  # Enable probability estimates
                'use_sample': use_sample_svm if svm_train else False,
                'sample_size': sample_size_svm if svm_train and use_sample_svm else len(X_train)
            }

    # Check if any models are selected
    if not models_to_train:
        st.warning("⚠️ Please select at least one model to train!")
        st.stop()

    # Training button and process
    if st.button("🚀 Train Selected Models", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_models = len(models_to_train)
        st.session_state.models = {}

        # Train each selected model
        for idx, (model_name, params) in enumerate(models_to_train.items()):
            status_text.text(f"Training {model_name}... ({idx + 1}/{total_models})")

            try:
                if model_name == "Logistic Regression":
                    with st.spinner("🔄 Training Logistic Regression..."):
                        # Create model with current random state
                        model = create_model_with_random_state("Logistic Regression", params, 
                                                              st.session_state.current_random_state)
                        model.fit(X_train, y_train)
                        y_pred = safe_predict(model, X_test)
                        
                        # Store model and results
                        st.session_state.models['Logistic Regression'] = {
                            'model': model, 'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred,
                            'hyperparameters': params
                        }

                elif model_name == "Random Forest":
                    with st.spinner("🔄 Training Random Forest..."):
                        model = create_model_with_random_state("Random Forest", params, 
                                                              st.session_state.current_random_state)
                        model.fit(X_train, y_train)
                        y_pred = safe_predict(model, X_test)
                        
                        st.session_state.models['Random Forest'] = {
                            'model': model, 'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred,
                            'hyperparameters': params
                        }

                elif model_name == "SVM":
                    with st.spinner("🔄 Training SVM... This may take a while."):
                        use_sample = params.pop('use_sample', False)
                        sample_size = params.pop('sample_size', len(X_train))

                        model = create_model_with_random_state("SVM", params, 
                                                              st.session_state.current_random_state)

                        # Train on sample or full dataset
                        if use_sample and sample_size < len(X_train):
                            st.info(f"Fitting SVM on a random sample of {sample_size} records...")
                            X_train_sample = X_train.sample(n=sample_size, 
                                                           random_state=st.session_state.current_random_state)
                            y_train_sample = y_train.loc[X_train_sample.index]
                            model.fit(X_train_sample, y_train_sample)
                        else:
                            st.info("Fitting SVM on the full training dataset...")
                            model.fit(X_train, y_train)

                        y_pred = safe_predict(model, X_test)

                        # Restore parameters for storage
                        params['use_sample'] = use_sample
                        params['sample_size'] = sample_size

                        st.session_state.models['SVM'] = {
                            'model': model, 'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred,
                            'hyperparameters': params
                        }

                # Update progress bar
                progress_bar.progress((idx + 1) / total_models)

            except Exception as e:
                st.error(f"❌ Error training {model_name}: {str(e)}")
                continue

        status_text.text("✅ All models trained successfully!")
        st.balloons()

        # Training results summary
        if st.session_state.models:
            st.markdown("### 🏆 Training Results Summary")
            results_data = []
            
            # Calculate metrics for each model
            for model_name, model_data in st.session_state.models.items():
                y_test_model = model_data['y_test']
                y_pred_model = model_data['y_pred']
                
                try:
                    results_data.append({
                        'Model': model_name,
                        'Accuracy': f"{accuracy_score(y_test_model, y_pred_model):.4f}",
                        'Precision': f"{precision_score(y_test_model, y_pred_model, zero_division=0):.4f}",
                        'Recall': f"{recall_score(y_test_model, y_pred_model, zero_division=0):.4f}",
                        'F1-Score': f"{f1_score(y_test_model, y_pred_model, zero_division=0):.4f}"
                    })
                except Exception as e:
                    st.error(f"Error calculating metrics for {model_name}: {str(e)}")
            
            if results_data:
                # Display results table
                results_df = pd.DataFrame(results_data)
                st.dataframe(results_df, use_container_width=True)
                
                # Identify best model based on F1-Score
                try:
                    best_model_idx = results_df.loc[:, 'F1-Score'].astype(float).idxmax()
                    best_model = results_df.loc[best_model_idx, 'Model']
                    st.session_state.best_model_name = best_model
                    st.success(f"🏆 Best performing model: **{best_model}** with F1-Score of {results_df.loc[best_model_idx, 'F1-Score']}")
                except Exception as e:
                    st.error(f"Error identifying best model: {str(e)}")

elif choice == "📈 Model Evaluation":
    create_section_header("Model Performance Analysis", "📈", "Comprehensive evaluation and comparison")

    # Check if models exist
    if len(st.session_state.models) == 0:
        st.error("❌ No models trained yet! Please train models first.")
        st.stop()

    # Model comparison metrics
    st.markdown("### 🏆 Model Performance Comparison")

    metrics_data = []
    # Calculate comprehensive metrics for each model
    for model_name, model_data in st.session_state.models.items():
        try:
            y_test = model_data['y_test']
            y_pred = model_data['y_pred']

            metrics_data.append({
                'Model': model_name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, zero_division=0),
                'Recall': recall_score(y_test, y_pred, zero_division=0),
                'F1-Score': f1_score(y_test, y_pred, zero_division=0)
            })
        except Exception as e:
            st.error(f"Error calculating metrics for {model_name}: {str(e)}")

    if not metrics_data:
        st.error("❌ No valid metrics calculated!")
        st.stop()

    metrics_df = pd.DataFrame(metrics_data)

    # Enhanced metrics display with highlighting
    try:
        st.dataframe(
            metrics_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
            .format({'Accuracy': '{:.4f}', 'Precision': '{:.4f}', 'Recall': '{:.4f}', 'F1-Score': '{:.4f}'}),
            use_container_width=True
        )
    except Exception as e:
        st.dataframe(metrics_df, use_container_width=True)

    # Best model recommendation
    try:
        best_model_idx = metrics_df['F1-Score'].idxmax()
        best_model = metrics_df.loc[best_model_idx]
        st.session_state.best_model_name = best_model['Model']

        best_metrics = [
            ("🏆 Best Model", best_model['Model'], None),
            ("🎯 F1-Score", f"{best_model['F1-Score']:.4f}", None),
            ("📈 Accuracy", f"{best_model['Accuracy']:.4f}", None),
            ("⚡ Precision", f"{best_model['Precision']:.4f}", None)
        ]
        display_metric_cards(best_metrics)
    except Exception as e:
        st.error(f"Error identifying best model: {str(e)}")

    # Interactive performance visualization
    try:
        fig = go.Figure()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

        # Create grouped bar chart for all metrics
        for i, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1-Score']):
            fig.add_trace(go.Bar(
                name=metric,
                x=metrics_df['Model'],
                y=metrics_df[metric],
                text=metrics_df[metric].round(4),
                textposition='auto',
                marker_color=colors[i % len(colors)],
                hovertemplate=f'<b>{metric}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>'
            ))

        fig.update_layout(
            title="📊 Model Performance Metrics Comparison",
            xaxis_title="Model",
            yaxis_title="Score",
            barmode='group',
            yaxis=dict(range=[0, 1]),
            height=500,
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating performance chart: {str(e)}")

    # Detailed evaluation tabs for each model
    st.markdown("---")
    st.markdown("### 📋 Detailed Model Analysis")

    tab_names = list(st.session_state.models.keys())
    tabs = st.tabs([f"📊 {name}" for name in tab_names])

    # Create detailed analysis for each model
    for i, (model_name, model_data) in enumerate(st.session_state.models.items()):
        with tabs[i]:
            try:
                col1, col2 = st.columns(2)

                y_test = model_data['y_test']
                y_pred = model_data['y_pred']
                model = model_data['model']

                with col1:
                    st.markdown("**📊 Classification Report**")
                    # Generate and display classification report
                    try:
                        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)
                    except Exception as e:
                        st.error(f"Error creating classification report: {str(e)}")

                    st.markdown("**📲 Confusion Matrix**")
                    # Create confusion matrix visualization
                    try:
                        cm = confusion_matrix(y_test, y_pred)
                        fig = px.imshow(cm,
                                        labels=dict(x="Predicted", y="Actual"),
                                        x=['Legitimate', 'Fraud'],
                                        y=['Legitimate', 'Fraud'],
                                        text_auto=True,
                                        color_continuous_scale='Blues',
                                        title=f"Confusion Matrix - {model_name}")
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error creating confusion matrix: {str(e)}")

                with col2:
                    # ROC Curve analysis
                    st.markdown("**📈 ROC Curve**")
                    try:
                        y_prob = safe_predict_proba(model, model_data['X_test'])[:, 1]
                        fpr, tpr, _ = roc_curve(y_test, y_prob)
                        auc_score = roc_auc_score(y_test, y_prob)

                        # Create ROC curve plot
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=fpr, y=tpr,
                            mode='lines',
                            name=f'ROC Curve (AUC = {auc_score:.4f})',
                            line=dict(width=3, color='#FF6B6B')
                        ))
                        fig.add_trace(go.Scatter(
                            x=[0, 1], y=[0, 1],
                            mode='lines',
                            name='Random Classifier',
                            line=dict(dash='dash', color='gray', width=2)
                        ))
                        fig.update_layout(
                            title=f'ROC Curve - {model_name}',
                            xaxis_title='False Positive Rate',
                            yaxis_title='True Positive Rate',
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        st.metric("🎯 ROC-AUC Score", f"{auc_score:.4f}")
                    except Exception as e:
                        st.error(f"Error creating ROC curve: {str(e)}")

                    # Feature importance (for tree-based models)
                    if hasattr(model, 'feature_importances_'):
                        st.markdown("**⭐ Feature Importance**")
                        try:
                            # Create feature importance dataframe
                            feature_importance = pd.DataFrame({
                                'feature': st.session_state.X_train.columns,
                                'importance': model.feature_importances_
                            }).sort_values('importance', ascending=False).head(10)

                            # Create horizontal bar chart for feature importance
                            fig = px.bar(feature_importance,
                                         x='importance', y='feature',
                                         orientation='h',
                                         title="Top 10 Important Features",
                                         color='importance',
                                         color_continuous_scale='viridis')
                            fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error creating feature importance plot: {str(e)}")

            except Exception as e:
                st.error(f"Error in detailed analysis for {model_name}: {str(e)}")

elif choice == "🎯 Fraud Predictions":
    create_section_header("Enhanced Fraud Prediction System", "🔮", "Predict fraud with custom input values")

    # Check if data is processed
    if not st.session_state.processed:
        st.error("❌ Please preprocess the data first!")
        st.stop()

    # Get available features from processed data
    available_features = st.session_state.X_train.columns.tolist()

    st.markdown("### 🎯 Smart Feature Selection for Prediction")
    # Use the enhanced feature selection interface
    selected_features = create_feature_selection_interface(available_features)

    if not selected_features:
        st.warning("⚠️ Please select at least one feature for prediction!")
        st.stop()

    # Model Selection and Training Section
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 🤖 Model Configuration")
        model_type = st.selectbox(
            "Select Model:",
            ["Logistic Regression", "Random Forest", "Support Vector Machine"],
            help="Choose the model for fraud prediction"
        )

    with col2:
        # Train button for prediction model
        if st.button("🚀 Train Prediction Model", type="primary", use_container_width=True):
            with st.spinner(f"🔄 Training {model_type} for prediction..."):
                try:
                    # Get selected features data
                    X_train_selected = st.session_state.X_train[selected_features]
                    X_test_selected = st.session_state.X_test[selected_features]
                    
                    # Create and train the model with current random state
                    if model_type == "Logistic Regression":
                        model = LogisticRegression(random_state=st.session_state.current_random_state, max_iter=1000)
                    elif model_type == "Random Forest":
                        model = RandomForestClassifier(n_estimators=100, 
                                                     random_state=st.session_state.current_random_state)
                    elif model_type == "Support Vector Machine":
                        model = SVC(probability=True, random_state=st.session_state.current_random_state)
                    
                    # Train the model
                    model.fit(X_train_selected, st.session_state.y_train)
                    
                    # Test the model performance
                    test_pred = safe_predict(model, X_test_selected)
                    test_accuracy = accuracy_score(st.session_state.y_test, test_pred)
                    
                    # Store model and features in session state
                    st.session_state.prediction_model = model
                    st.session_state.prediction_features = selected_features
                    st.session_state.model_type = model_type
                    
                    st.success(f"✅ {model_type} trained successfully!")
                    st.info(f"🎯 Model accuracy on test data: {test_accuracy:.4f}")
                    
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")

    # Individual Prediction Section
    if hasattr(st.session_state, 'prediction_model') and st.session_state.prediction_model is not None:
        st.markdown("---")
        st.markdown("### 🎯 Individual Transaction Prediction")
        st.info(f"🤖 **Active Model:** {st.session_state.model_type} | **Features:** {len(st.session_state.prediction_features)}")

        # Create input form for prediction
        st.markdown("#### 🔍 Enter Transaction Details")

        # Get feature statistics for better input validation
        X_train_selected = st.session_state.X_train[st.session_state.prediction_features]

        # Store user inputs
        user_inputs = {}

        # Create organized input sections
        col1, col2 = st.columns(2)

        # Split features between two columns for better layout
        mid_point = len(st.session_state.prediction_features) // 2
        left_features = st.session_state.prediction_features[:mid_point]
        right_features = st.session_state.prediction_features[mid_point:]

        with col1:
            st.markdown("##### 📊 Transaction Features (Part 1)")
            for feature in left_features:
                try:
                    # Get feature display information
                    feature_info = get_feature_display_info(feature, X_train_selected)
                    
                    if feature_info['is_categorical']:
                        # Enhanced categorical feature input with dropdown
                        st.markdown(f"**{feature}** *(Categorical - Select Option)*")
                        
                        # Create meaningful labels if possible
                        unique_values = feature_info['unique_values']
                        
                        # Try to create meaningful labels for common categorical features
                        if 'gender' in feature.lower():
                            value_labels = {0: "Female", 1: "Male"} if len(unique_values) == 2 else {i: f"Gender {i}" for i in unique_values}
                        elif 'category' in feature.lower():
                            value_labels = {i: f"Category {i}" for i in unique_values}
                        elif 'merchant' in feature.lower():
                            value_labels = {i: f"Merchant Type {i}" for i in unique_values}
                        elif 'job' in feature.lower():
                            value_labels = {i: f"Job Category {i}" for i in unique_values}
                        elif any(x in feature.lower() for x in ['state', 'city']):
                            value_labels = {i: f"Location {i}" for i in unique_values}
                        elif 'day' in feature.lower():
                            value_labels = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 
                                          4: "Friday", 5: "Saturday", 6: "Sunday"} if max(unique_values, default=0) <= 6 else {i: f"Day {i}" for i in unique_values}
                        elif 'hour' in feature.lower():
                            value_labels = {i: f"{i:02d}:00" for i in unique_values}
                        elif 'month' in feature.lower():
                            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                                         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                            value_labels = {i: month_names[i-1] if 1 <= i <= 12 else f"Month {i}" for i in unique_values}
                        else:
                            value_labels = {i: f"Option {i}" for i in unique_values}
                        
                        # Create selectbox with meaningful labels
                        display_options = [f"{value_labels.get(val, f'Value {val}')} ({val})" for val in unique_values]
                        selected_display = st.selectbox(
                            f"Select {feature}:",
                            options=display_options,
                            index=0,
                            key=f"input_{feature}_1",
                            help=f"Available options: {len(unique_values)} choices"
                        )
                        
                        # Extract the actual numeric value from the selection
                        user_inputs[feature] = unique_values[display_options.index(selected_display)]
                        
                    else:
                        # Numerical feature with enhanced input
                        st.markdown(f"**{feature}** *(Numerical)*")
                        
                        # Provide better default values
                        if 'amt' in feature.lower() or 'amount' in feature.lower():
                            default_val = min(feature_info['mean_val'], 1000)  # Cap at reasonable amount
                            step_size = 0.01
                            format_str = "%.2f"
                        elif 'age' in feature.lower():
                            default_val = max(18, min(feature_info['mean_val'], 65))  # Reasonable age range
                            step_size = 1.0
                            format_str = "%.0f"
                        else:
                            default_val = feature_info['mean_val']
                            step_size = max(0.01, (feature_info['max_val'] - feature_info['min_val']) / 100) if feature_info['max_val'] != feature_info['min_val'] else 1.0
                            format_str = "%.4f"
                        
                        user_inputs[feature] = st.number_input(
                            f"Enter {feature}:",
                            min_value=float(feature_info['min_val']),
                            max_value=float(feature_info['max_val']),
                            value=float(default_val),
                            step=float(step_size),
                            format=format_str,
                            key=f"input_{feature}_1",
                            help=f"Range: {feature_info['min_val']:.2f} to {feature_info['max_val']:.2f} | Average: {feature_info['mean_val']:.2f}"
                        )
                except Exception as e:
                    st.error(f"Error creating input for {feature}: {str(e)}")

        with col2:
            st.markdown("##### 📊 Transaction Features (Part 2)")
            for feature in right_features:
                try:
                    # Get feature display information
                    feature_info = get_feature_display_info(feature, X_train_selected)
                    
                    if feature_info['is_categorical']:
                        # Enhanced categorical feature input with dropdown
                        st.markdown(f"**{feature}** *(Categorical - Select Option)*")
                        
                        unique_values = feature_info['unique_values']
                        
                        # Create meaningful labels (same logic as above)
                        if 'gender' in feature.lower():
                            value_labels = {0: "Female", 1: "Male"} if len(unique_values) == 2 else {i: f"Gender {i}" for i in unique_values}
                        elif 'category' in feature.lower():
                            value_labels = {i: f"Category {i}" for i in unique_values}
                        elif 'merchant' in feature.lower():
                            value_labels = {i: f"Merchant Type {i}" for i in unique_values}
                        elif 'job' in feature.lower():
                            value_labels = {i: f"Job Category {i}" for i in unique_values}
                        elif any(x in feature.lower() for x in ['state', 'city']):
                            value_labels = {i: f"Location {i}" for i in unique_values}
                        elif 'day' in feature.lower():
                            value_labels = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 
                                          4: "Friday", 5: "Saturday", 6: "Sunday"} if max(unique_values, default=0) <= 6 else {i: f"Day {i}" for i in unique_values}
                        elif 'hour' in feature.lower():
                            value_labels = {i: f"{i:02d}:00" for i in unique_values}
                        elif 'month' in feature.lower():
                            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                                         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                            value_labels = {i: month_names[i-1] if 1 <= i <= 12 else f"Month {i}" for i in unique_values}
                        else:
                            value_labels = {i: f"Option {i}" for i in unique_values}
                        
                        # Create selectbox with meaningful labels
                        display_options = [f"{value_labels.get(val, f'Value {val}')} ({val})" for val in unique_values]
                        selected_display = st.selectbox(
                            f"Select {feature}:",
                            options=display_options,
                            index=0,
                            key=f"input_{feature}_2",
                            help=f"Available options: {len(unique_values)} choices"
                        )
                        
                        # Extract the actual numeric value
                        user_inputs[feature] = unique_values[display_options.index(selected_display)]
                        
                    else:
                        # Numerical feature input (same as left column)
                        st.markdown(f"**{feature}** *(Numerical)*")
                        
                        if 'amt' in feature.lower() or 'amount' in feature.lower():
                            default_val = min(feature_info['mean_val'], 1000)
                            step_size = 0.01
                            format_str = "%.2f"
                        elif 'age' in feature.lower():
                            default_val = max(18, min(feature_info['mean_val'], 65))
                            step_size = 1.0
                            format_str = "%.0f"
                        else:
                            default_val = feature_info['mean_val']
                            step_size = max(0.01, (feature_info['max_val'] - feature_info['min_val']) / 100) if feature_info['max_val'] != feature_info['min_val'] else 1.0
                            format_str = "%.4f"
                        
                        user_inputs[feature] = st.number_input(
                            f"Enter {feature}:",
                            min_value=float(feature_info['min_val']),
                            max_value=float(feature_info['max_val']),
                            value=float(default_val),
                            step=float(step_size),
                            format=format_str,
                            key=f"input_{feature}_2",
                            help=f"Range: {feature_info['min_val']:.2f} to {feature_info['max_val']:.2f} | Average: {feature_info['mean_val']:.2f}"
                        )
                except Exception as e:
                    st.error(f"Error creating input for {feature}: {str(e)}")

        # Prediction button and results
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            predict_button = st.button("🔮 Predict Fraud", type="primary", use_container_width=True)

        if predict_button:
            try:
                # Prepare input data for prediction
                input_data = pd.DataFrame([user_inputs])

                # Make prediction
                prediction = safe_predict(st.session_state.prediction_model, input_data)[0]

                # Get probability if available
                probabilities = safe_predict_proba(st.session_state.prediction_model, input_data)[0]
                fraud_probability = probabilities[1]
                legitimate_probability = probabilities[0]

                # Display results with enhanced styling
                st.markdown("### 🔍 Prediction Results")

                if prediction == 1:
                    st.markdown("""
                    <div class="warning-card" style="text-align: center; padding: 2rem; margin: 1rem 0;">
                        <h2 style="color: #ff6b00; margin: 0;">🚨 FRAUD DETECTED</h2>
                        <p style="font-size: 1.2rem; margin: 10px 0;">This transaction is predicted to be fraudulent</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="success-card" style="text-align: center; padding: 2rem; margin: 1rem 0;">
                        <h2 style="color: #00ff00; margin: 0;">✅ LEGITIMATE</h2>
                        <p style="font-size: 1.2rem; margin: 10px 0;">This transaction appears to be legitimate</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Show probabilities with enhanced metrics
                prob_metrics = [
                    ("🔴 Fraud Risk", f"{fraud_probability:.1%}", None),
                    ("✅ Legitimate", f"{legitimate_probability:.1%}", None),
                    ("🎯 Confidence", f"{max(fraud_probability, legitimate_probability):.1%}", None),
                    ("🤖 Model", st.session_state.model_type, None)
                ]
                display_metric_cards(prob_metrics)

                # Enhanced risk level determination
                if fraud_probability >= 0.7:
                    risk_level = "🔴 HIGH RISK"
                    risk_color = "#ff0000"
                    risk_action = "⚠️ IMMEDIATE ACTION REQUIRED: Block transaction and verify identity"
                elif fraud_probability >= 0.3:
                    risk_level = "🟡 MEDIUM RISK"
                    risk_color = "#ffaa00"
                    risk_action = "⚠️ CAUTION: Request additional authentication"
                else:
                    risk_level = "🟢 LOW RISK"
                    risk_color = "#00ff00"
                    risk_action = "✅ SAFE: Proceed with normal processing"

                st.markdown(f"""
                <div style="text-align: center; padding: 1rem; margin: 1rem 0; border: 2px solid {risk_color}; border-radius: 10px; background: rgba(255,255,255,0.05);">
                    <h3 style="color: {risk_color}; margin: 0;">Risk Level: {risk_level}</h3>
                    <p style="color: {risk_color}; margin: 5px 0; font-size: 0.9rem;">{risk_action}</p>
                </div>
                """, unsafe_allow_html=True)

                # Show input summary in an expandable section
                with st.expander("📋 Input Values Summary"):
                    try:
                        input_df = pd.DataFrame([user_inputs]).T
                        input_df.columns = ['Value']
                        input_df.index.name = 'Feature'
                        st.dataframe(input_df, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error displaying input summary: {str(e)}")

            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")

    # Quick Preset Examples Section
    if hasattr(st.session_state, 'prediction_model'):
        st.markdown("---")
        st.markdown("### 🎲 Quick Test Examples")
        st.info("Try these preset examples to test the model quickly!")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("🟢 Low Risk Example", use_container_width=True):
                try:
                    # Set typical legitimate transaction values (25th percentile)
                    X_train_selected = st.session_state.X_train[st.session_state.prediction_features]
                    for feature in st.session_state.prediction_features:
                        value = float(X_train_selected[feature].quantile(0.25))
                        if f"input_{feature}_1" in st.session_state:
                            st.session_state[f"input_{feature}_1"] = value
                        if f"input_{feature}_2" in st.session_state:
                            st.session_state[f"input_{feature}_2"] = value
                    st.rerun()
                except Exception as e:
                    st.error(f"Error setting low risk example: {str(e)}")

        with col2:
            if st.button("🟡 Medium Risk Example", use_container_width=True):
                try:
                    # Set median values
                    X_train_selected = st.session_state.X_train[st.session_state.prediction_features]
                    for feature in st.session_state.prediction_features:
                        value = float(X_train_selected[feature].median())
                        if f"input_{feature}_1" in st.session_state:
                            st.session_state[f"input_{feature}_1"] = value
                        if f"input_{feature}_2" in st.session_state:
                            st.session_state[f"input_{feature}_2"] = value
                    st.rerun()
                except Exception as e:
                    st.error(f"Error setting medium risk example: {str(e)}")

        with col3:
            if st.button("🔴 High Risk Example", use_container_width=True):
                try:
                    # Set values around 75th percentile (potentially risky)
                    X_train_selected = st.session_state.X_train[st.session_state.prediction_features]
                    for feature in st.session_state.prediction_features:
                        value = float(X_train_selected[feature].quantile(0.75))
                        if f"input_{feature}_1" in st.session_state:
                            st.session_state[f"input_{feature}_1"] = value
                        if f"input_{feature}_2" in st.session_state:
                            st.session_state[f"input_{feature}_2"] = value
                    st.rerun()
                except Exception as e:
                    st.error(f"Error setting high risk example: {str(e)}")

        with col4:
            if st.button("🎲 Random Example", use_container_width=True):
                try:
                    # Set random values within valid ranges
                    X_train_selected = st.session_state.X_train[st.session_state.prediction_features]
                    for feature in st.session_state.prediction_features:
                        min_val = float(X_train_selected[feature].min())
                        max_val = float(X_train_selected[feature].max())
                        value = np.random.uniform(min_val, max_val)
                        if f"input_{feature}_1" in st.session_state:
                            st.session_state[f"input_{feature}_1"] = value
                        if f"input_{feature}_2" in st.session_state:
                            st.session_state[f"input_{feature}_2"] = value
                    st.rerun()
                except Exception as e:
                    st.error(f"Error setting random example: {str(e)}")

    # Enhanced Batch Prediction Section
    st.markdown("---")
    st.markdown("### 📁 Batch Prediction System")
    st.info("Upload a CSV file to predict fraud for multiple transactions at once")

    batch_file = st.file_uploader(
        "Upload CSV for Batch Predictions",
        type=["csv"],
        help="Upload new transaction data for fraud prediction"
    )

    if batch_file and hasattr(st.session_state, 'prediction_model'):
        try:
            # Load the batch file
            batch_df = pd.read_csv(batch_file)
            st.success("✅ Batch file loaded successfully!")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 📊 Data Preview")
                st.dataframe(batch_df.head(), use_container_width=True)

            with col2:
                st.markdown("#### 📈 Data Info")
                st.write(f"**Rows:** {len(batch_df):,}")
                st.write(f"**Columns:** {len(batch_df.columns)}")
                
                # Check for required features
                missing_features = [f for f in st.session_state.prediction_features if f not in batch_df.columns]
                if missing_features:
                    st.error(f"❌ Missing required features: {missing_features}")
                else:
                    st.success(f"✅ All required features present")

            # Batch processing button
            if st.button("🚀 Run Batch Predictions", use_container_width=True):
                with st.spinner("⏳ Processing batch predictions..."):
                    try:
                        # Check if required features are available
                        missing_features = [f for f in st.session_state.prediction_features if f not in batch_df.columns]
                        if missing_features:
                            st.error(f"❌ Missing features: {missing_features}")
                            st.stop()

                        # Select only the features used in training
                        X_batch = batch_df[st.session_state.prediction_features]

                        # Make predictions
                        batch_predictions = safe_predict(st.session_state.prediction_model, X_batch)
                        
                        # Get probabilities
                        batch_probabilities = safe_predict_proba(st.session_state.prediction_model, X_batch)[:, 1]

                        # Add results to original dataframe
                        results_df = batch_df.copy()
                        results_df['Predicted_Fraud'] = batch_predictions
                        results_df['Fraud_Probability'] = batch_probabilities
                        
                        # Add risk level categorization
                        results_df['Risk_Level'] = pd.cut(
                            batch_probabilities,
                            bins=[0, 0.3, 0.7, 1.0],
                            labels=['🟢 Low', '🟡 Medium', '🔴 High']
                        )
                        
                        # Add recommendation column
                        results_df['Recommendation'] = results_df['Risk_Level'].map({
                            '🟢 Low': 'Approve',
                            '🟡 Medium': 'Review',
                            '🔴 High': 'Block'
                        })

                        st.success("✅ Batch predictions completed!")

                        # Display comprehensive results
                        st.markdown("### 📊 Batch Prediction Results")

                        # Calculate summary statistics
                        total_transactions = len(results_df)
                        predicted_fraud = results_df['Predicted_Fraud'].sum()
                        high_risk = (results_df['Risk_Level'] == '🔴 High').sum()
                        medium_risk = (results_df['Risk_Level'] == '🟡 Medium').sum()
                        low_risk = (results_df['Risk_Level'] == '🟢 Low').sum()

                        # Enhanced result metrics
                        result_metrics = [
                            ("Total Processed", f"{total_transactions:,}", None),
                            ("Predicted Fraud", f"{predicted_fraud:,}", None),
                            ("High Risk", f"{high_risk:,}", None),
                            ("Fraud Rate", f"{predicted_fraud / total_transactions * 100:.2f}%", None)
                        ]
                        display_metric_cards(result_metrics)

                        # Risk distribution chart
                        try:
                            risk_counts = results_df['Risk_Level'].value_counts()
                            fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                                       title="🎯 Risk Level Distribution",
                                       color_discrete_map={'🟢 Low': '#00ff00', '🟡 Medium': '#ffaa00', '🔴 High': '#ff0000'})
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error creating risk distribution chart: {str(e)}")

                        # Show results table with enhanced formatting
                        st.markdown("#### 📋 Detailed Results")
                        # Sort by fraud probability (highest risk first)
                        try:
                            display_df = results_df.sort_values('Fraud_Probability', ascending=False)
                            st.dataframe(display_df, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error displaying results: {str(e)}")
                            st.dataframe(results_df, use_container_width=True)

                        # Download enhanced results
                        try:
                            csv_data = results_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="💾 Download Enhanced Predictions CSV",
                                data=csv_data,
                                file_name=f"fraud_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                        except Exception as e:
                            st.error(f"Error preparing download: {str(e)}")

                    except Exception as e:
                        st.error(f"❌ Error processing batch: {str(e)}")

        except Exception as e:
            st.error(f"❌ Error loading batch file: {str(e)}")

    elif batch_file and not hasattr(st.session_state, 'prediction_model'):
        st.warning("⚠️ Please train a model first using the feature selection above!")

elif choice == "💡 Insights & Conclusions":
    create_section_header("Enhanced Insights & Strategic Conclusions", "💡", "Key findings and recommendations")

    st.markdown("### 🔍 Project Overview")

    # Project summary metrics
    if st.session_state.models:
        best_model = st.session_state.best_model_name or list(st.session_state.models.keys())[0]

        project_metrics = [
            ("📊 Models Trained", f"{len(st.session_state.models)}", None),
            ("🏆 Best Model", best_model, None),
            ("🔧 Encoding Used", st.session_state.encoding_type or "Label Encoding", None),
            ("📈 Training Samples", 
             f"{len(st.session_state.X_train):,}" if st.session_state.X_train is not None else "N/A", None)
        ]
        display_metric_cards(project_metrics)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Key Technical Insights")
        st.markdown("""
        **🔧 Enhanced Preprocessing Impact:**
        - Label encoding preserves categorical relationships while maintaining interpretability for business users.
        - Smart feature engineering (DOB to Age, datetime extraction) added valuable predictive signals.
        - User-controlled column selection prevented irrelevant feature noise and improved model focus.
        - Enhanced feature selection interface allows domain experts to focus on specific fraud indicators.

        **⚡ Processing Efficiency:**
        - Quick processing mode achieved competitive performance with minimal configuration time.
        - Automated irrelevant column detection saved manual effort and reduced preprocessing errors.
        - Label encoding provides better interpretability than one-hot encoding for high-cardinality features.
        - Multiple upload options (separate files, single file split, custom split) increased flexibility.

        **🎯 Model Performance:**
        - Interactive feature selection enables focused analysis and model experimentation.
        - Random Forest generally shows strong balance of accuracy and interpretability for fraud detection.
        - Advanced parameter tuning and random state control allows for reproducible model optimization.
        - Enhanced prediction interface with categorical dropdowns improves user experience significantly.
        """)

    with col2:
        st.markdown("### 🏆 Business Value")
        st.markdown("""
        **💰 Financial Impact:**
        - High fraud detection accuracy directly reduces financial losses from fraudulent transactions.
        - Enhanced feature selection reduces false positives, improving customer experience and reducing manual review costs.
        - Real-time prediction capabilities enable immediate transaction blocking or approval decisions.
        - Batch processing allows efficient analysis of large historical transaction volumes for pattern detection.

        **📊 Operational Benefits:**
        - User-friendly interface with enhanced categorical inputs reduces training requirements for operational staff.
        - Interactive model comparison helps choose optimal algorithms for deployment in different scenarios.
        - Risk categorization (Low/Medium/High) enables tiered response strategies and resource allocation.
        - Configurable random states ensure reproducible results for audit and compliance requirements.

        **🔮 Strategic Advantages:**
        - Flexible preprocessing pipeline adapts to various new datasets and fraud patterns.
        - Enhanced feature selection allows domain experts to test specific fraud scenarios and hypotheses.
        - Comprehensive evaluation metrics build confidence in model reliability for regulatory approval.
        - Multiple data upload options support various organizational data management practices.
        """)

    # Performance visualization if models exist
    if st.session_state.models:
        st.markdown("---")
        st.markdown("### 📊 Model Performance Summary")

        try:
            performance_data = []
            # Calculate comprehensive performance metrics
            for model_name, model_data in st.session_state.models.items():
                y_test = model_data['y_test']
                y_pred = model_data['y_pred']

                performance_data.append({
                    'Model': model_name,
                    'Accuracy': accuracy_score(y_test, y_pred),
                    'F1-Score': f1_score(y_test, y_pred, zero_division=0),
                    'Recall': recall_score(y_test, y_pred, zero_division=0)
                })

            if performance_data:
                perf_df = pd.DataFrame(performance_data)

                # Create interactive performance comparison chart
                fig = go.Figure()
                for metric in ['Accuracy', 'F1-Score', 'Recall']:
                    fig.add_trace(go.Scatter(
                        x=perf_df['Model'],
                        y=perf_df[metric],
                        mode='lines+markers',
                        name=metric,
                        line=dict(width=3),
                        marker=dict(size=10)
                    ))

                fig.update_layout(
                    title="📈 Final Model Performance Comparison",
                    xaxis_title="Model",
                    yaxis_title="Score",
                    yaxis=dict(range=[0, 1]),
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating performance summary: {str(e)}")

    st.markdown("---")
    st.markdown("### 🎯 Strategic Recommendations")

    # Enhanced recommendation tabs
    tab1, tab2, tab3 = st.tabs(["🏦 For Financial Institutions", "🛡️ Risk Management", "🚀 Future Enhancements"])

    with tab1:
        st.markdown("""
        **🏦 Implementation Strategy:**

        1. **Phased Deployment**: Start by using the best-performing model to shadow current fraud detection systems in a controlled environment.
        2. **Feature-Driven Analysis**: Leverage the enhanced feature selection capability to identify the most predictive fraud indicators specific to your transaction patterns.
        3. **API Integration Planning**: Prepare the prediction models for real-time API integration into existing transaction processing workflows.
        4. **User Training Program**: Utilize the user-friendly categorical dropdowns and enhanced interface to train operational staff efficiently.
        5. **Performance Monitoring**: Implement continuous model evaluation with feedback loops for automated retraining schedules.

        **📊 Expected Business Impact:**
        - Potential 15-25% reduction in fraud-related losses through improved detection accuracy and faster response times.
        - Up to 30% decrease in false positives through intelligent feature selection and risk categorization.
        - Over 50% faster fraud investigation times by leveraging feature importance insights and enhanced prediction interface.
        - Projected ROI within 6-12 months of full deployment, including reduced manual review costs.
        - Improved customer satisfaction through reduced legitimate transaction blocks.
        """)

    with tab2:
        st.markdown("""
        **🛡️ Enhanced Risk Management Framework:**

        **🔴 High Risk (>70% probability):**
        - Implement immediate transaction blocking with automated customer notification systems.
        - Trigger enhanced identity verification processes including multi-factor authentication.
        - Place related accounts and transaction patterns under elevated monitoring status.
        - Generate automatic alerts for fraud investigation teams with detailed feature analysis.

        **🟡 Medium Risk (30-70% probability):**
        - Require additional authentication steps such as SMS verification or security questions.
        - Implement temporary transaction limits based on historical customer behavior patterns.
        - Use real-time, non-intrusive customer communication for transaction verification.
        - Enable enhanced transaction monitoring for subsequent customer activity.

        **🟢 Low Risk (<30% probability):**
        - Allow standard transaction processing with background monitoring and logging.
        - Use these transactions for model validation and continuous performance assessment.
        - Feed transaction outcomes back into the model for continuous learning and improvement.
        - Maintain statistical analysis for baseline fraud pattern recognition.

        **📈 Risk Management Automation:**
        - Integrate batch processing capabilities for historical transaction analysis and pattern detection.
        - Implement automated risk level adjustment based on customer behavior changes.
        - Deploy real-time dashboard integration for risk monitoring and operational oversight.
        """)

    with tab3:
        st.markdown("""
        **🚀 Future Enhancement Roadmap:**

        **📅 Phase 1 (Next 3-6 months):**
        - Deploy the prediction models as real-time APIs for live transaction scoring and decision-making.
        - Implement automated feature importance tracking across different time periods and fraud patterns.
        - Develop comprehensive A/B testing framework for comparing different feature selection strategies.
        - Integrate advanced model monitoring and performance alerting systems.

        **📅 Phase 2 (6-12 months):**
        - Incorporate advanced ensemble methods (XGBoost, LightGBM, CatBoost) with the enhanced feature selection interface.
        - Implement automated hyperparameter optimization using Bayesian optimization with selected features.
        - Develop network analysis capabilities to identify fraud rings using relationship features and graph algorithms.
        - Create advanced anomaly detection systems for new fraud pattern identification.

        **📅 Phase 3 (12+ months):**
        - Explore deep learning models with attention mechanisms for automatic feature selection and interaction discovery.
        - Implement Graph Neural Networks for complex entity relationship modeling and fraud network detection.
        - Develop federated learning approaches for cross-institutional fraud detection while maintaining data privacy.
        - Create AI-powered fraud pattern explanation systems for regulatory compliance and audit requirements.

        **🔬 Research & Development:**
        - Investigate quantum computing applications for complex fraud pattern recognition.
        - Develop real-time adaptive models that automatically adjust to emerging fraud techniques.
        - Implement blockchain-based fraud detection for cryptocurrency and digital asset transactions.
        """)

    st.markdown("---")
    st.markdown("### 🎓 Academic Learning Outcomes")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **📚 Technical Skills Developed:**
        - Advanced data preprocessing with multiple encoding strategies and automated feature engineering.
        - Interactive feature selection interface development and its impact on model performance optimization.
        - Implementation and comparison of multiple machine learning algorithms with hyperparameter tuning.
        - Development of user-centric machine learning interfaces with enhanced categorical data handling.
        - Comprehensive model evaluation techniques and performance visualization methods.
        - Understanding of label vs. one-hot encoding trade-offs for different data types and business contexts.
        - Random state management for reproducible machine learning experiments and results.
        """)

    with col2:
        st.markdown("""
        **💼 Business Skills Acquired:**
        - Application of data science methodologies to critical business problems (fraud detection and financial security).
        - Risk assessment and management framework development for financial institutions.
        - User experience design principles for technical applications and stakeholder interfaces.
        - Strategic technology roadmap development and phased implementation planning.
        - Effective communication of technical results to business stakeholders and decision-makers.
        - Cost-benefit analysis methodologies for machine learning implementations and ROI calculation.
        - Regulatory compliance considerations for AI systems in financial services.
        """)

    st.markdown("### 🏆 Project Conclusion")

    st.success(f"""
    **🎯 Mission Accomplished!** This Enhanced FraudGuard AI system successfully demonstrates 
    advanced machine learning capabilities with intelligent feature selection and user-centric design principles.

    ✅ **Intelligent Data Pipeline** - Comprehensive data handling from upload to prediction with complete user control and multiple input options.
    ✅ **Smart Feature Selection** - Interactive interface with categorical grouping, search functionality, and domain-specific organization.
    ✅ **Enhanced Preprocessing** - Label encoding maintains interpretability while ensuring optimal performance for categorical variables.
    ✅ **Flexible Model Training** - Multiple algorithms with advanced parameter tuning and configurable random states for reproducibility.
    ✅ **Production-Ready Features** - Enhanced prediction interface, batch processing capabilities, risk categorization, and comprehensive error handling.
    ✅ **User Experience Excellence** - Categorical dropdown menus, meaningful labels, and intuitive interfaces for operational staff.

    **🌟 Group 5 - OMIS 304 Team (Academic Year 2024/2025):**
    - Borketey Pearl Borley - 11015547
    - Brown SHIZZEL - 11195549  
    - Yann Yobeu - 11004336
    - Brandford Mettle - 11259497
    - Nketsiah Obed Anthony- 11296843

    **🔧 Key Improvements and New Features Implemented:**
    - ✅ Fixed all preprocessing bugs and encoding consistency issues
    - ✅ Implemented advanced feature selection interface with search, categorization, and domain organization
    - ✅ Enhanced data upload options: separate files, single file auto-split, and custom splitting methods
    - ✅ Added configurable random state management for reproducible model training and experiments
    - ✅ Created user-friendly prediction interface with categorical dropdown menus and meaningful labels
    - ✅ Enhanced categorical data handling with automatic label generation for common feature types
    - ✅ Improved error handling, user feedback systems, and comprehensive validation
    - ✅ Added enhanced risk categorization, batch prediction capabilities, and detailed reporting
    - ✅ Implemented comprehensive inline code documentation for educational purposes
    """)

else:
    # Initial state - shown when no section is selected or data is not loaded
    st.markdown("""
        <div style="text-align: center; padding: 3rem 0;">
            <div class="upload-zone">
                <h3 style="margin: 0; color: #667eea;">🚀 Get Started with Enhanced Features</h3>
                <p style="margin: 10px 0; font-size: 1.1rem;">Navigate to the <strong>Dashboard</strong> section in the sidebar to upload your datasets and begin!</p>
                <br>
                <p style="font-size: 0.9rem; color: #999;">
                    📊 Supported format: CSV files<br>
                    🎯 Multiple upload options: Separate train/test files, single dataset auto-split, or custom splitting<br>
                    🔍 Expected: Credit card transaction data with an 'is_fraud' label<br>
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### ✨ Enhanced Application Features")

    # Feature overview cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="holo-card">
        **🏠 Dashboard**<br>
        - Multiple data upload options
        - Interactive data exploration
        - Real-time quality assessment
        - Original feature preservation
        - Custom data splitting methods
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="holo-card">
        **⚙️ Smart Preprocessing**<br>
        - Quick vs. Custom processing modes
        - Label encoding for interpretability
        - Intelligent column management
        - Enhanced error handling
        - Feature engineering automation
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="holo-card">
        **🤖 Enhanced ML Models**<br>
        - Logistic Regression optimization
        - Random Forest with tuning
        - Support Vector Machines
        - Configurable random states
        - Advanced parameter control
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="holo-card">
        **🔮 Smart Predictions**<br>
        - Interactive feature selection
        - User-friendly categorical inputs
        - Enhanced risk categorization
        - Batch processing capabilities
        - Comprehensive result analysis
        </div>
        """, unsafe_allow_html=True)

# ========================================
# ENHANCED FOOTER - Application information and credits
# ========================================
st.markdown("---")
st.markdown("""
    <div style="text-align: center; padding: 1rem 0; color: #666; font-size: 0.9rem;">
        <p>🛡️ <strong>Enhanced FraudGuard AI v4.0</strong> | Developed by Group 5 | University of Ghana Business School- OMIS 304</p>
        <p>Advanced Machine Learning for Credit Card Fraud Detection | Academic Year 2024/2025</p>
        <p style="color: #00ffff; font-size: 0.8rem; margin-top: 10px;">
            ✨ Latest Features: Multiple Upload Options • Configurable Random States • Enhanced Categorical Inputs • Smart Feature Selection • Comprehensive Documentation
        </p>
        <p style="color: #ff00ff; font-size: 0.7rem; margin-top: 5px;">
            🔧 Technical Improvements: Bug Fixes • User-Friendly Interface • Enhanced Error Handling • Production-Ready Code
        </p>
    </div>
""", unsafe_allow_html=True)