import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="Telco Churn Analysis", page_icon="📊", layout="wide")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset file not found. Please ensure 'WA_Fn-UseC_-Telco-Customer-Churn.csv' is in the same directory.")
        return None

# =========================
# PREPROCESSING FOR TRAINING
# =========================
def preprocess_data(df):
    df = df.copy()
    
    # Keep original categorical columns for filters and display
    df['gender_raw'] = df['gender']
    df['InternetService_raw'] = df['InternetService']
    df['Contract_raw'] = df['Contract']
    df['PaymentMethod_raw'] = df['PaymentMethod']
    
    # Create a string label for Churn for better plotting
    df['Churn_Label'] = df['Churn']
    
    # Convert TotalCharges to numeric (handle spaces)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Encode categorical columns for modeling
    df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
    df['Partner'] = df['Partner'].map({'No': 0, 'Yes': 1})
    df['Dependents'] = df['Dependents'].map({'No': 0, 'Yes': 1})
    df['PhoneService'] = df['PhoneService'].map({'No': 0, 'Yes': 1})
    df['MultipleLines'] = df['MultipleLines'].map({'No phone service': 0, 'No': 1, 'Yes': 2})
    df['InternetService'] = df['InternetService'].map({'DSL': 0, 'Fiber optic': 1, 'No': 2})
    
    # Encode all internet service related columns
    for col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
        if col in df.columns:
            df[col] = df[col].map({'No internet service': 0, 'No': 1, 'Yes': 2})
    
    df['PaperlessBilling'] = df['PaperlessBilling'].map({'No': 0, 'Yes': 1})
    df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
    df['Contract'] = df['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    df['PaymentMethod'] = df['PaymentMethod'].map({
        'Electronic check': 0,
        'Mailed check': 1,
        'Bank transfer (automatic)': 2,
        'Credit card (automatic)': 3
    })
    
    # Drop rows with missing values
    df = df.dropna()
    
    return df

# =========================
# CHURN PREDICTION MODEL
# =========================
@st.cache_resource
def train_churn_model(df, model_type='Logistic Regression'):
    df = df.copy()
    
    # Drop raw categorical columns, labels, and customerID for training
    cols_to_drop = ['gender_raw', 'InternetService_raw', 'Contract_raw', 'PaymentMethod_raw', 'Churn_Label', 'customerID']
    for col in cols_to_drop:
        if col in df.columns:
            df = df.drop(col, axis=1)
    
    # Define features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn'].astype(int)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    if model_type == 'Logistic Regression':
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    
    model.fit(X_train_scaled, y_train)
    
    # Calculate metrics
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Feature importance
    feature_names = X.columns.tolist()
    if model_type == 'Random Forest':
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return model, scaler, accuracy, conf_matrix, feature_importance, X.columns.tolist()

# =========================
# VISUALIZATION FUNCTIONS (ALTAIR)
# =========================

def plot_churn_distribution_altair(df):
    # Prepare data for Churn Pie/Donut Chart
    churn_counts = df['Churn_Label'].value_counts().reset_index()
    churn_counts.columns = ['Churn Status', 'Count']
    
    # Donut Chart
    base = alt.Chart(churn_counts).encode(
        theta=alt.Theta("Count", stack=True)
    )
    
    pie = base.mark_arc(innerRadius=50).encode(
        color=alt.Color("Churn Status", scale=alt.Scale(domain=['No', 'Yes'], range=['#2ecc71', '#e74c3c'])),
        order=alt.Order("Count", sort="descending"),
        tooltip=["Churn Status", "Count", alt.Tooltip("Count", format=",")]
    ).properties(title="Overall Churn Distribution")
    
    # Prepare data for Gender Bar Chart
    if 'gender_raw' in df.columns:
        gender_data = df.groupby(['gender_raw', 'Churn_Label']).size().reset_index(name='Count')
        # Calculate percentages
        gender_totals = gender_data.groupby('gender_raw')['Count'].transform('sum')
        gender_data['Percent'] = gender_data['Count'] / gender_totals
        
        bar = alt.Chart(gender_data).mark_bar().encode(
            x=alt.X('gender_raw', title='Gender'),
            y=alt.Y('Percent', axis=alt.Axis(format='%')),
            color=alt.Color("Churn_Label", title="Churn", scale=alt.Scale(domain=['No', 'Yes'], range=['#2ecc71', '#e74c3c'])),
            tooltip=['gender_raw', 'Churn_Label', alt.Tooltip('Percent', format='.1%'), 'Count']
        ).properties(title="Churn Rate by Gender")
        
        return pie, bar
    
    return pie, None

def plot_churn_by_feature_altair(df, feature, title):
    if feature not in df.columns:
        st.warning(f"Feature '{feature}' not found.")
        return None
    
    # Aggregate data to calculate mean churn rate
    chart_data = df.groupby(feature)['Churn'].mean().reset_index()
    chart_data.columns = [feature, 'Churn Rate']
    
    chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X(feature, sort='-y'),
        y=alt.Y('Churn Rate', axis=alt.Axis(format='%')),
        color=alt.value('#e74c3c'),
        tooltip=[feature, alt.Tooltip('Churn Rate', format='.1%')]
    ).properties(
        title=title,
        height=300
    )
    
    # Add a rule for average churn
    avg_churn = df['Churn'].mean()
    rule = alt.Chart(pd.DataFrame({'y': [avg_churn]})).mark_rule(color='blue', strokeDash=[5, 5]).encode(
        y='y'
    )
    
    return chart + rule

def plot_numeric_distribution_altair(df, feature):
    # Histogram
    hist = alt.Chart(df).mark_bar(opacity=0.6).encode(
        x=alt.X(feature, bin=alt.Bin(maxbins=30)),
        y='count()',
        color=alt.Color('Churn_Label', scale=alt.Scale(domain=['No', 'Yes'], range=['#2ecc71', '#e74c3c'])),
        tooltip=[feature, 'Churn_Label', 'count()']
    ).properties(
        title=f'{feature} Distribution',
        width=350,
        height=300
    ).interactive()
    
    # Boxplot
    box = alt.Chart(df).mark_boxplot().encode(
        x=alt.X('Churn_Label', title='Churn'),
        y=feature,
        color=alt.Color('Churn_Label', legend=None, scale=alt.Scale(domain=['No', 'Yes'], range=['#2ecc71', '#e74c3c']))
    ).properties(
        title=f'{feature} Boxplot',
        width=350,
        height=300
    )
    
    return hist, box

def plot_confusion_matrix_altair(conf_matrix):
    # Convert matrix to Tidy DataFrame for Altair
    cm_df = pd.DataFrame(conf_matrix, index=['No Churn', 'Churn'], columns=['No Churn', 'Churn'])
    cm_df = cm_df.reset_index().rename(columns={'index': 'Actual'})
    cm_data = cm_df.melt(id_vars='Actual', var_name='Predicted', value_name='Count')
    
    base = alt.Chart(cm_data).encode(
        x='Predicted:O',
        y='Actual:O'
    )
    
    heatmap = base.mark_rect().encode(
        color=alt.Color('Count', scale=alt.Scale(scheme='blues'))
    )
    
    text = base.mark_text(size=20).encode(
        text='Count',
        color=alt.condition(alt.datum.Count > cm_data['Count'].max()/2, alt.value('white'), alt.value('black'))
    )
    
    return (heatmap + text).properties(title="Confusion Matrix", width=400, height=400)

def plot_feature_importance_altair(feature_importance, top_n=10):
    top_features = feature_importance.head(top_n)
    
    chart = alt.Chart(top_features).mark_bar().encode(
        x=alt.X('importance', title='Importance Score'),
        y=alt.Y('feature', sort='-x', title='Feature'),
        color=alt.Color('importance', scale=alt.Scale(scheme='blues'), legend=None),
        tooltip=['feature', alt.Tooltip('importance', format='.4f')]
    ).properties(
        title=f'Top {top_n} Features Affecting Churn',
        height=400
    )
    
    return chart

def plot_correlation_heatmap_altair(df_filtered):
    # Prepare correlation matrix
    df_corr = df_filtered.copy()
    cols_to_drop = ['gender_raw', 'InternetService_raw', 'Contract_raw', 'PaymentMethod_raw', 'customerID', 'Churn_Label']
    for col in cols_to_drop:
        if col in df_corr.columns:
            df_corr = df_corr.drop(col, axis=1)
            
    # Calculate correlations with Churn only
    correlations = df_corr.corr()[['Churn']].reset_index()
    correlations.columns = ['Feature', 'Correlation']
    correlations = correlations[correlations['Feature'] != 'Churn'].sort_values('Correlation', ascending=False)
    
    chart = alt.Chart(correlations).mark_bar().encode(
        x=alt.X('Correlation', title='Correlation Coefficient'),
        y=alt.Y('Feature', sort='-x'),
        color=alt.Color('Correlation', scale=alt.Scale(scheme='redblue', domain=[-1, 1])),
        tooltip=['Feature', alt.Tooltip('Correlation', format='.3f')]
    ).properties(
        title='Feature Correlation with Churn',
        height=500
    )
    return chart

# =========================
# MAIN APP
# =========================
def app():
    st.title("📊 Telco Customer Churn Analysis and Prediction")
    st.markdown("### Analyze customer churn patterns and predict future churn")
    
    # Load data
    df_raw = load_data()
    if df_raw is None:
        return
    
    df = preprocess_data(df_raw)
    
    # Sidebar
    st.sidebar.title("🔍 Navigation & Filters")
    page = st.sidebar.radio("Select Page", ["📈 Dashboard", "🔬 Exploratory Analysis", "🤖 Churn Prediction", "📊 Model Performance"])
    
    st.sidebar.markdown("---")
    st.sidebar.header("Data Filters")
    
    # Filters
    gender_filter = st.sidebar.selectbox("Gender", options=["All", "Female", "Male"])
    internet_filter = st.sidebar.selectbox("Internet Service", options=["All", "DSL", "Fiber optic", "No"])
    contract_filter = st.sidebar.selectbox("Contract Type", options=["All", "Month-to-month", "One year", "Two year"])
    senior_filter = st.sidebar.selectbox("Senior Citizen", options=["All", "Yes", "No"])
    
    # Apply filters
    df_filtered = df.copy()
    if gender_filter != "All":
        df_filtered = df_filtered[df_filtered['gender_raw'] == gender_filter]
    if internet_filter != "All":
        df_filtered = df_filtered[df_filtered['InternetService_raw'] == internet_filter]
    if contract_filter != "All":
        df_filtered = df_filtered[df_filtered['Contract_raw'] == contract_filter]
    if senior_filter != "All":
        senior_val = 1 if senior_filter == "Yes" else 0
        df_filtered = df_filtered[df_filtered['SeniorCitizen'] == senior_val]
    
    # Display filtered count
    st.sidebar.info(f"Showing {len(df_filtered)} of {len(df)} customers")
    
    # =========================
    # PAGE 1: DASHBOARD
    # =========================
    if page == "📈 Dashboard":
        st.header("Dashboard Overview")
        
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            churn_rate = df_filtered['Churn'].mean() * 100
            st.metric("Churn Rate", f"{churn_rate:.2f}%")
        
        with col2:
            total_customers = len(df_filtered)
            st.metric("Total Customers", f"{total_customers:,}")
        
        with col3:
            avg_tenure = df_filtered['tenure'].mean()
            st.metric("Avg Tenure (months)", f"{avg_tenure:.1f}")
        
        with col4:
            avg_monthly = df_filtered['MonthlyCharges'].mean()
            st.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")
        
        st.markdown("---")
        
        # Churn Distribution
        st.subheader("📊 Churn Distribution & Demographics")
        # Get the two separate charts
        pie_chart, bar_chart = plot_churn_distribution_altair(df_filtered)
        
        # Create Streamlit columns
        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(pie_chart, use_container_width=True)
        with c2:
            if bar_chart:
                st.altair_chart(bar_chart, use_container_width=True)
        
        st.markdown("---")
        
        # Two columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Churn by Contract Type")
            chart = plot_churn_by_feature_altair(df_filtered, 'Contract_raw', 'Churn Rate by Contract')
            if chart:
                st.altair_chart(chart, use_container_width=True)
        
        with col2:
            st.subheader("Churn by Internet Service")
            chart = plot_churn_by_feature_altair(df_filtered, 'InternetService_raw', 'Churn Rate by Internet Service')
            if chart:
                st.altair_chart(chart, use_container_width=True)
        
        st.markdown("---")
        
        # Payment method analysis
        st.subheader("Churn Rate by Payment Method")
        chart = plot_churn_by_feature_altair(df_filtered, 'PaymentMethod_raw', 'Churn Rate by Payment Method')
        if chart:
            st.altair_chart(chart, use_container_width=True)
    
    # =========================
    # PAGE 2: EXPLORATORY ANALYSIS
    # =========================
    elif page == "🔬 Exploratory Analysis":
        st.header("Exploratory Data Analysis")
        
        # Dataset preview
        st.subheader("📋 Dataset Preview")
        st.dataframe(df_raw.head(10), use_container_width=True)
        
        # Dataset info
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Dataset Statistics")
            st.write(f"**Total Rows:** {len(df_raw)}")
            st.write(f"**Total Columns:** {len(df_raw.columns)}")
            st.write(f"**Missing Values:** {df_raw.isnull().sum().sum()}")
        
        with col2:
            st.subheader("Churn Summary")
            churn_summary = df_raw['Churn'].value_counts()
            st.write(f"**No Churn:** {churn_summary.get('No', 0)}")
            st.write(f"**Churn:** {churn_summary.get('Yes', 0)}")
            st.write(f"**Churn Rate:** {(churn_summary.get('Yes', 0) / len(df_raw) * 100):.2f}%")
        
        st.markdown("---")
        
        # Numeric feature analysis
        st.subheader("📈 Numeric Features Analysis")
        numeric_feature = st.selectbox("Select Numeric Feature", 
                                       options=['tenure', 'MonthlyCharges', 'TotalCharges'])
        
        hist_chart, box_chart = plot_numeric_distribution_altair(df_filtered, numeric_feature)
        c3, c4 = st.columns(2)

        with c3:
            st.altair_chart(hist_chart, use_container_width=True)
        with c4:
            st.altair_chart(box_chart, use_container_width=True)
        
        st.markdown("---")
        
        # Correlation with churn
        st.subheader("🔗 Feature Correlation with Churn")
        chart = plot_correlation_heatmap_altair(df_filtered)
        st.altair_chart(chart, use_container_width=True)
    
    # =========================
    # PAGE 3: CHURN PREDICTION
    # =========================
    elif page == "🤖 Churn Prediction":
        st.header("Churn Prediction Model")
        
        # Model selection
        model_type = st.selectbox("Select Model", ["Logistic Regression", "Random Forest"])
        
        # Train model
        with st.spinner("Training model..."):
            model, scaler, accuracy, conf_matrix, feature_importance, feature_names = train_churn_model(df, model_type)
        
        st.success(f"✅ Model trained successfully with **{accuracy*100:.2f}%** accuracy!")
        
        st.markdown("---")
        
        # User input for prediction
        st.subheader("🧮 Predict Customer Churn")
        st.write("Enter customer details to predict churn probability:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            input_gender = st.selectbox("Gender", ["Female", "Male"])
            input_senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            input_partner = st.selectbox("Partner", ["No", "Yes"])
            input_dependents = st.selectbox("Dependents", ["No", "Yes"])
            input_tenure = st.slider("Tenure (months)", 0, 72, 12)
        
        with col2:
            input_phone = st.selectbox("Phone Service", ["No", "Yes"])
            input_multiple = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
            input_internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            input_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
            input_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
        
        with col3:
            input_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
            input_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
            input_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
            input_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
            input_contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        
        col4, col5 = st.columns(2)
        with col4:
            input_paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
            input_payment = st.selectbox("Payment Method", 
                                        ["Electronic check", "Mailed check", 
                                         "Bank transfer (automatic)", "Credit card (automatic)"])
        
        with col5:
            input_monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
            input_total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=800.0)
        
        # Prepare input data
        if st.button("🔮 Predict Churn", type="primary"):
            # Encode inputs
            input_data = pd.DataFrame([{
                'gender': 1 if input_gender == 'Male' else 0,
                'SeniorCitizen': 1 if input_senior == 'Yes' else 0,
                'Partner': 1 if input_partner == 'Yes' else 0,
                'Dependents': 1 if input_dependents == 'Yes' else 0,
                'tenure': input_tenure,
                'PhoneService': 1 if input_phone == 'Yes' else 0,
                'MultipleLines': {'No phone service': 0, 'No': 1, 'Yes': 2}[input_multiple],
                'InternetService': {'DSL': 0, 'Fiber optic': 1, 'No': 2}[input_internet],
                'OnlineSecurity': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_security],
                'OnlineBackup': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_backup],
                'DeviceProtection': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_protection],
                'TechSupport': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_support],
                'StreamingTV': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_tv],
                'StreamingMovies': {'No internet service': 0, 'No': 1, 'Yes': 2}[input_movies],
                'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2}[input_contract],
                'PaperlessBilling': 1 if input_paperless == 'Yes' else 0,
                'PaymentMethod': {
                    'Electronic check': 0, 'Mailed check': 1,
                    'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3
                }[input_payment],
                'MonthlyCharges': input_monthly,
                'TotalCharges': input_total
            }])
            
            # Ensure correct column order
            input_data = input_data[feature_names]
            
            # Scale and predict
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            prediction_proba = model.predict_proba(input_scaled)[0]
            
            # Display result
            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error("⚠️ **Customer is likely to CHURN**")
                else:
                    st.success("✅ **Customer is likely to STAY**")
            
            with col2:
                # Create a simple probability bar chart
                prob_df = pd.DataFrame({
                    'Outcome': ['Stay', 'Churn'],
                    'Probability': prediction_proba
                })
                
                prob_chart = alt.Chart(prob_df).mark_bar().encode(
                    x='Probability',
                    y='Outcome',
                    color=alt.Color('Outcome', scale=alt.Scale(domain=['Stay', 'Churn'], range=['#2ecc71', '#e74c3c'])),
                    text=alt.Text('Probability', format='.1%')
                ).properties(height=100)
                
                text = prob_chart.mark_text(align='left', dx=2, color='black').encode(
                    text=alt.Text('Probability', format='.1%')
                )
                
                st.altair_chart(prob_chart + text, use_container_width=True)
    
    # =========================
    # PAGE 4: MODEL PERFORMANCE
    # =========================
    elif page == "📊 Model Performance":
        st.header("Model Performance Analysis")
        
        # Model selection
        model_type = st.selectbox("Select Model", ["Logistic Regression", "Random Forest"])
        
        # Train model
        with st.spinner("Training model..."):
            model, scaler, accuracy, conf_matrix, feature_importance, feature_names = train_churn_model(df, model_type)
        
        # Display metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Model Accuracy")
            st.metric("Accuracy Score", f"{accuracy*100:.2f}%")
            
            st.subheader("🔍 Confusion Matrix")
            chart = plot_confusion_matrix_altair(conf_matrix)
            st.altair_chart(chart, use_container_width=True)
        
        with col2:
            st.subheader("📊 Classification Metrics")
            # Calculate additional metrics
            tn, fp, fn, tp = conf_matrix.ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics_df = pd.DataFrame({
                'Metric': ['Precision', 'Recall', 'F1-Score', 'True Positives', 'True Negatives', 'False Positives', 'False Negatives'],
                'Value': [f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", tp, tn, fp, fn]
            })
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Feature importance
        st.subheader("🎯 Feature Importance")
        top_n = st.slider("Number of top features to display", 5, 20, 10)
        chart = plot_feature_importance_altair(feature_importance, top_n)
        st.altair_chart(chart, use_container_width=True)
        
        # Feature importance table
        with st.expander("📋 View Full Feature Importance Table"):
            st.dataframe(feature_importance, use_container_width=True)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app()