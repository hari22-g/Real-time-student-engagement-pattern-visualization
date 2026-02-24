"""
Teacher Dashboard for VAE-based Student Engagement Analysis
Interactive dashboard for Grades 8-10 teachers to monitor student engagement patterns
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# VAE Model Definition
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=8, intermediate_dim=64):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.fc1 = nn.Linear(input_dim, intermediate_dim)
        self.fc2 = nn.Linear(intermediate_dim, intermediate_dim // 2)
        self.fc_mu = nn.Linear(intermediate_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(intermediate_dim // 2, latent_dim)
        
        # Decoder
        self.fc3 = nn.Linear(latent_dim, intermediate_dim // 2)
        self.fc4 = nn.Linear(intermediate_dim // 2, intermediate_dim)
        self.fc5 = nn.Linear(intermediate_dim, input_dim)
    
    def encode(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = F.relu(self.fc3(z))
        h = F.relu(self.fc4(h))
        return self.fc5(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class TeacherEngagementAnalyzer:
    """Enhanced analyzer for the dashboard with pre-trained model capabilities"""
    
    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.input_dim = len(feature_cols)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VAE(self.input_dim, latent_dim=8, intermediate_dim=64).to(self.device)
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def vae_loss(self, recon_x, x, mu, logvar):
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kl_loss, recon_loss, kl_loss
    
    def train_model(self, X_train, epochs=50, batch_size=32, learning_rate=1e-3):
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        dataset = torch.utils.data.TensorDataset(X_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data,) in enumerate(dataloader):
                data = data.to(self.device)
                optimizer.zero_grad()
                recon_batch, mu, logvar = self.model(data)
                loss, recon_loss, kl_loss = self.vae_loss(recon_batch, data, mu, logvar)
                loss.backward()
                total_loss += loss.item()
                optimizer.step()
        
        self.is_trained = True
        return total_loss / len(dataloader.dataset)
    
    def predict(self, X):
        if not self.is_trained:
            return None
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            recon_X, _, _ = self.model(X_tensor)
            return recon_X.cpu().numpy()
    
    def get_latent_representation(self, X):
        if not self.is_trained:
            return None
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            mu, logvar = self.model.encode(X_tensor)
            return mu.cpu().numpy()
    
    def detect_anomalies(self, X, threshold_percentile=90):
        if not self.is_trained:
            return None, None, None
        reconstructed = self.predict(X)
        mse = np.mean(np.power(X - reconstructed, 2), axis=1)
        threshold = np.percentile(mse, threshold_percentile)
        anomalies = mse > threshold
        return mse, anomalies, threshold
    
    def classify_students(self, reconstruction_errors, thresholds):
        categories = []
        for err in reconstruction_errors:
            if err <= thresholds['engaged']:
                categories.append('Engaged')
            elif err <= thresholds['average']:
                categories.append('Average')
            else:
                categories.append('Disengaged')
        return categories


def generate_class_data(n_students=50, grade=8):
    """Generate realistic data for a specific grade and class size"""
    np.random.seed(42 + grade)  # Different seed per grade
    
    # Base performance varies by grade (higher grades tend to have more variation)
    base_performance = np.random.beta(2, 2, n_students)
    
    # Adjust for grade level expectations
    grade_factor = 0.85 + (grade - 8) * 0.05  # Grades 8-10: 0.85 to 0.95
    
    # Generate features with realistic correlations
    attendance = np.clip(base_performance * 95 + np.random.normal(0, 4, n_students), 60, 100)
    assignments = np.clip(base_performance * 90 + np.random.normal(0, 7, n_students), 40, 100)
    quizzes = np.clip(base_performance * 85 + np.random.normal(0, 6, n_students), 35, 100)
    exams = np.clip(base_performance * 80 + np.random.normal(0, 8, n_students), 30, 100)
    participation = np.clip(base_performance * 8 + np.random.normal(0, 1.2, n_students), 2, 10)
    lms_login = np.clip(base_performance * 12 + np.random.exponential(1.5, n_students), 2, 18)
    study_time = np.clip(base_performance * 10 + np.random.gamma(1.5, 1, n_students), 2, 20)
    
    # Create student IDs
    student_ids = [f'GRADE{grade}_{i+1:02d}' for i in range(n_students)]
    
    # Create DataFrame
    df = pd.DataFrame({
        'student_id': student_ids,
        'attendance_percentage': attendance,
        'assignment_scores': assignments,
        'quiz_scores': quizzes,
        'exam_scores': exams,
        'class_participation': participation,
        'LMS_login_frequency': lms_login,
        'study_time_hours': study_time,
        'grade': grade
    })
    
    # Add some anomalies (5-8% of students)
    n_anomalies = int(0.06 * n_students)
    anomaly_indices = np.random.choice(n_students, size=n_anomalies, replace=False)
    
    for idx in anomaly_indices:
        reduction_factor = np.random.uniform(0.4, 0.7)
        df.loc[idx, 'attendance_percentage'] *= reduction_factor
        df.loc[idx, 'assignment_scores'] *= reduction_factor
        df.loc[idx, 'quiz_scores'] *= reduction_factor
        df.loc[idx, 'exam_scores'] *= reduction_factor
        df.loc[idx, 'class_participation'] *= np.random.uniform(0.3, 0.6)
        df.loc[idx, 'LMS_login_frequency'] *= np.random.uniform(0.2, 0.5)
        df.loc[idx, 'study_time_hours'] *= np.random.uniform(0.3, 0.6)
    
    return df


def create_dashboard_header():
    """Create the dashboard header with empathetic messaging"""
    # White theme styling
    st.markdown("""
    <style>
    /* White theme styles */
    .main {
        background-color: white;
    }
    [data-testid="stSidebar"] {
        background-color: #ffffff;
    }
    [data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0);
    }
    [data-testid="stToolbar"] {
        background-color: #ffffff;
    }
    .block-container {
        background-color: white;
    }
    
    /* Metric cards white theme */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 10px;
    }
    [data-testid="stMetric"] div {
        color: #000 !important;
    }
    [data-testid="stMetric"] p {
        color: #000 !important;
    }
    [data-testid="stMetric"] label {
        color: #000 !important;
    }
    
    /* Expander white theme - prevent black highlighting */
    [data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1px solid #e0e0e0 !important;
        border-radius: 8px;
    }
    [data-testid="stExpander"] div {
        color: #000 !important;
        background-color: #ffffff !important;
    }
    [data-testid="stExpander"] span {
        color: #000 !important;
    }
    [data-testid="stExpander"] p {
        color: #000 !important;
    }
    [data-testid="stExpander"] div:hover {
        background-color: #f5f5f5 !important;
    }
    [data-testid="stExpander"] div:focus {
        background-color: #ffffff !important;
        outline: none !important;
    }
    [data-testid="stExpander"] button {
        background-color: #ffffff !important;
        color: #000 !important;
    }
    [data-testid="stExpander"] button:hover {
        background-color: #f5f5f5 !important;
    }
    
    /* Tab white theme */
    [data-baseweb="tab-list"] {
        background-color: #ffffff;
    }
    
    /* Button white theme - prevent black highlighting */
    [data-testid="stButton"] button {
        background-color: #ffffff !important;
        border: 1px solid #e0e0e0 !important;
        color: #000 !important;
    }
    [data-testid="stButton"] button span {
        color: #000 !important;
    }
    [data-testid="stButton"] button:hover {
        background-color: #f5f5f5 !important;
    }
    [data-testid="stButton"] button:focus {
        background-color: #ffffff !important;
        outline: none !important;
        box-shadow: none !important;
    }
    
    /* Selectbox enhanced theme with blue accent */
    [data-testid="stSelectbox"] {
        background-color: #ffffff !important;
        border: 2px solid #2196F3 !important;
        border-radius: 6px !important;
    }
    
    /* Specific styling for grade selection dropdown */
    [data-testid="stSidebar"] [data-testid="stSelectbox"] {
        background-color: #E3F2FD !important;
        border: 2px solid #1976D2 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div {
        color: #0D47A1 !important;
        font-weight: 500 !important;
    }
    [data-testid="stSelectbox"] div {
        color: #000 !important;
        background-color: #ffffff !important;
    }
    [data-testid="stSelectbox"] span {
        color: #000 !important;
    }
    [data-testid="stSelectbox"] p {
        color: #000 !important;
    }
    [data-testid="stSelectbox"] div:hover {
        background-color: #E3F2FD !important;
        border-color: #1976D2 !important;
    }
    [data-testid="stSelectbox"] div:focus {
        background-color: #ffffff !important;
        border-color: #0D47A1 !important;
        outline: none !important;
        box-shadow: 0 0 0 2px rgba(33, 150, 243, 0.2) !important;
    }
    
    /* Slider white theme */
    [data-testid="stSlider"] {
        background-color: #ffffff;
    }
    
    /* Progress bar white theme */
    [data-testid="stProgress"] > div > div {
        background-color: #e0e0e0;
    }
    
    /* Prevent black highlighting on all interactive elements */
    *:focus {
        outline: none !important;
        box-shadow: none !important;
    }
    
    /* Enhanced dropdown options with blue theme */
    div[role="listbox"] {
        background-color: #ffffff !important;
        border: 1px solid #2196F3 !important;
        border-radius: 6px !important;
    }
    div[role="option"] {
        background-color: #ffffff !important;
        color: #000 !important;
        padding: 8px 12px !important;
    }
    div[role="option"]:hover {
        background-color: #E3F2FD !important;
        color: #0D47A1 !important;
    }
    div[role="option"][aria-selected="true"] {
        background-color: #2196F3 !important;
        color: #ffffff !important;
    }
    
    /* Style for grade options specifically */
    div[role="option"]:contains("8"),
    div[role="option"]:contains("9"),
    div[role="option"]:contains("10") {
        color: #0D47A1 !important;
        font-weight: 500 !important;
    }
    div[role="option"]:contains("8"):hover,
    div[role="option"]:contains("9"):hover,
    div[role="option"]:contains("10"):hover {
        background-color: #BBDEFB !important;
        color: #0D47A1 !important;
    }
    
    /* Fix for any remaining black highlighting issues */
    .stSelectbox, .stExpander, .stButton, .stSlider {
        background-color: #ffffff !important;
    }
    
    /* Ensure all text is black */
    .stMarkdown, .stText, p, span, div {
        color: #000 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="background-color: #ffffff; padding: 20px; border-radius: 10px; margin-bottom: 20px; border: 1px solid #e0e0e0;">
        <h1 style="color: #000; text-align: center; margin: 0;">Validate feelings without judgment</h1>
        <p style="text-align: center; color: #000; margin: 10px 0 0 0;">
            Empowering teachers with compassionate insights into student engagement patterns
        </p>
    </div>
    """, unsafe_allow_html=True)


def create_anomaly_alerts(df, labels):
    """Create visual alerts for engagement anomalies"""
    disengaged_count = sum(1 for label in labels if label == 'Disengaged')
    average_count = sum(1 for label in labels if label == 'Average')
    engaged_count = sum(1 for label in labels if label == 'Engaged')
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="🚨 Students Needing Attention",
            value=f"{disengaged_count}",
            delta=f"{100*disengaged_count/len(labels):.1f}% of class",
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            label="⚠️ Students Requiring Monitoring",
            value=f"{average_count}",
            delta=f"{100*average_count/len(labels):.1f}% of class"
        )
    
    with col3:
        st.metric(
            label="✅ Engaged Students",
            value=f"{engaged_count}",
            delta=f"{100*engaged_count/len(labels):.1f}% of class",
            delta_color="normal"
        )
    
    # Detailed alerts for disengaged students
    if disengaged_count > 0:
        st.markdown("### 🎯 Critical Student Support Dashboard")
        disengaged_students = df[df['engagement'] == 'Disengaged']
        
        for idx, student in disengaged_students.iterrows():
            with st.expander(f"🚨 {student['student_id']} - Urgent Support Required", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**🔴 Critical Warning Signs:**")
                    if student['attendance_percentage'] < 70:
                        st.error(f"• Attendance: {student['attendance_percentage']:.1f}% (Critical)")
                    if student['assignment_scores'] < 60:
                        st.error(f"• Assignment Scores: {student['assignment_scores']:.1f}% (Low)")
                    if student['LMS_login_frequency'] < 3:
                        st.warning(f"• LMS Activity: {student['LMS_login_frequency']:.1f} logins/week")
                with col2:
                    st.write("**⚡ Immediate Support Actions:**")
                    st.info("🗓️ Schedule immediate one-on-one meeting (within 24-48 hours)")
                    st.info("📞 Contact guardian/family for collaborative support plan")
                    st.info("📚 Provide targeted academic resources and tutoring support")
                    st.info("📊 Implement daily progress monitoring and check-ins")


def create_interactive_visualizations(df, feature_cols, labels, z_encoded):
    """Create interactive visualizations for the dashboard"""
    
    # 1. Engagement Distribution
    st.subheader("📊 Student Engagement Overview")
    fig_dist = px.pie(
        values=pd.Series(labels).value_counts().values,
        names=pd.Series(labels).value_counts().index,
        title="Student Engagement Distribution",
        color_discrete_map={'Engaged': '#4CAF50', 'Average': '#FF9800', 'Disengaged': '#F44336'}
    )
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # 2. Feature Comparison
    st.subheader("📈 Key Performance Indicators")
    engaged_data = df[df['engagement'] == 'Engaged'][feature_cols].mean()
    average_data = df[df['engagement'] == 'Average'][feature_cols].mean()
    disengaged_data = df[df['engagement'] == 'Disengaged'][feature_cols].mean()
    
    comparison_df = pd.DataFrame({
        'Engaged': engaged_data,
        'Average': average_data,
        'Disengaged': disengaged_data
    }).T
    
    fig_comparison = px.bar(
        comparison_df,
        title="Performance Metrics by Engagement Level",
        barmode='group'
    )
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    # 3. Latent Space Visualization
    if z_encoded is not None and z_encoded.shape[1] >= 2:
        st.subheader("🔬 Student Pattern Analysis")
        fig_latent = px.scatter(
            x=z_encoded[:, 0],
            y=z_encoded[:, 1],
            color=labels,
            title="Student Engagement Patterns (Latent Space)",
            labels={'x': 'Pattern Dimension 1', 'y': 'Pattern Dimension 2'},
            color_discrete_map={'Engaged': '#4CAF50', 'Average': '#FF9800', 'Disengaged': '#F44336'}
        )
        st.plotly_chart(fig_latent, use_container_width=True)
    
    # 4. Individual Student Detail View
    st.subheader("🔍 Individual Student Profiles")
    
    # Create searchable/selectable student view
    student_search = st.selectbox(
        "Select a student to view details:",
        options=df['student_id'].tolist(),
        index=0
    )
    
    selected_student = df[df['student_id'] == student_search].iloc[0]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Attendance", f"{selected_student['attendance_percentage']:.1f}%")
        st.metric("Assignment Score", f"{selected_student['assignment_scores']:.1f}%")
        st.metric("Class Participation", f"{selected_student['class_participation']:.1f}/10")
    
    with col2:
        st.metric("Quiz Score", f"{selected_student['quiz_scores']:.1f}%")
        st.metric("Exam Score", f"{selected_student['exam_scores']:.1f}%")
        st.metric("LMS Logins", f"{selected_student['LMS_login_frequency']:.1f}/week")
    
    with col3:
        st.metric("Study Time", f"{selected_student['study_time_hours']:.1f} hrs")
        engagement_level = selected_student['engagement']
        color_map = {'Engaged': '🟢', 'Average': '🟡', 'Disengaged': '🔴'}
        st.metric("Engagement Level", f"{color_map[engagement_level]} {engagement_level}")
        
        # Risk assessment
        risk_score = 0
        if selected_student['attendance_percentage'] < 70:
            risk_score += 2
        if selected_student['assignment_scores'] < 60:
            risk_score += 2
        if selected_student['LMS_login_frequency'] < 3:
            risk_score += 1
            
        risk_levels = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk", 3: "Very High Risk", 4: "Critical Risk"}
        st.metric("Risk Assessment", risk_levels.get(risk_score, "Unknown"))


def main():
    st.set_page_config(
        page_title="Teacher Engagement Dashboard",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items=None
    )
    
    # Dashboard Header
    create_dashboard_header()
    
    # Sidebar for class selection
    st.sidebar.title("🏫 Class Selection")
    grade = st.sidebar.selectbox("Select Grade:", [8, 9, 10], index=0)
    n_students = st.sidebar.slider("Number of Students:", 30, 60, 50)
    
    # Generate or load data
    st.sidebar.title("📊 Data Options")
    use_sample_data = st.sidebar.checkbox("Use Sample Data", value=True)
    
    if use_sample_data:
        df = generate_class_data(n_students=n_students, grade=grade)
        st.sidebar.success(f"Generated sample data for Grade {grade} ({len(df)} students)")
    else:
        st.sidebar.info("Upload your CSV file with student data")
        uploaded_file = st.sidebar.file_uploader("Choose a CSV file")
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("Data loaded successfully!")
        else:
            df = generate_class_data(n_students=n_students, grade=grade)
    
    # Define features
    feature_cols = ['attendance_percentage', 'assignment_scores', 'quiz_scores', 
                   'exam_scores', 'class_participation', 'LMS_login_frequency', 'study_time_hours']
    
    # Initialize analyzer
    analyzer = TeacherEngagementAnalyzer(feature_cols)
    
    # Preprocess data
    X = df[feature_cols].values
    X_scaled = analyzer.scaler.fit_transform(X)
    
    # Train model
    with st.spinner("Training engagement pattern analyzer..."):
        loss = analyzer.train_model(X_scaled, epochs=50)
    
    # Analyze results
    reconstructed = analyzer.predict(X_scaled)
    reconstruction_errors, anomalies, threshold = analyzer.detect_anomalies(X_scaled, threshold_percentile=90)
    
    # Classification thresholds
    engaged_threshold = np.percentile(reconstruction_errors, 33)
    average_threshold = np.percentile(reconstruction_errors, 66)
    thresholds = {'engaged': engaged_threshold, 'average': average_threshold}
    
    # Classify students
    labels = analyzer.classify_students(reconstruction_errors, thresholds)
    df['engagement'] = labels
    df['reconstruction_error'] = reconstruction_errors
    
    # Get latent representations
    z_encoded = analyzer.get_latent_representation(X_scaled)
    
    # Main dashboard content
    st.markdown(f"## Grade {grade} - Class Analysis Dashboard")
    st.markdown(f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    
    # Anomaly Alerts
    create_anomaly_alerts(df, labels)
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📈 Overview", "🔍 Details", "📋 Recommendations"])
    
    with tab1:
        create_interactive_visualizations(df, feature_cols, labels, z_encoded)
    
    with tab2:
        st.subheader("📋 Complete Student Roster")
        # Create expandable student list
        for idx, student in df.iterrows():
            engagement_color = {
                'Engaged': '#4CAF50',
                'Average': '#FF9800', 
                'Disengaged': '#F44336'
            }[student['engagement']]
            
            with st.expander(f"{student['student_id']} - {student['engagement']}", expanded=False):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write("**Academic Performance:**")
                    st.progress(student['assignment_scores'] / 100)
                    st.caption(f"Assignments: {student['assignment_scores']:.1f}%")
                    st.progress(student['quiz_scores'] / 100)
                    st.caption(f"Quizzes: {student['quiz_scores']:.1f}%")
                    st.progress(student['exam_scores'] / 100)
                    st.caption(f"Exams: {student['exam_scores']:.1f}%")
                with col2:
                    st.write("**Engagement Metrics:**")
                    st.progress(student['attendance_percentage'] / 100)
                    st.caption(f"Attendance: {student['attendance_percentage']:.1f}%")
                    st.progress(student['class_participation'] / 10)
                    st.caption(f"Participation: {student['class_participation']:.1f}/10")
                    st.progress(min(student['LMS_login_frequency'] / 15, 1.0))
                    st.caption(f"LMS Logins: {student['LMS_login_frequency']:.1f}/week")
                with col3:
                    st.write("**Risk Indicators:**")
                    if student['attendance_percentage'] < 70:
                        st.error("🔴 Low Attendance")
                    if student['assignment_scores'] < 60:
                        st.error("🔴 Poor Assignment Scores")
                    if student['LMS_login_frequency'] < 3:
                        st.warning("🟡 Low LMS Activity")
                    if student['engagement'] == 'Disengaged':
                        st.error("🚨 High Risk Student")
                    elif student['engagement'] == 'Average':
                        st.warning("⚠️ Monitor Closely")
                    else:
                        st.success("✅ On Track")
    
    with tab3:
        st.subheader("🎯 Actionable Recommendations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### For Disengaged Students:")
            st.info("• **Immediate Intervention**: Schedule one-on-one meetings within 48 hours")
            st.info("• **Family Communication**: Contact guardians to discuss concerns")
            st.info("• **Resource Provision**: Offer additional tutoring or study materials")
            st.info("• **Progress Monitoring**: Weekly check-ins and progress tracking")
            st.info("• **Peer Support**: Connect with engaged classmates for study groups")
        
        with col2:
            st.markdown("### For Average Students:")
            st.success("• **Encouragement**: Recognize improvements and effort")
            st.success("• **Goal Setting**: Help establish achievable academic goals")
            st.success("• **Study Skills**: Provide study strategy guidance")
            st.success("• **Regular Check-ins**: Bi-weekly progress discussions")
            st.success("• **Resource Access**: Ensure access to learning materials")
        
        st.markdown("### 📚 Additional Resources:")
        st.markdown("- Student Engagement Strategies")
        st.markdown("- Early Intervention Guide")
        st.markdown("- Parent Communication Templates")
        st.markdown("- Academic Support Resources")


if __name__ == "__main__":
    main()