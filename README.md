# VAE – Teacher Persona Project: Class Engagement Pattern Analyzer

This project implements a Variational Autoencoder (VAE) model to analyze student attendance and assessment data to detect engagement anomalies. The model classifies students into three categories: Engaged, Average, and Disengaged based on their behavioral and performance patterns.

## Features

- Synthetic dataset generation with realistic student engagement features
- VAE model with encoder, decoder, and reparameterization trick
- Anomaly detection based on reconstruction error
- Three-tier student classification (Engaged/Average/Disengaged)
- Comprehensive visualizations of results
- Teacher-focused interpretation of results

## Dataset Features

The model uses the following features:
- `student_id`: Unique identifier for each student
- `attendance_percentage`: Percentage of classes attended (0-100)
- `assignment_scores`: Scores on assignments (0-100)
- `quiz_scores`: Scores on quizzes (0-100)
- `exam_scores`: Scores on exams (0-100)
- `class_participation`: Participation score (0-10)
- `LMS_login_frequency`: Number of logins to Learning Management System per week
- `study_time_hours`: Hours spent studying per week

## Installation

1. Clone the repository
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

### Core VAE Analysis
Run the main script to generate the dataset, train the model, and visualize the results:

```
python vae_engagement_analyzer.py
```

### Interactive Teacher Dashboard
Launch the web-based dashboard for real-time student engagement monitoring:

**Option 1 - Using the batch file (Windows):**
```
double-click start_dashboard.bat
```

**Option 2 - Direct command:**
```
python run_dashboard.py
```

**Option 3 - Manual Streamlit command:**
```
streamlit run teacher_dashboard.py
```

The dashboard will be available at: http://localhost:8501

## Model Architecture

The VAE consists of:
- **Encoder**: Maps input features to latent space with mean and variance
- **Reparameterization Trick**: Samples from latent space
- **Decoder**: Reconstructs input from latent representation
- **Loss Function**: Combination of reconstruction loss and KL divergence

## Results Interpretation

The model provides:
- Distribution of reconstruction errors
- Visualization of latent space representations
- Summary of engagement categories
- Feature comparison between engaged and disengaged students
- Recommendations for teachers based on the analysis

## Teacher's Perspective

From a teacher's viewpoint, the model helps identify:
- Students who may need additional support
- Patterns indicating disengagement
- Key indicators of student engagement
- Students with unusual behavioral patterns
- Priority students for intervention

## Dependencies

- Python 3.7+
- NumPy
- Pandas
- Scikit-learn
- TensorFlow
- Matplotlib
- Seaborn
- SciPy