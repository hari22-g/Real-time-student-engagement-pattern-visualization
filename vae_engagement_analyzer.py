"""
VAE – Teacher Persona Project: Class Engagement Pattern Analyzer
Variational Autoencoder model to analyze student attendance and assessment data to detect engagement anomalies.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore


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


class StudentEngagementVAE:
    """
    Variational Autoencoder for detecting student engagement anomalies
    """
    
    def __init__(self, input_dim, latent_dim=8, intermediate_dim=64):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.intermediate_dim = intermediate_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VAE(input_dim, latent_dim, intermediate_dim).to(self.device)
        self.scaler = StandardScaler()
        
    def vae_loss(self, recon_x, x, mu, logvar):
        """Calculate VAE loss: Reconstruction loss + KL divergence"""
        # Reconstruction loss
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return recon_loss + kl_loss, recon_loss, kl_loss
    
    def train_model(self, X_train, epochs=100, batch_size=32, learning_rate=1e-3):
        """Train the VAE model"""
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Convert to tensor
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
            
            if epoch % 20 == 0:
                print(f'Epoch {epoch}, Loss: {total_loss / len(dataloader.dataset):.4f}')
        
        print(f'Final Epoch {epochs}, Loss: {total_loss / len(dataloader.dataset):.4f}')
    
    def predict(self, X):
        """Generate reconstructions for input data"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            recon_X, _, _ = self.model(X_tensor)
            return recon_X.cpu().numpy()
    
    def get_latent_representation(self, X):
        """Get the latent space representation of input data"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            mu, logvar = self.model.encode(X_tensor)
            return mu.cpu().numpy()


def generate_student_data(n_samples=1000):
    """
    Generate synthetic student engagement data
    """
    np.random.seed(42)
    
    # Generate base features with some correlation
    base_performance = np.random.beta(2, 2, n_samples)  # Beta distribution for realistic scores
    
    # Attendance percentage (0-100)
    attendance = np.clip(base_performance * 100 + np.random.normal(0, 5, n_samples), 0, 100)
    
    # Assignment scores (0-100)
    assignments = np.clip(base_performance * 100 + np.random.normal(0, 8, n_samples), 0, 100)
    
    # Quiz scores (0-100)
    quizzes = np.clip(base_performance * 100 + np.random.normal(0, 7, n_samples), 0, 100)
    
    # Exam scores (0-100)
    exams = np.clip(base_performance * 100 + np.random.normal(0, 6, n_samples), 0, 100)
    
    # Class participation (0-10 scale)
    participation = np.clip(base_performance * 10 + np.random.normal(0, 1, n_samples), 0, 10)
    
    # LMS login frequency (times per week)
    lms_login = np.clip(base_performance * 15 + np.random.exponential(2, n_samples), 0, 20)
    
    # Study time hours per week
    study_time = np.clip(base_performance * 15 + np.random.gamma(2, 1, n_samples), 0, 25)
    
    # Create DataFrame
    df = pd.DataFrame({
        'student_id': [f'STUD_{i:04d}' for i in range(n_samples)],
        'attendance_percentage': attendance,
        'assignment_scores': assignments,
        'quiz_scores': quizzes,
        'exam_scores': exams,
        'class_participation': participation,
        'LMS_login_frequency': lms_login,
        'study_time_hours': study_time
    })
    
    # Introduce some anomalies (disengaged students)
    anomaly_indices = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
    for idx in anomaly_indices:
        # Reduce scores and engagement metrics for anomalous students
        df.loc[idx, 'attendance_percentage'] *= np.random.uniform(0.3, 0.7)
        df.loc[idx, 'assignment_scores'] *= np.random.uniform(0.4, 0.7)
        df.loc[idx, 'quiz_scores'] *= np.random.uniform(0.4, 0.7)
        df.loc[idx, 'exam_scores'] *= np.random.uniform(0.4, 0.7)
        df.loc[idx, 'class_participation'] *= np.random.uniform(0.2, 0.6)
        df.loc[idx, 'LMS_login_frequency'] *= np.random.uniform(0.1, 0.5)
        df.loc[idx, 'study_time_hours'] *= np.random.uniform(0.2, 0.5)
    
    return df


def preprocess_data(df, feature_cols):
    """
    Preprocess the data: normalize and split
    """
    X = df[feature_cols].values
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
    
    # Normalize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def detect_anomalies(model, X, threshold_percentile=95):
    """
    Detect anomalies based on reconstruction error
    """
    reconstructed = model.predict(X)
    mse = np.mean(np.power(X - reconstructed, 2), axis=1)
    
    # Calculate threshold
    threshold = np.percentile(mse, threshold_percentile)
    
    # Classify students
    anomalies = mse > threshold
    
    return mse, anomalies, threshold


def classify_students(reconstruction_errors, thresholds):
    """
    Classify students into engagement categories
    """
    categories = []
    for err in reconstruction_errors:
        if err <= thresholds['engaged']:
            categories.append('Engaged')
        elif err <= thresholds['average']:
            categories.append('Average')
        else:
            categories.append('Disengaged')
    return categories


def plot_results(X_test, X_reconstructed, latent_representations, labels, feature_names):
    """
    Plot various visualizations for the results
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Reconstruction error distribution
    reconstruction_errors = np.mean(np.power(X_test - X_reconstructed, 2), axis=1)
    axes[0, 0].hist(reconstruction_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Distribution of Reconstruction Errors')
    axes[0, 0].set_xlabel('Reconstruction Error')
    axes[0, 0].set_ylabel('Frequency')
    
    # 2. Latent space visualization (first 2 dimensions)
    scatter = axes[0, 1].scatter(latent_representations[:, 0], latent_representations[:, 1], 
                                c=[{'Engaged': 0, 'Average': 1, 'Disengaged': 2}[label] for label in labels],
                                cmap='viridis', alpha=0.7)
    axes[0, 1].set_title('Latent Space Representation (First 2 Dimensions)')
    axes[0, 1].set_xlabel('Latent Dimension 1')
    axes[0, 1].set_ylabel('Latent Dimension 2')
    legend1 = axes[0, 1].legend(*scatter.legend_elements(), title="Engagement Level")
    axes[0, 1].add_artist(legend1)
    
    # 3. Engagement category summary
    category_counts = pd.Series(labels).value_counts()
    axes[0, 2].bar(category_counts.index, category_counts.values, color=['green', 'orange', 'red'])
    axes[0, 2].set_title('Student Engagement Distribution')
    axes[0, 2].set_xlabel('Engagement Level')
    axes[0, 2].set_ylabel('Number of Students')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # 4. Feature correlation heatmap for engaged vs disengaged students
    df_comparison = pd.DataFrame(X_test, columns=feature_names)
    df_comparison['engagement'] = labels
    engaged_data = df_comparison[df_comparison['engagement'] == 'Engaged'].drop('engagement', axis=1).mean()
    disengaged_data = df_comparison[df_comparison['engagement'] == 'Disengaged'].drop('engagement', axis=1).mean()
    
    comparison_df = pd.DataFrame({
        'Engaged': engaged_data,
        'Disengaged': disengaged_data
    })
    comparison_df.plot(kind='bar', ax=axes[1, 0])
    axes[1, 0].set_title('Feature Comparison: Engaged vs Disengaged Students')
    axes[1, 0].set_ylabel('Normalized Score')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. Pairplot for key indicators
    df_plot = pd.DataFrame(X_test, columns=feature_names)
    df_plot['engagement'] = labels
    # Select a subset of features for clearer visualization
    key_features = ['attendance_percentage', 'assignment_scores', 'class_participation']
    df_subset = df_plot[key_features + ['engagement']].copy()
    
    for i, feature in enumerate(key_features):
        axes[1, 1].scatter(range(len(df_subset)), df_subset[feature], 
                          c=[{'Engaged': 'green', 'Average': 'orange', 'Disengaged': 'red'}[label] 
                             for label in df_subset['engagement']], 
                          alpha=0.6, label=feature if i == 0 else "")
    axes[1, 1].set_title('Key Engagement Indicators by Student Category')
    axes[1, 1].set_xlabel('Student Index')
    axes[1, 1].set_ylabel('Normalized Score')
    axes[1, 1].legend(['Engaged', 'Average', 'Disengaged'])
    
    # 6. Reconstruction quality
    sample_indices = np.random.choice(len(X_test), size=min(10, len(X_test)), replace=False)
    original_sample = X_test[sample_indices]
    reconstructed_sample = X_reconstructed[sample_indices]
    
    x_axis = np.arange(len(feature_names))
    width = 0.35
    
    axes[1, 2].bar(x_axis - width/2, original_sample[0], width, label='Original', alpha=0.8)
    axes[1, 2].bar(x_axis + width/2, reconstructed_sample[0], width, label='Reconstructed', alpha=0.8)
    axes[1, 2].set_title('Sample Reconstruction Quality (First Sample)')
    axes[1, 2].set_xlabel('Features')
    axes[1, 2].set_ylabel('Normalized Values')
    axes[1, 2].set_xticks(x_axis)
    axes[1, 2].set_xticklabels(feature_names, rotation=45, ha='right')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.show()


def main():
    print("VAE – Teacher Persona Project: Class Engagement Pattern Analyzer")
    print("="*65)
    
    # 1. Generate synthetic dataset
    print("\n1. Generating synthetic student engagement data...")
    df = generate_student_data(n_samples=1000)
    print(f"Generated {len(df)} student records")
    print("\nDataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nDataset statistics:")
    print(df.describe())
    
    # Define feature columns
    feature_cols = ['attendance_percentage', 'assignment_scores', 'quiz_scores', 
                   'exam_scores', 'class_participation', 'LMS_login_frequency', 'study_time_hours']
    
    # 2. Preprocess data
    print("\n2. Preprocessing data...")
    X_train, X_test, scaler = preprocess_data(df, feature_cols)
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # 3. Build and train VAE
    print("\n3. Building and training VAE model...")
    vae_model = StudentEngagementVAE(input_dim=len(feature_cols), latent_dim=8, intermediate_dim=64)
    
    print("\nModel architecture:")
    print(vae_model.model)
    
    # Train the model
    vae_model.train_model(X_train, epochs=100, batch_size=32)
    
    # 4. Detect anomalies
    print("\n4. Detecting engagement anomalies...")
    test_reconstructed = vae_model.predict(X_test)
    reconstruction_errors, anomalies, threshold = detect_anomalies(vae_model, X_test, threshold_percentile=90)
    
    print(f"Reconstruction error threshold: {threshold:.4f}")
    print(f"Number of detected anomalies: {np.sum(anomalies)} out of {len(anomalies)} ({100*np.mean(anomalies):.2f}%)")
    
    # Calculate thresholds for engagement categories
    engaged_threshold = np.percentile(reconstruction_errors, 33)
    average_threshold = np.percentile(reconstruction_errors, 66)
    thresholds = {'engaged': engaged_threshold, 'average': average_threshold}
    
    # Classify students
    labels = classify_students(reconstruction_errors, thresholds)
    
    # 5. Print results
    print(f"\n5. Student Engagement Classification Results:")
    unique, counts = np.unique(labels, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  {label}: {count} students ({100*count/len(labels):.2f}%)")
    
    # 6. Visualize results
    print("\n6. Generating visualizations...")
    
    # Get latent representations for visualization
    z_encoded = vae_model.get_latent_representation(X_test)
    
    plot_results(X_test, test_reconstructed, z_encoded, labels, feature_cols)
    
    # 7. Teacher's perspective analysis
    print("\n7. Teacher's Perspective Analysis:")
    print("="*50)
    
    # Analyze characteristics of different groups
    df_test = pd.DataFrame(X_test, columns=feature_cols)
    df_test['engagement'] = labels
    
    print("\nCharacteristics of Disengaged Students:")
    disengaged_stats = df_test[df_test['engagement'] == 'Disengaged'].describe()
    print(disengaged_stats[['attendance_percentage', 'assignment_scores', 'class_participation', 'LMS_login_frequency']])
    
    print("\nCharacteristics of Engaged Students:")
    engaged_stats = df_test[df_test['engagement'] == 'Engaged'].describe()
    print(engaged_stats[['attendance_percentage', 'assignment_scores', 'class_participation', 'LMS_login_frequency']])
    
    print("\nRecommendations for Teachers:")
    print("- Monitor students with low attendance (<70%) and low assignment scores (<60%)")
    print("- Identify students with irregular LMS login patterns")
    print("- Focus additional support on students showing multiple engagement indicators")
    print("- Early intervention for students with high reconstruction errors")
    
    print("\nModel Performance Summary:")
    print(f"- Total students analyzed: {len(X_test)}")
    print(f"- Engaged students: {sum(l == 'Engaged' for l in labels)} ({100*sum(l == 'Engaged' for l in labels)/len(labels):.1f}%)")
    print(f"- Average students: {sum(l == 'Average' for l in labels)} ({100*sum(l == 'Average' for l in labels)/len(labels):.1f}%)")
    print(f"- Disengaged students: {sum(l == 'Disengaged' for l in labels)} ({100*sum(l == 'Disengaged' for l in labels)/len(labels):.1f}%)")
    
    return vae_model, df, scaler


if __name__ == "__main__":
    model, dataset, scaler = main()