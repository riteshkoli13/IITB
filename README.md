# IITB
** Due to github storage limit we are not able to upload .pkl file **
Multimodal Prediction of Mental Rotation Accuracy

This project explores the use of multimodal data (EEG, Eye Tracking, GSR, and Facial Expressions) to predict the correctness of responses in a Mental Rotation Task.

The system integrates multiple physiological and behavioral signals, applies feature extraction, and uses machine learning models to classify whether a participant’s response is Correct or Incorrect.

🚀 Features

Preprocessing pipelines for EEG, Eye Tracking, GSR, and Facial Expression data

Feature extraction from multimodal signals

Multimodal data fusion for classification

Machine learning models (e.g., XGBoost, SVM, etc.)

Evaluation with accuracy, confusion matrix, and classification report

📂 Project Structure
pb/
├── data/                   # Preprocessed datasets
│   ├── eeg_data.pkl
│   ├── eye_tracking.pkl
│   ├── gsr.pkl
│   └── facial_exp.pkl
│
├── src/                    # Source code
│   ├── preprocessing/      # Scripts for data preprocessing
│   ├── feature_extraction/ # Feature extraction scripts
│   ├── fusion/             # Multimodal data fusion methods
│   ├── models/             # ML model training and evaluation
│   └── utils/              # Helper functions
│
├── results/                # Results, metrics, and plots
│   ├── confusion_matrix.png
│   └── report.txt
│
├── participants_data.pkl   # Combined multimodal dataset
├── evaluate.py             # Model evaluation script
├── requirements.txt        # Dependencies
└── README.md               # Project documentation

⚙️ Installation

Clone the repository:

git clone https://github.com/your-username/pb.git
cd pb


Create a virtual environment & install dependencies:

python -m venv venv
source venv/bin/activate    # On Linux/Mac
venv\Scripts\activate       # On Windows

pip install -r requirements.txt

▶️ Usage
1. Preprocess the data
python src/preprocessing/preprocess_all.py

2. Extract features
python src/feature_extraction/extract_features.py

3. Train and evaluate the model
python evaluate.py

📊 Results

Model Accuracy: ~80%

Confusion Matrix: available in results/confusion_matrix.png

Classification Report: available in results/report.txt

🧩 Challenges

Limited dataset size

Class imbalance (more correct responses than incorrect)

Synchronization of multimodal data streams

🔮 Future Work

Collect larger and more balanced datasets

Apply deep learning with attention-based multimodal fusion

Real-time prediction system for adaptive learning

🛠️ Tools & Libraries

Python 3.12

scikit-learn

XGBoost

NumPy, Pandas

Matplotlib

👥 Team

Team T1_G32 – Runtime_Terrors
