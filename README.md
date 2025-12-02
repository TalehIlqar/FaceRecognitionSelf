RealTimeFaceID

This project creates a real-time face recognition system using Python, OpenCV, and scikit-learn.
The model extracts features from images with PCA and recognizes faces using SVM.

Features

Recognizes your face via webcam

Real-time predictions

Two classes: "Taleh" and "others" (unknown faces)


Installation

git clone git@github.com:TalehIlqar/FaceRecognitionSelf.git
cd RealTimeFaceID
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
