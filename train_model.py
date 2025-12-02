from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import joblib

# 1. Dataset
lfw = fetch_lfw_people(min_faces_per_person=80, resize=0.4)
X = lfw.data
y = lfw.target
target_names = lfw.target_names

# 2. Bölmə
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 3. PCA
pca = PCA(n_components=50, whiten=True, random_state=42)
X_train_pca = pca.fit_transform(X_train)

# 4. SVM
svm = SVC(kernel='linear', class_weight='balanced')
svm.fit(X_train_pca, y_train)

# 5. Model və PCA-nı saxla
joblib.dump(pca, "pca_model.pkl")
joblib.dump(svm, "svm_model.pkl")
joblib.dump(target_names, "target_names.pkl")

print("Model saxlanıldı!")
