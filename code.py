import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1️⃣ Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# 2️⃣ Reduce dimensions with PCA (2 components for visualization)
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X)

# 3️⃣ Plot 2D projection
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap=plt.cm.get_cmap('tab10', 10), s=15)
plt.colorbar(scatter, ticks=range(10))
plt.title("PCA Projection of Digits Dataset (2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# 4️⃣ Reduce to 20 components for faster classification
pca_20 = PCA(n_components=20)
X_reduced = pca_20.fit_transform(X)

# 5️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.3, random_state=42)

# 6️⃣ Train Logistic Regression on reduced data
clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

# 7️⃣ Evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy with PCA-reduced data: {acc:.4f}")
