# train_model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

# 1. Load data
df = pd.read_csv("train.csv")

# 2. Pilih kolom yang relevan
df = df[['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]

# 3. Tangani missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# 4. Ubah fitur kategorikal ke numerik
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 5. Pisahkan X dan y
X = df.drop('Survived', axis=1)
y = df['Survived']

# 6. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 7. Model A (overfit)
model_a = DecisionTreeClassifier(random_state=42)
model_a.fit(X_train, y_train)

# 8. Model B (pruned)
model_b = DecisionTreeClassifier(max_depth=3, random_state=42)
model_b.fit(X_train, y_train)

# 9. Evaluasi fungsi + simpan hasil
def evaluate_and_save(name, model, X_tr, y_tr, X_te, y_te):
    y_pred_tr = model.predict(X_tr)
    y_pred_te = model.predict(X_te)

    acc_train = accuracy_score(y_tr, y_pred_tr)
    acc_test = accuracy_score(y_te, y_pred_te)
    cm = confusion_matrix(y_te, y_pred_te)
    report = classification_report(y_te, y_pred_te)

    # Print hasil ke terminal
    print(f"\n=== Evaluasi {name} ===")
    print("Akurasi Train:", round(acc_train, 3))
    print("Akurasi Test :", round(acc_test, 3))
    print("\nClassification Report (Test):\n", report)
    print("Confusion Matrix (Test):\n", cm)

    # Simpan classification report ke file teks
    with open(f"classification_report_{name.replace(' ', '_')}.txt", "w") as f:
        f.write(f"{name}\n\n")
        f.write(f"Akurasi Train: {acc_train:.3f}\n")
        f.write(f"Akurasi Test : {acc_test:.3f}\n\n")
        f.write("=== Classification Report ===\n")
        f.write(report)
        f.write("\n=== Confusion Matrix ===\n")
        f.write(str(cm))
    print(f"Laporan disimpan sebagai classification_report_{name.replace(' ', '_')}.txt")

    # Simpan confusion matrix dalam bentuk heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Survived', 'Survived'],
                yticklabels=['Not Survived', 'Survived'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix ({name})')
    plt.tight_layout()
    filename = f"confusion_matrix_{name.replace(' ', '_')}.png"
    plt.savefig(filename)
    plt.close()
    print(f"Gambar confusion matrix disimpan sebagai {filename}")

# Jalankan evaluasi
evaluate_and_save("Model A (overfit)", model_a, X_train, y_train, X_test, y_test)
evaluate_and_save("Model B (pruned max_depth=3)", model_b, X_train, y_train, X_test, y_test)

# 10. Visualisasi pohon keputusan (Model B)
plt.figure(figsize=(14,8))
plot_tree(model_b, feature_names=X.columns, class_names=['Not Survived','Survived'],
          filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree (Model B, max_depth=3)")
plt.tight_layout()
plt.savefig("tree_model_b.png")
plt.close()
print("\nPohon keputusan disimpan sebagai tree_model_b.png")

# 11. Feature importance
fi = pd.DataFrame({'feature': X.columns, 'importance': model_b.feature_importances_})
fi = fi.sort_values(by='importance', ascending=False)
print("\nFeature Importance (Model B):")
print(fi)

# Simpan feature importance ke file CSV
fi.to_csv("feature_importance.csv", index=False)
print("Feature importance disimpan sebagai feature_importance.csv")

# 12. Simpan model terbaik
joblib.dump(model_b, 'model.pkl')
print("\nModel terbaik (Model B) disimpan sebagai model.pkl")
