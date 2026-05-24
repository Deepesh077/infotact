import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/raw/municipal_training_set_1100.csv')

# 🔍 Debug: check columns
print("Columns in dataset:", df.columns)

# ✅ Auto-fix column names
df.columns = df.columns.str.strip().str.lower()

# ✅ Detect text column automatically
if 'cleaned_text' in df.columns:
    text_col = 'cleaned_text'
elif 'text' in df.columns:
    text_col = 'text'
elif 'complaint' in df.columns:
    text_col = 'complaint'
else:
    raise Exception("❌ No valid text column found!")

# ✅ Detect target column
if 'category' in df.columns:
    target_col = 'category'
else:
    raise Exception("❌ 'category' column not found!")

# Features & labels
X, y = df[text_col], df[target_col]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Load models + vectorizer
vectorizer = pickle.load(open('../models/vectorizer.pkl', 'rb'))
nb = pickle.load(open('../models/naive_bayes_model.pkl', 'rb'))
lr = pickle.load(open('../models/logistic_regression_model.pkl', 'rb'))

# Transform + predict
X_test_vec = vectorizer.transform(X_test)

y_nb = nb.predict(X_test_vec)
y_lr = lr.predict(X_test_vec)

# Compare models
print("Naive Bayes:\n", classification_report(y_test, y_nb))
print("Logistic Regression:\n", classification_report(y_test, y_lr))

# Choose best model
best_pred = y_lr if f1_score(y_test, y_lr, average='macro') > f1_score(y_test, y_nb, average='macro') else y_nb

# Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, best_pred), annot=True, fmt='d')
plt.title("Confusion Matrix (Best Model)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()