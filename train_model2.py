import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 讀取 landmarks.csv
df = pd.read_csv("landmarks.csv")

# 分成 label & feature
X = df.drop("label", axis=1)
y = df["label"]

# ⬅⬅⬅ 這裡很重要：建立並保存 LabelEncoder
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# 切訓練/測試
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 訓練 MLP 模型
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600)
model.fit(X_train, y_train)

# 顯示準確率
print("Accuracy:", model.score(X_test, y_test))

# 儲存模型 + 標籤編碼器
joblib.dump(model, "gesture_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("✔ gesture_model.pkl 與 label_encoder.pkl 已成功產生！")

