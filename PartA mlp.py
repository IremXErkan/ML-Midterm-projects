import numpy as np
import pandas as pd

# Aynı seed her çalıştırmada aynı sonuçları vermesi için
np.random.seed(42)

# Veri kümelerini oku
train_data = pd.read_excel("midtermProject-part1-train.xlsx")
test_data = pd.read_excel("midtermProject-part1-test.xlsx")

print("Train shape:", train_data.shape)
print("Test shape:", test_data.shape)
print(train_data.head(3))

# Ayrı inputs ve target
# 3 input features:
# Neighborhood, Age, and Net Square Meters
X_train_raw = train_data[["Neighborhood", "Age (Years)", "Net Square Meters (m2)"]].values.astype(float)
y_train_raw = train_data[["Price (TRY)"]].values.astype(float)

X_test_raw = test_data[["Neighborhood", "Age (Years)", "Net Square Meters (m2)"]].values.astype(float)
y_test_raw = test_data[["Price (TRY)"]].values.astype(float)

# -----------------------------
# Normalization
# -----------------------------
# Değerleri [0, 1] aralığına ölçeklendirmek için min-max normalization kullandım.
# Test verileri, TRAIN minimum/maksimum değerleri kullanılarak normalize edilmelidir,
# aksi durumda data leakage olur.

X_min = X_train_raw.min(axis=0)
X_max = X_train_raw.max(axis=0)
y_min = y_train_raw.min()
y_max = y_train_raw.max()


def normalize_values(data, dmin, dmax):
    # Sıfıra bölmeyi önlemek için küçük bir epsilon ekledim.
    eps = 1e-8
    return (data - dmin) / (dmax - dmin + eps)


def denormalize_values(data, dmin, dmax):
    eps = 1e-8
    return data * (dmax - dmin + eps) + dmin


X_train = normalize_values(X_train_raw, X_min, X_max)
y_train = normalize_values(y_train_raw, y_min, y_max)

X_test = normalize_values(X_test_raw, X_min, X_max)
y_test = normalize_values(y_test_raw, y_min, y_max)

print("Normalization completed.")

# -----------------------------
# Activation functions
# -----------------------------
# Gizli katmanlar için ReLU
# Bu bir regresyon problemi olduğu için çıktı için linear aktivasyon kullandım.

def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    # derivative of relu:
    # 1 if x > 0, else 0
    return (x > 0).astype(float)


def linear(x):
    return x


def linear_grad(x):
    return np.ones_like(x)

# -----------------------------
# Network architecture
# -----------------------------
# Önce 8 -> 4 gibi daha küçük bir mimari denedim,
# ancak sonuçlar yeterince iyi değildi.
# Bu yapı denemelerim sonunda daha iyi performans gösterdi.

input_size = 3
hidden1_size = 16
hidden2_size = 8
output_size = 1

# Genel olarak, başlatma işlemi ReLU ile daha iyi çalışır, bu yüzden He initialization kullandım.
W1 = np.random.randn(hidden1_size, input_size) * np.sqrt(2.0 / input_size)
b1 = np.zeros((hidden1_size, 1))

W2 = np.random.randn(hidden2_size, hidden1_size) * np.sqrt(2.0 / hidden1_size)
b2 = np.zeros((hidden2_size, 1))

W3 = np.random.randn(output_size, hidden2_size) * np.sqrt(2.0 / hidden2_size)
b3 = np.zeros((output_size, 1))

# -----------------------------
# Hyperparameters
# -----------------------------
# Önce lr = 0.01'i denedim, ancak kayıp çok fazla dalgalanıyordu.
# lr = 0.005 daha stable görünüyordu, bu yüzden onunla devam ettim..

learning_rate = 0.005
momentum = 0.9
max_epochs = 5000
early_stop_threshold = 1e-7

# Momentum güncellemesi için hız terimleri
vel_W1 = np.zeros_like(W1)
vel_b1 = np.zeros_like(b1)

vel_W2 = np.zeros_like(W2)
vel_b2 = np.zeros_like(b2)

vel_W3 = np.zeros_like(W3)
vel_b3 = np.zeros_like(b3)

# -----------------------------
# Forward pass
# -----------------------------
def forward_pass(x):
    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = relu(z2)

    z3 = W3 @ a2 + b3
    a3 = linear(z3)

    return z1, a1, z2, a2, z3, a3


# -----------------------------
# Training loop
# -----------------------------
# Stochastic gradient descent + momentum yöntemin, kullandım.
# Bu, ağırlıkların sample by sample bazında güncellendiği anlamına gelir.
# It is not the fastest method, but it is easier to follow.

print("\nTraining starts...\n")
previous_mse = float("inf")

for epoch in range(1, max_epochs + 1):
    total_error = 0.0

    # Her epoch'ta eğitim verilerini karıştırarak modelin farklı örnekler görmesini sağlıyorum.
    shuffled_indices = np.random.permutation(len(X_train))

    for idx in shuffled_indices:
        x_sample = X_train[idx].reshape(-1, 1)
        y_sample = y_train[idx].reshape(-1, 1)

        # Forward
        z1, a1, z2, a2, z3, output = forward_pass(x_sample)

        error = output - y_sample
        total_error += float((error ** 2).sum())

        # -----------------------------
        # Backpropagation
        # -----------------------------
        # Output layer
        delta3 = error * linear_grad(z3)
        dW3 = delta3 @ a2.T
        db3 = delta3

        # Hidden layer 2
        delta2 = (W3.T @ delta3) * relu_grad(z2)
        dW2 = delta2 @ a1.T
        db2 = delta2

        # Hidden layer 1
        delta1 = (W2.T @ delta2) * relu_grad(z1)
        dW1 = delta1 @ x_sample.T
        db1 = delta1

        # -----------------------------
        # Momentum update
        # -----------------------------
        vel_W3 = momentum * vel_W3 - learning_rate * dW3
        vel_b3 = momentum * vel_b3 - learning_rate * db3

        vel_W2 = momentum * vel_W2 - learning_rate * dW2
        vel_b2 = momentum * vel_b2 - learning_rate * db2

        vel_W1 = momentum * vel_W1 - learning_rate * dW1
        vel_b1 = momentum * vel_b1 - learning_rate * db1

        W3 += vel_W3
        b3 += vel_b3

        W2 += vel_W2
        b2 += vel_b2

        W1 += vel_W1
        b1 += vel_b1

    epoch_mse = total_error / len(X_train)

    if epoch % 500 == 0:
        print(f"Epoch {epoch} -> MSE: {epoch_mse:.8f}")

    # Early stopping
    # Eğer improvement çok küçük olursa,training durur. Bu, aşırı öğrenmeyi önlemeye yardımcı olabilir.
    if abs(previous_mse - epoch_mse) < early_stop_threshold:
        print(f"Early stopping triggered at epoch {epoch}")
        break

    previous_mse = epoch_mse

print("Training completed.\n")

# -----------------------------
# Prediction
# -----------------------------
def make_predictions(X):
    predictions = []

    for i in range(len(X)):
        x = X[i].reshape(-1, 1)
        _, _, _, _, _, output = forward_pass(x)
        predictions.append(float(output.flatten()[0]))

    return np.array(predictions)

# -----------------------------
# Evaluation metrics
# -----------------------------
def calculate_regression_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-8)

    return mae, mse, rmse, r2

# Tahmin et ve orijinal ölçeğe geri dönüştürür.
y_train_pred = denormalize_values(make_predictions(X_train), y_min, y_max)
y_train_true = denormalize_values(y_train.flatten(), y_min, y_max)

y_test_pred = denormalize_values(make_predictions(X_test), y_min, y_max)
y_test_true = denormalize_values(y_test.flatten(), y_min, y_max)

train_mae, train_mse, train_rmse, train_r2 = calculate_regression_metrics(y_train_true, y_train_pred)
test_mae, test_mse, test_rmse, test_r2 = calculate_regression_metrics(y_test_true, y_test_pred)

print("=" * 45)
print("TRAIN RESULTS")
print(f"  MAE  : {train_mae:.4f}")
print(f"  MSE  : {train_mse:.4f}")
print(f"  RMSE : {train_rmse:.4f}")
print(f"  R2   : {train_r2:.4f}")
print()
print("TEST RESULTS")
print(f"  MAE  : {test_mae:.4f}")
print(f"  MSE  : {test_mse:.4f}")
print(f"  RMSE : {test_rmse:.4f}")
print(f"  R2   : {test_r2:.4f}")
print("=" * 45)

# -----------------------------
# Save report
# -----------------------------
with open("rapor_partA.txt", "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("COMP4350 - PART A REPORT\n")
    f.write("MLP (Multi-Layer Perceptron) for House Price Prediction\n")
    f.write("=" * 60 + "\n\n")

    f.write("This model was implemented from scratch using NumPy.\n")
    f.write("Some hyperparameters were selected experimentally.\n")
    f.write("A smaller network was tested first, but this architecture gave better results.\n\n")

    f.write("--- NETWORK PARAMETERS ---\n")
    f.write(f"Input layer neurons             : {input_size}\n")
    f.write(f"Hidden layer 1 neurons          : {hidden1_size}   | Activation: ReLU\n")
    f.write(f"Hidden layer 2 neurons          : {hidden2_size}    | Activation: ReLU\n")
    f.write(f"Output layer neurons            : {output_size}    | Activation: Linear\n")
    f.write(f"Learning rate                   : {learning_rate}\n")
    f.write(f"Momentum                        : {momentum}\n")
    f.write(f"Max epochs                      : {max_epochs}\n")
    f.write(f"Early stopping threshold (dMSE) : {early_stop_threshold}\n")
    f.write(f"Weight update method            : SGD + Momentum\n")
    f.write(f"Weight initialization           : He initialization\n\n")

    f.write("--- TRAIN PERFORMANCE ---\n")
    f.write(f"MAE  : {train_mae:.6f}\n")
    f.write(f"MSE  : {train_mse:.6f}\n")
    f.write(f"RMSE : {train_rmse:.6f}\n")
    f.write(f"R2   : {train_r2:.6f}\n\n")

    f.write("--- TEST PERFORMANCE ---\n")
    f.write(f"MAE  : {test_mae:.6f}\n")
    f.write(f"MSE  : {test_mse:.6f}\n")
    f.write(f"RMSE : {test_rmse:.6f}\n")
    f.write(f"R2   : {test_r2:.6f}\n\n")

    f.write("--- FINAL WEIGHTS AND BIASES ---\n\n")
    f.write("W1 (hidden layer 1 weights):\n")
    f.write(np.array2string(W1, precision=6, suppress_small=True))

    f.write("\n\nb1 (hidden layer 1 bias):\n")
    f.write(np.array2string(b1, precision=6, suppress_small=True))

    f.write("\n\nW2 (hidden layer 2 weights):\n")
    f.write(np.array2string(W2, precision=6, suppress_small=True))

    f.write("\n\nb2 (hidden layer 2 bias):\n")
    f.write(np.array2string(b2, precision=6, suppress_small=True))

    f.write("\n\nW3 (output layer weights):\n")
    f.write(np.array2string(W3, precision=6, suppress_small=True))

    f.write("\n\nb3 (output layer bias):\n")
    f.write(np.array2string(b3, precision=6, suppress_small=True))

    f.write("\n\n" + "=" * 60 + "\n")

print("rapor_partA.txt saved.")