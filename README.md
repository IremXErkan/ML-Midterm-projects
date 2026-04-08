# 🧠 COMP4350 — Machine Learning Midterm Project

> **MLP-based House Price Prediction** and **K-Means Clustering Analysis**  
> Implemented entirely from scratch using Python & NumPy — no ML libraries used.

---

## 📁 Project Structure

```
📦 ML-Midterm-Project
 ┣ 📜 PartA_mlp.py                  # MLP neural network (from scratch)
 ┣ 📜 partB_kmeans.py               # K-Means clustering + GUI (from scratch)
 ┣ 📄 rapor_partA.txt               # Part A performance report & final weights
 ┣ 📄 result.txt                    # Cluster assignments, WCSS, BCSS, Dunn Index
 ┣ 📄 COMP4350_Report_EN.docx       # Full project report
 ┣ 🖼️ BoyvsBascevre.png             # Cluster visualization — Height vs Head Circumference
 ┣ 🖼️ KilovsBascevre.png            # Cluster visualization — Weight vs Head Circumference
 ┣ 🖼️ KilovsBoy.png                 # Cluster visualization — Weight vs Height
 ┣ 📊 midtermProject-part1-train.xlsx
 ┣ 📊 midtermProject-part1-test.xlsx
 ┗ 📊 midtermProject-part2-data.xlsx
```

---

## 📌 Part A — House Price Prediction with MLP

A Multi-Layer Perceptron built **from scratch** using NumPy to predict residential property prices in Turkish Lira (TRY).

### 🔧 Network Architecture

| Layer | Neurons | Activation |
|-------|---------|------------|
| Input | 3 | — |
| Hidden Layer 1 | 16 | ReLU |
| Hidden Layer 2 | 8 | ReLU |
| Output | 1 | Linear |

### ⚙️ Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Learning Rate | 0.005 |
| Momentum | 0.9 |
| Max Epochs | 5000 |
| Early Stopping (ΔMSE) | 1e-7 |
| Weight Init | He Initialization |
| Optimizer | SGD + Momentum |

### 📊 Results

| Metric | Train | Test |
|--------|-------|------|
| MAE | 2,317,785 TRY | 2,850,706 TRY |
| RMSE | 3,682,942 TRY | 4,874,151 TRY |
| R² | 0.4612 | 0.2765 |

---

## 📌 Part B — K-Means Clustering

A K-Means clustering algorithm built **from scratch** using NumPy, with an interactive Tkinter GUI for visualization.

### 📊 Dataset
- **200 records**, 3 numeric features: Head Circumference, Height, Weight

### 🔢 Results (k=3)

| Metric | Value |
|--------|-------|
| WCSS | 5.4208 |
| BCSS | 29.6696 |
| Dunn Index | 0.0662 |

| Cluster | Records | Percentage |
|---------|---------|------------|
| Cluster 1 | 82 | 41.0% |
| Cluster 2 | 73 | 36.5% |
| Cluster 3 | 45 | 22.5% |

### 🖼️ Cluster Visualizations

| Height vs Head Circumference | Weight vs Head Circumference | Weight vs Height |
|---|---|---|
| ![](BoyvsBascevre.png) | ![](KilovsBascevre.png) | ![](KilovsBoy.png) |

---

## 🚀 How to Run

### Requirements
```bash
pip install numpy pandas openpyxl matplotlib
```

### Part A
```bash
python PartA_mlp.py
```

### Part B
```bash
python partB_kmeans.py
```


---

## 📝 Notes

- `np.random.seed(42)` is used in both parts to ensure **fully reproducible results**.
- No ML libraries (scikit-learn, TensorFlow, etc.) were used — all core algorithms are implemented by hand.
- Dunn Index inter-cluster distance is computed using the **point-to-point** method (minimum distance between any two points from different clusters).

---

