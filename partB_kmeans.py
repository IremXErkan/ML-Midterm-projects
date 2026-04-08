import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Aynı seed her çalıştırmada aynı sonuçları vermesi için
np.random.seed(42)

# Veri setini okuyorum. Veriler sayısal olduğu için doğrudan float'a çeviriyorum.
df = pd.read_excel("midtermProject-part2-data.xlsx")
column_names = list(df.columns)
data_raw = df.values.astype(float)

print("Data shape:", data_raw.shape)
print("Columns:", column_names)

# -----------------------------
# Normalization
# -----------------------------
# Değerleri [0, 1] aralığına ölçeklendirmek için min-max normalization kullandım.
# Bu adım olmadan, the "Boy" (height) sütunu diğerlerine göre daha büyük değerlere sahip olduğu için
# diğer değerleri domine edebilir.

data_min = data_raw.min(axis=0)
data_max = data_raw.max(axis=0)

def normalize_data(data, dmin, dmax):
    # Sıfıra bölmeyi önlemek için küçük bir epsilon ekledim.
    eps = 1e-8
    return (data - dmin) / (dmax - dmin + eps)

data_norm = normalize_data(data_raw, data_min, data_max)

print("Normalization done.")

# -----------------------------
# K-Means Algorithm
# -----------------------------
# Sklearn veya benzeri bir kütüphane kullanmadan K-Means algoritmasını sıfırdan uyguladım.
# Algoritma, merkez noktaları hareket etmeyi bırakana kadar iki adımı tekrarlar:
#   1. Her noktayı en yakın merkez noktasına atadım (Euclidean distance)
#   2. Atanan noktaların ortalaması olarak merkez noktalarını yeniden hesapladım.

def kmeans(data, k, max_iter=300):
    n = len(data)

    # Başlangıç centroid olarak k random data points seç.
    start_idx = np.random.choice(n, k, replace=False)
    centers = data[start_idx].copy()

    labels = np.zeros(n, dtype=int)

    for it in range(max_iter):
        new_labels = np.zeros(n, dtype=int)

        # assignment step: Her noktayı en yakın ağırlık merkezine ata
        for i in range(n):
            best = 0
            best_dist = float("inf")
            for j in range(k):
                diff = data[i] - centers[j]
                # Euclidean distance herhangi bir kütüphane kullanmadan.
                dist = float(np.sqrt(np.sum(diff * diff)))
                if dist < best_dist:
                    best_dist = dist
                    best = j
            new_labels[i] = best

        # update step: Cluster ortalamaları olarak merkez noktalarını yeniden hesapla
        new_centers = np.zeros_like(centers)
        for j in range(k):
            pts = data[new_labels == j]
            if len(pts) > 0:
                new_centers[j] = pts.mean(axis=0)
            else:
                # Bir cluster boşalırsa ona random bir nokta atadım.
                new_centers[j] = data[np.random.randint(n)]

        # Eğer merkez noktaları hareket etmeyi bırakırsa (yani yeni merkezler eski merkezlere çok yakınsa) durdur.
        if np.allclose(centers, new_centers, atol=1e-6):
            print(f"  Converged at iteration {it + 1}")
            break

        centers = new_centers
        labels = new_labels

    return new_labels, new_centers

# -----------------------------
# WCSS
# -----------------------------
# Küme yoğunluğunu ölçmek için WCSS kullandım.
# Her nokta için, merkez noktasına olan karesel mesafeyi hesaplıyorum,
# sonra hepsini topluyorum. Daha düşük WCSS, daha sıkı kümeler anlamına gelir.

def wcss(data, labels, centers):
    total = 0.0
    for j in range(len(centers)):
        pts = data[labels == j]
        for p in pts:
            diff = p - centers[j]
            total += float(np.sum(diff * diff))
    return total

# -----------------------------
# BCSS
# -----------------------------
# BCSS, kümelerin ne kadar iyi ayrıldığını ölçer.
# Her bir merkez noktasının genel ortalamadan ağırlıklı uzaklığını hesaplıyorum.
# Daha yüksek BCSS, kümelerin daha yayılmış olduğu anlamına gelir ki bu genellikle daha iyidir.

def bcss(data, labels, centers):
    overall_mean = data.mean(axis=0)
    total = 0.0
    for j in range(len(centers)):
        n_j = int(np.sum(labels == j))
        diff = centers[j] - overall_mean
        total += n_j * float(np.sum(diff * diff))
    return total

# -----------------------------
# Dunn Index
# -----------------------------
# Genel kalite puanını elde etmek için Dunn Endeksini kullandım.
# Formül: min(inter-cluster distance) / max(intra-cluster diameter)
# Daha yüksek Dunn Endeksi, daha iyi kümeleme anlamına gelir.

def dunn_index(data, labels, centers):
    k = len(centers)

    # farklı kümelerdeki herhangi iki nokta arasındaki minimum mesafe
    # gerçek data pointler karşılaştırılır
    min_inter = float("inf")
    for i in range(k):
        for j in range(i + 1, k):
            pts_i = data[labels == i]
            pts_j = data[labels == j]
            for p in pts_i:
                for q in pts_j:
                    diff = p - q
                    dist = float(np.sqrt(np.sum(diff * diff)))
                    if dist < min_inter:
                        min_inter = dist

    # herhangi bir küme içindeki maksimum çap
    # kümedeki en uzak iki nokta arasındaki mesafe
    max_intra = 0.0
    for j in range(k):
        pts = data[labels == j]
        if len(pts) < 2:
            continue
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                diff = pts[a] - pts[b]
                dist = float(np.sqrt(np.sum(diff * diff)))
                if dist > max_intra:
                    max_intra = dist

    if max_intra == 0:
        return 0.0
    return min_inter / max_intra
# -----------------------------
# Save result.txt
# -----------------------------
# Output file, tüm kayıtlar için küme atamalarını,
# küme boyutlarını ve üç evaluation metrics içerir.

def save_results(labels, centers, wc, bc, di, k):
    with open("result.txt", "w", encoding="utf-8") as f:
        for i, lbl in enumerate(labels):
            f.write(f"Record {i + 1}: Cluster {lbl + 1}\n")
        f.write("\n")
        for j in range(k):
            cnt = int(np.sum(labels == j))
            f.write(f"Cluster {j + 1}: {cnt} records\n")
        f.write("\n")
        f.write(f"WCSS: {wc:.4f}\n")
        f.write(f"BCSS: {bc:.4f}\n")
        f.write(f"Dunn Index: {di:.4f}\n")
    print("result.txt saved.")

# kümeler için renk paleti
COLORS = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12",
          "#9b59b6", "#1abc9c", "#e67e22", "#e91e63"]

# -----------------------------
# Tkinter GUI
# -----------------------------
# Interface için Python'da yerleşik olarak bulunan Tkinter'ı kullandım.
# Kullanıcı k değerini girer, run'a tıklar ve dağılım grafiği otomatik olarak güncellenir.
# Farklı değişken kombinasyonlarını keşfetmek için eksenler açılır menüler kullanılarak değiştirilebilir.

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("K-Means Clustering — COMP4350")
        self.root.geometry("950x680")
        self.root.configure(bg="#2c3e50")

        self.labels = None
        self.centers = None
        self.k = 0

        self.build_ui()

    def build_ui(self):
        # üst kontrol paneli
        panel = tk.Frame(self.root, bg="#34495e", pady=10)
        panel.pack(fill="x", padx=10, pady=(10, 0))

        tk.Label(panel, text="Number of clusters (k):",
                 bg="#34495e", fg="white",
                 font=("Arial", 11)).pack(side="left", padx=10)

        self.k_entry = tk.Entry(panel, width=5, font=("Arial", 12))
        self.k_entry.insert(0, "3")
        self.k_entry.pack(side="left", padx=5)

        tk.Button(panel, text="Run K-Means",
                  command=self.run,
                  bg="#27ae60", fg="white",
                  font=("Arial", 11, "bold"),
                  padx=10).pack(side="left", padx=15)

        tk.Label(panel, text="X-axis:",
                 bg="#34495e", fg="white",
                 font=("Arial", 11)).pack(side="left", padx=(20, 5))

        self.x_var = tk.StringVar(value=column_names[0])
        ttk.Combobox(panel, textvariable=self.x_var,
                     values=column_names, width=12,
                     state="readonly").pack(side="left", padx=5)

        tk.Label(panel, text="Y-axis:",
                 bg="#34495e", fg="white",
                 font=("Arial", 11)).pack(side="left", padx=(10, 5))

        self.y_var = tk.StringVar(value=column_names[1])
        ttk.Combobox(panel, textvariable=self.y_var,
                     values=column_names, width=12,
                     state="readonly").pack(side="left", padx=5)

        tk.Button(panel, text="Data / Cluster Visualization",
                  command=self.visualize,
                  bg="#2980b9", fg="white",
                  font=("Arial", 11, "bold"),
                  padx=10).pack(side="left", padx=15)

        tk.Button(panel, text="Save PNG",
                  command=self.save_png,
                  bg="#8e44ad", fg="white",
                  font=("Arial", 10),
                  padx=8).pack(side="left", padx=5)

        # info line — çalıştırma sonrasında küme boyutlarını ve metrik değerlerini gösterir.
        self.info = tk.Label(self.root,
                             text="Enter k value and click 'Run K-Means'.",
                             bg="#2c3e50", fg="#bdc3c7",
                             font=("Arial", 10))
        self.info.pack(anchor="w", padx=15, pady=4)

        # plot area
        self.fig, self.ax = plt.subplots(figsize=(9, 5))
        self.fig.patch.set_facecolor("#2c3e50")
        self.ax.set_facecolor("#1a252f")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def run(self):
        #  k inputunu doğrula ve K-Means'i çalıştır.
        try:
            k = int(self.k_entry.get())
            if k < 2 or k > len(data_norm):
                messagebox.showerror("Error", "k must be between 2 and the number of records.")
                return
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid integer.")
            return

        self.k = k
        print(f"\nRunning K-Means with k={k}...")

        self.labels, self.centers = kmeans(data_norm, k)

        # evaluation metrics hesapla ve kaydet
        wc = wcss(data_norm, self.labels, self.centers)
        bc = bcss(data_norm, self.labels, self.centers)
        di = dunn_index(data_norm, self.labels, self.centers)

        save_results(self.labels, self.centers, wc, bc, di, k)

        # label güncellemesi: küme boyutları ve metrik değerlerini gösterir.
        counts = [int(np.sum(self.labels == j)) for j in range(k)]
        info_str = f"k={k} | " + "  ".join([f"C{j + 1}:{counts[j]}" for j in range(k)])
        info_str += f"  |  WCSS:{wc:.3f}  BCSS:{bc:.3f}  Dunn:{di:.3f}"
        self.info.config(text=info_str, fg="#2ecc71")

        print(f"WCSS: {wc:.4f}  BCSS: {bc:.4f}  Dunn Index: {di:.4f}")

        # Çalıştırdıktan sonra grafiği otomatik olarak çiz.
        self.visualize()

    def visualize(self):
        if self.labels is None:
            messagebox.showwarning("Warning", "Please run K-Means first.")
            return

        x_col = self.x_var.get()
        y_col = self.y_var.get()

        if x_col == y_col:
            messagebox.showwarning("Warning", "X and Y axes must be different.")
            return

        xi = column_names.index(x_col)
        yi = column_names.index(y_col)

        self.ax.clear()
        self.ax.set_facecolor("#1a252f")

        for j in range(self.k):
            mask = self.labels == j
            self.ax.scatter(
                data_raw[mask, xi],
                data_raw[mask, yi],
                color=COLORS[j % len(COLORS)],
                label=f"Cluster {j + 1}",
                alpha=0.75,
                edgecolors="white",
                linewidths=0.4,
                s=60
            )
            # Merkez noktalarını yıldız işaretiyle çiz. Normalizasyonu geri alarak orijinal ölçekle gösteriyorum.
            cx = self.centers[j, xi] * (data_max[xi] - data_min[xi]) + data_min[xi]
            cy = self.centers[j, yi] * (data_max[yi] - data_min[yi]) + data_min[yi]
            self.ax.scatter(cx, cy, color=COLORS[j % len(COLORS)],
                            marker="*", s=250, edgecolors="white",
                            linewidths=0.8, zorder=5)

        self.ax.set_xlabel(x_col, color="white", fontsize=11)
        self.ax.set_ylabel(y_col, color="white", fontsize=11)
        self.ax.set_title(f"K-Means Clustering (k={self.k})",
                          color="white", fontsize=13, fontweight="bold")
        self.ax.tick_params(colors="white")
        self.ax.legend(facecolor="#2c3e50", labelcolor="white", fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw()

    def save_png(self):
        if self.labels is None:
            messagebox.showwarning("Warning", "Please run K-Means first.")
            return
        x_col = self.x_var.get()
        y_col = self.y_var.get()
        fname = f"cluster_k{self.k}_{x_col}_vs_{y_col}.png"
        self.fig.savefig(fname, dpi=150, bbox_inches="tight",
                         facecolor=self.fig.get_facecolor())
        messagebox.showinfo("Saved", f"Plot saved as:\n{fname}")
        print(f"PNG saved: {fname}")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()