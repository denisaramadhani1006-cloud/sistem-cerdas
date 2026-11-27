
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Konfigurasi halaman
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# Judul aplikasi
st.title("🌸 Iris Flower Classifier")
st.write(
    "Aplikasi untuk mengklasifikasikan jenis bunga Iris "
    "menggunakan algoritma K-Nearest Neighbor (KNN)."
)

st.divider()

# Membaca dataset
df = pd.read_csv("Iris.csv")

# Menghapus kolom Id jika tersedia
if "Id" in df.columns:
    df = df.drop(columns=["Id"])

# Memisahkan fitur dan target
X = df.drop(columns=["Species"])
y = df["Species"]

# Membagi dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Membuat dan melatih model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Prediksi data testing
y_pred = model.predict(X_test)

# Evaluasi
accuracy = accuracy_score(y_test, y_pred)

# Membuat tab
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dataset", "📈 Evaluasi Model", "🌸 Prediksi", "🧠 Metode KNN"]
)

# TAB DATASET
with tab1:
    st.subheader("Dataset Bunga Iris")

    st.write(
        "Dataset berisi data pengukuran bunga Iris "
        "yang digunakan untuk melatih model klasifikasi."
    )

    st.info(
        "Dataset ini berisi pengukuran sepal dan petal "
        "dari tiga jenis bunga Iris, yaitu Iris-setosa, "
        "Iris-versicolor, dan Iris-virginica."
    )

    with st.expander("Sumber Dataset"):
        st.write("Dataset diperoleh dari Kaggle.")
        st.markdown(
            "[UCI Iris Dataset - Kaggle](https://www.kaggle.com/datasets/uciml/iris)"
        )
        st.write(
            "Dataset digunakan sebagai data pembelajaran "
            "dan pengujian dalam klasifikasi bunga menggunakan KNN."
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Jumlah Data", len(df))

    with col2:
        st.metric("Jumlah Jenis Bunga", y.nunique())

    st.dataframe(df, use_container_width=True)

    # VISUALISASI DATA
    st.divider()

    st.subheader("Visualisasi Data Bunga Iris")

    st.write(
        "Grafik berikut menunjukkan hubungan antara "
        "panjang petal dan lebar petal pada setiap jenis bunga."
    )

    # Grafik lebih besar dan berada di tengah
    col_kiri, col_grafik, col_kanan = st.columns([1, 3, 1])

    with col_grafik:
        fig, ax = plt.subplots(figsize=(7, 4.5))

        for species in y.unique():
            data_species = df[df["Species"] == species]

            ax.scatter(
                data_species["PetalLengthCm"],
                data_species["PetalWidthCm"],
                label=species,
                s=35
            )

        ax.set_xlabel("Petal Length (cm)", fontsize=10)
        ax.set_ylabel("Petal Width (cm)", fontsize=10)

        ax.set_title(
            "Perbandingan Petal Length dan Petal Width",
            fontsize=12
        )

        ax.legend(fontsize=9)
        ax.grid(True)

        ax.tick_params(axis="both", labelsize=9)

        plt.tight_layout()

        st.pyplot(fig)

    st.write(
        "Grafik digunakan untuk melihat pola perbedaan ukuran "
        "petal pada setiap jenis bunga Iris."
    )

# TAB EVALUASI
with tab2:
    st.subheader("Evaluasi Model KNN")

    st.metric("Akurasi Model", f"{accuracy * 100:.2f}%")

    st.write("#### Classification Report")

    report = classification_report(
        y_test, y_pred, output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df.round(2), use_container_width=True)

    st.write("#### Confusion Matrix")

    labels = sorted(y.unique())

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # Confusion Matrix lebih seimbang dan berada di tengah
    col_kiri, col_grafik, col_kanan = st.columns([1, 2, 1])

    with col_grafik:
        fig, ax = plt.subplots(figsize=(5, 4))

        ax.imshow(cm, cmap="Blues")

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))

        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)

        ax.set_xlabel("Prediksi", fontsize=9)
        ax.set_ylabel("Aktual", fontsize=9)
        ax.set_title("Confusion Matrix", fontsize=11)

        threshold = cm.max() / 2

        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(
                    j, i, cm[i, j],
                    ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black",
                    fontsize=10
                )

        ax.tick_params(axis="both", labelsize=8)

        plt.tight_layout()

        st.pyplot(fig)

# TAB PREDIKSI
with tab3:
    st.subheader("Prediksi Jenis Bunga")

    st.write(
        "Masukkan ukuran bunga untuk mengetahui "
        "hasil klasifikasi dari model KNN."
    )

    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.number_input(
            "Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1
        )

        sepal_width = st.number_input(
            "Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1
        )

    with col2:
        petal_length = st.number_input(
            "Petal Length (cm)", 0.0, 10.0, 1.4, 0.1
        )

        petal_width = st.number_input(
            "Petal Width (cm)", 0.0, 10.0, 0.2, 0.1
        )

    if st.button("🔍 Prediksi Bunga", use_container_width=True):
        data_bunga = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=X.columns
        )

        hasil = model.predict(data_bunga)

        st.success(f"Hasil Prediksi: {hasil[0]}")

# TAB METODE KNN
with tab4:
    st.subheader("Metode K-Nearest Neighbor (KNN)")

    st.write(
        "K-Nearest Neighbor (KNN) merupakan algoritma Machine Learning "
        "yang digunakan untuk mengklasifikasikan data berdasarkan "
        "kedekatannya dengan data lain yang sudah memiliki label."
    )

    st.write("#### Cara Kerja KNN")

    st.markdown("""
    1. **Menyiapkan data**  
       Dataset berisi ukuran bunga dan jenis bunga digunakan sebagai data pembelajaran.

    2. **Membagi dataset**  
       Dataset dibagi menjadi data training sebesar 70% dan data testing sebesar 30%.

    3. **Menghitung jarak**  
       KNN menghitung jarak antara data yang akan diprediksi dengan data training menggunakan jarak Euclidean.

    4. **Menentukan tetangga terdekat**  
       Model mengambil 3 data yang memiliki jarak paling dekat karena nilai K yang digunakan adalah 3.

    5. **Menentukan hasil klasifikasi**  
       Jenis bunga ditentukan berdasarkan mayoritas label dari 3 tetangga terdekat.
    """)

    st.write("#### Rumus Euclidean Distance")

    st.latex(
        r"d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}"
    )

    st.write(
        "Rumus tersebut digunakan untuk menghitung jarak antara "
        "data yang akan diprediksi dengan data yang ada pada dataset."
    )

    st.write("#### Parameter Model")

    st.markdown("""
    - **Algoritma:** K-Nearest Neighbor (KNN)
    - **Nilai K:** 3
    - **Pembagian data:** 70% training dan 30% testing
    - **Metode pembagian:** Stratified
    - **Evaluasi:** Accuracy, Precision, Recall, F1-score, dan Confusion Matrix
    """)
