
from django.shortcuts import render
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def home(request):
    hasil = None

    # Membaca dataset Iris
    lokasi_dataset = Path(__file__).resolve().parent.parent / 'Iris.csv'
    df = pd.read_csv(lokasi_dataset)

    # Menghapus kolom Id jika tersedia
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])

    # Memisahkan fitur dan label
    X = df.drop(columns=['Species'])
    y = df['Species']

    # Membagi data menjadi training dan testing (70:30)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Membuat dan melatih model KNN
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # Melakukan prediksi pada data testing
    y_pred = model.predict(X_test)

    # Menghitung evaluasi model
    akurasi = accuracy_score(y_test, y_pred) * 100

    precision = precision_score(
        y_test, y_pred, average='weighted'
    ) * 100

    recall = recall_score(
        y_test, y_pred, average='weighted'
    ) * 100

    f1 = f1_score(
        y_test, y_pred, average='weighted'
    ) * 100

    # Membuat confusion matrix
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    confusion = []
    confusion_heatmap = []

    # Menyiapkan tabel confusion matrix dan heatmap
    nilai_maksimum = cm.max() if cm.max() > 0 else 1

    for i, label in enumerate(labels):

        # Data untuk tabel confusion matrix biasa
        confusion.append({
            'label': label,
            'values': [int(x) for x in cm[i]]
        })

        # Data untuk heatmap
        heatmap_values = []

        for value in cm[i]:
            value = int(value)

            # Menentukan level warna heatmap
            if value == 0:
                level = 0
            elif value / nilai_maksimum <= 0.33:
                level = 1
            elif value / nilai_maksimum <= 0.66:
                level = 2
            else:
                level = 3

            heatmap_values.append({
                'value': value,
                'level': level
            })

        confusion_heatmap.append({
            'label': label,
            'values': heatmap_values
        })

    # Menghitung distribusi dataset
    jumlah_spesies = df['Species'].value_counts()

    distribusi = []
    jumlah_maksimum = jumlah_spesies.max()

    for nama, jumlah in jumlah_spesies.items():
        distribusi.append({
            'label': nama,
            'jumlah': int(jumlah),
            'persen': round((jumlah / jumlah_maksimum) * 100, 2),
            'class': nama.replace('Iris-', '')
        })

    # Proses prediksi berdasarkan input pengguna
    if request.method == 'POST':
        sepal_length = float(request.POST.get('sepal_length'))
        sepal_width = float(request.POST.get('sepal_width'))
        petal_length = float(request.POST.get('petal_length'))
        petal_width = float(request.POST.get('petal_width'))

        data_input = [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]]

        prediksi = model.predict(data_input)
        hasil = prediksi[0]

    return render(request, 'klasifikasi/index.html', {
        'hasil': hasil,
        'akurasi': round(akurasi, 2),
        'precision': round(precision, 2),
        'recall': round(recall, 2),
        'f1': round(f1, 2),
        'jumlah_data': len(df),
        'data_training': len(X_train),
        'data_testing': len(X_test),
        'distribusi': distribusi,
        'labels': labels,
        'confusion': confusion,
        'confusion_heatmap': confusion_heatmap
    })
