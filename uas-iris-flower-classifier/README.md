# [Iris Flower Classifier]
## Masalah yang diselesaikan
Aplikasi ini dibuat untuk membantu mengidentifikasi jenis bunga Iris berdasarkan ukuran bagian bunga, yaitu sepal dan petal. Dengan menggunakan algoritma K-Nearest Neighbor (KNN), pengguna dapat memasukkan ukuran bunga dan memperoleh hasil prediksi jenis bunga secara otomatis. Aplikasi ini juga membantu memahami penerapan Machine Learning dalam proses klasifikasi data.
## Dataset
Sumber: https://www.kaggle.com/datasets/uciml/iris
Lisensi: CC0 (Public Domain) 
Jumlah data: 150 data
Dataset Iris digunakan untuk proses klasifikasi jenis bunga. Dataset ini memiliki 4 fitur pengukuran, yaitu Sepal Length, Sepal Width, Petal Length, dan Petal Width, serta 3 jenis bunga sebagai label, yaitu Iris-sotosa, Iris-versicolor, dan Iris-virginica
## Metode
Metode yang digunakan pada aplikasi ini adalah algoritma K-Nearest Neighbor (KNN) dengan jumlah tetangga (K) sebayak 3. Data terbagi menjadi 70% data training dan 30% data testing. Algoritma KNN digunakan untuk menentukan jenis bunga berdasarkan kemiripan ukuran bunga dengan data yang sudah ada.
## Hasil & evaluasi
Model KNN memperoleh akurasi sebesar 95,56% pada data testing. Hasil tersebut menujukkan bahwa model mampu mengklasifikasi jenis bunga Iris dengan cukup baik berdasarkan empat ukuran bunga yang dimasukkan. Pengujian prediksi juga dilakukan dengan memasukkan ukuran bunga untuk mengetahui jenis bunga yang diprediksi oleh aplikasi.
## Cara menjalankan
1. Pastikan Python dan Streamlit sudah terinstal.
2. Buka folder proyek melalui VS Code.
3. Buka terminal pada folder proyek.
4. Jalankan perintah berikut: py -m streamlit run app.py
5. Aplikasi akan terbuka melalui browser dan dapat digunakan untuk melihat dataset, mengevaluasi model, serta melakukan prediksi jenis bunga Iris.
## Refleksi singkat
Aplikasi berhasil dibuat dan dapat digunakan untuk memprediksi jenis bunga Iris menggunakan algoritma KNN. Model memperoleh akurasi sebesar 95,56% pada data testing. Keterbatasan aplikasi ini adalah prediksi hanya dapat dilakukan berdasarkan empat fitur ukuran bunga dan dataset Iris yang digunakan. Ke depannya, aplikasi dapat dikembangkan dengan menambahkan data pengujian yang lebih beragam serta mencoba algoritma lain untuk membandingkan hasil klasifikasi.