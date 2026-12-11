# E-Ticaret Akıllı Satın Alma Tahmin Sistemi

Bu proje, e-ticaret sitelerini ziyaret eden kullanıcıların davranışlarını analiz ederek satın alma olasılıklarını makine öğrenmesi yöntemleriyle tahmin eden bir web uygulamasıdır.

## Projenin Özellikleri

- Kullanıcı davranışlarına göre satın alma olasılığı tahmini
- Random Forest sınıflandırma modeli
- Veri ön işleme ve özellik dönüştürme
- Gradio ile etkileşimli web arayüzü
- %45 karar eşiği ile tahmin mekanizması

## Kullanılan Teknolojiler

- Python
- Pandas ve NumPy
- Scikit-learn
- Random Forest
- Gradio
- Matplotlib
- Joblib

## Veri Seti

UCI Online Shoppers Purchasing Intention veri seti kullanılmıştır.

- 12.330 ziyaret kaydı
- 18 özellik

## Proje Klasör Yapısı

- `app/`: Web uygulaması
- `models/`: Eğitilmiş modeller ve ön işleme dosyaları
- `data/`: Veri seti
- `visualizations/`: Veri ve model grafikleri

## Yerel Ortamda Çalıştırma

Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Uygulamayı başlatın:

```bash
python app/app.py
```
## Model Performans Karşılaştırması

Projede Logistic Regression, Decision Tree ve Random Forest algoritmaları karşılaştırılmıştır. Modeller Accuracy, Precision, Recall ve F1-score metrikleri üzerinden değerlendirilmiştir.

Random Forest modeli için ayrıca karar eşiği optimizasyonu uygulanmıştır.

### Model Karşılaştırma Grafiği

![Model Karşılaştırma Grafiği](visualizations/model_comparison.png)
