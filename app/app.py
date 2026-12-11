
import gradio as gr
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# =====================================================
# 1. DOSYA YOLLARI VE VERİLERİN YÜKLENMESİ
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "online_shoppers.csv"
MODEL_DIR = BASE_DIR / "models"

# Veri setini yükle
df = pd.read_csv(DATA_PATH)

print("Veri seti başarıyla yüklendi!")
print("Veri boyutu:", df.shape)

# Model dosyalarını yükle
model = joblib.load(MODEL_DIR / "random_forest_final.pkl")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
threshold = float(joblib.load(MODEL_DIR / "best_threshold.pkl"))

print("Model dosyaları başarıyla yüklendi!")
print("Karar eşiği:", threshold)


# =====================================================
# 2. VERİ SETİNİN HAZIRLANMASI
# =====================================================

# Satın alma bilgisini Boolean biçimine dönüştür
if df["Revenue"].dtype == bool:
    df["SatınAlma"] = df["Revenue"]
else:
    df["SatınAlma"] = (
        df["Revenue"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

total_sessions = len(df)
total_purchases = int(df["SatınAlma"].sum())

purchase_rate = (
    total_purchases / total_sessions * 100
    if total_sessions > 0 else 0
)

no_purchase_rate = 100 - purchase_rate

# Ay sıralaması
MONTH_ORDER = [
    "Feb", "Mar", "May", "June",
    "Jul", "Aug", "Sep", "Oct",
    "Nov", "Dec"
]

MONTH_TR = {
    "Feb": "Şubat",
    "Mar": "Mart",
    "May": "Mayıs",
    "June": "Haziran",
    "Jul": "Temmuz",
    "Aug": "Ağustos",
    "Sep": "Eylül",
    "Oct": "Ekim",
    "Nov": "Kasım",
    "Dec": "Aralık"
}

# Modelin beklediği özellik sırası
FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]


# =====================================================
# 3. GRAFİKLER
# =====================================================

def monthly_purchase_chart():

    monthly = (
        df.groupby("Month")["SatınAlma"]
        .mean()
        .reindex(MONTH_ORDER)
        .dropna() * 100
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        [MONTH_TR.get(x, x) for x in monthly.index],
        monthly.values
    )

    ax.set_title(
        "Aylara Göre Satın Alma Oranı",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Satın Alma Oranı (%)")
    ax.set_xlabel("Ay")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    return fig


def visitor_purchase_chart():

    visitor = (
        df.groupby("VisitorType")["SatınAlma"]
        .mean() * 100
    )

    visitor_names = {
        "Returning_Visitor": "Geri Dönen",
        "New_Visitor": "Yeni Ziyaretçi",
        "Other": "Diğer"
    }

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        [visitor_names.get(x, x) for x in visitor.index],
        visitor.values
    )

    ax.set_title(
        "Ziyaretçi Türüne Göre Satın Alma Oranı",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel("Satın Alma Oranı (%)")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    return fig


def purchase_distribution_chart():

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.pie(
        [total_purchases, total_sessions - total_purchases],
        labels=["Satın Alma Var", "Satın Alma Yok"],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.45}
    )

    ax.set_title(
        "Satın Alma Dağılımı",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout()

    return fig


# =====================================================
# 4. SATIN ALMA TAHMİN FONKSİYONU
# =====================================================

def predict_purchase(
    administrative,
    administrative_duration,
    informational,
    informational_duration,
    product_related,
    product_related_duration,
    bounce_rates,
    exit_rates,
    special_day,
    month,
    operating_systems,
    browser,
    region,
    traffic_type,
    visitor_type,
    weekend
):
    try:
        # Kullanıcı bilgilerini sözlük hâline getir
        data = {
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_related_duration,
            "BounceRates": bounce_rates,
            "ExitRates": exit_rates,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_systems,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend
        }

        # Modelin beklediği sırada DataFrame oluştur
        input_df = pd.DataFrame(
            [data],
            columns=FEATURES
        )

        # Ön işleme
        processed_data = preprocessor.transform(input_df)

        # Satın alma olasılığı
        probabilities = model.predict_proba(processed_data)[0]

        # Satın alma sınıfının indeksini bul
        purchase_index = list(model.classes_).index(1)

        probability = float(probabilities[purchase_index])

        # Karar eşiğine göre tahmin
        prediction = int(probability >= threshold)

        probability_percent = round(probability * 100, 2)

        # Sonuç mesajı
        if prediction == 1:
            result = """
            ## Satın Alma Bekleniyor

            Model, ziyaretçinin satın alma gerçekleştirme
            olasılığının belirlenen karar eşiğini geçtiğini
            tahmin ediyor.
            """
            color = "#16a34a"
            status = "Satın alma olasılığı yüksek"

        else:
            result = """
            ## Satın Alma Beklenmiyor

            Model, ziyaretçinin satın alma gerçekleştirme
            olasılığının belirlenen karar eşiğinin altında
            olduğunu tahmin ediyor.
            """
            color = "#dc6b35"
            status = "Satın alma olasılığı düşük"

        # Görsel sonuç paneli
        result_html = f"""
        <div style="
            background:white;
            border-radius:16px;
            padding:25px;
            margin-top:15px;
            border:1px solid #e5e7eb;
        ">
            <h3 style="color:{color};">
                {status}
            </h3>

            <h1 style="
                font-size:38px;
                color:#252b45;
            ">
                %{probability_percent}
            </h1>

            <div style="
                background:#e5e7eb;
                height:14px;
                border-radius:10px;
                overflow:hidden;
            ">
                <div style="
                    width:{probability_percent}%;
                    background:{color};
                    height:14px;
                    border-radius:10px;
                "></div>
            </div>

            <p style="color:#64748b; margin-top:12px;">
                Tahmin edilen satın alma olasılığı
            </p>
        </div>
        """

        return result, probability_percent, result_html

    except Exception as e:
        return (
            f"Tahmin sırasında hata oluştu: {str(e)}",
            0,
            ""
        )


        



CUSTOM_CSS = """

/* GENEL SAYFA */

.gradio-container {
    max-width: 1500px !important;
    margin: auto !important;
    background: #f6f7fb !important;
    font-family: Arial, sans-serif !important;
    padding: 20px !important;
}

/* ANA BAŞLIK */

.hero {
    background: linear-gradient(120deg, #25205f, #6657d9);
    padding: 42px;
    border-radius: 20px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(48, 38, 111, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 34px !important;
    font-weight: 700 !important;
}

.hero p {
    color: #e9e7ff !important;
    font-size: 16px !important;
    line-height: 1.7;
}

/* SEKME MENÜSÜ */

.tab-nav {
    border-bottom: 1px solid #e2e5ef !important;
    margin-bottom: 25px !important;
}

.tab-nav button {
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 14px 22px !important;
}

/* BAŞLIKLAR */

h2 {
    color: #252b45 !important;
    font-weight: 700 !important;
}

h3 {
    color: #303956 !important;
    font-weight: 650 !important;
}

/* İSTATİSTİK KARTLARI */

.metric-card {
    background: white;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #e8eaf2;
    min-height: 115px;
    box-shadow: 0 4px 14px rgba(35, 45, 80, 0.04);
}

.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(35, 45, 80, 0.09);
}

.metric-title {
    color: #788198;
    font-size: 14px;
    font-weight: 500;
}

.metric-value {
    color: #252b45;
    font-size: 29px;
    font-weight: 750;
    margin-top: 12px;
}

/* BİLGİ KARTLARI */

.info-card {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #e8eaf2;
    line-height: 1.9;
    color: #47516a;
    box-shadow: 0 4px 14px rgba(35, 45, 80, 0.04);
}

/* GRAFİK ALANLARI */

.plot-container {
    background: white !important;
    border: 1px solid #e8eaf2 !important;
    border-radius: 16px !important;
    padding: 12px !important;
    box-shadow: 0 4px 14px rgba(35, 45, 80, 0.04);
}

/* GİRİŞ ALANLARI */

input, textarea {
    border-radius: 9px !important;
}

button.primary {
    background: linear-gradient(90deg, #5143b8, #7564e8) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
}

/* ALT BİLGİ */

footer {
    display: none !important;
}

"""




with gr.Blocks(
    title="E-Ticaret Akıllı Satın Alma Tahmin Sistemi"
) as demo:

    # Üst başlık
    gr.HTML("""
    <div class="hero">

        <h1>
            E-Ticaret Akıllı Satın Alma Tahmin Sistemi
        </h1>

        <p>
            Makine öğrenmesi destekli ziyaretçi davranışı
            analizi ve satın alma tahmini platformu.
        </p>

    </div>
    """)

    # -------------------------------------------------
    # SEKME 1: GENEL BAKIŞ
    # -------------------------------------------------

    with gr.Tab("Genel Bakış"):

        gr.Markdown(
            "## Proje Genel Bakışı"
        )

        gr.Markdown(
            "E-ticaret ziyaretçilerinin davranışlarını "
            "inceleyerek satın alma eğilimlerini analiz edin."
        )

        with gr.Row():

            gr.HTML(f"""
            <div class="metric-card">
                <div class="metric-title">Toplam Ziyaret</div>
                <div class="metric-value">
                    {total_sessions:,}
                </div>
            </div>
            """)

            gr.HTML(f"""
            <div class="metric-card">
                <div class="metric-title">Satın Alma Sayısı</div>
                <div class="metric-value">
                    {total_purchases:,}
                </div>
            </div>
            """)

            gr.HTML(f"""
            <div class="metric-card">
                <div class="metric-title">Satın Alma Oranı</div>
                <div class="metric-value">
                    %{purchase_rate:.2f}
                </div>
            </div>
            """)

            gr.HTML(f"""
            <div class="metric-card">
                <div class="metric-title">Satın Almama Oranı</div>
                <div class="metric-value">
                    %{no_purchase_rate:.2f}
                </div>
            </div>
            """)

        gr.Markdown(
            "## Ziyaretçi Davranışı Analizleri"
        )

        with gr.Row():

            with gr.Column():

                gr.Markdown("### Aylık Satın Alma Analizi")

                gr.Plot(
                    value=monthly_purchase_chart()
                )

            with gr.Column():

                gr.Markdown("### Ziyaretçi Türü Analizi")

                gr.Plot(
                    value=visitor_purchase_chart()
                )

        gr.Markdown(
            "### Satın Alma Dağılımı"
        )

        gr.Plot(
            value=purchase_distribution_chart()
        )

    # -------------------------------------------------
    # SEKME 2: SATIN ALMA TAHMİNİ
    # -------------------------------------------------

    with gr.Tab("Satın Alma Tahmini"):

        gr.Markdown("""
        ## Ziyaretçi Satın Alma Analizi

        Ziyaretçinin site içindeki davranış bilgilerini girerek
        satın alma olasılığını hesaplayabilirsiniz.

        **Kullanım:** Üç bölümü inceleyin, bilgileri doldurun
        ve hesaplama butonuna basın.
        """)

        gr.HTML("""
        <div class="info-card">
            <b>Bu sistem ne yapar?</b><br>
            Girdiğiniz ziyaretçi bilgilerini eğitilmiş Random Forest
            modeline gönderir ve satın alma olasılığını tahmin eder.
            Sonuç bir tahmindir, satın alma garantisi değildir.
        </div>
        """)

        # 1. SAYFA ZİYARET BİLGİLERİ

        with gr.Accordion("1. Sayfa Ziyaretleri ve Geçirilen Süre", open=True):

            gr.Markdown(
                "Ziyaretçinin sayfa türlerine göre ziyaret sayılarını "
                "ve geçirdiği süreleri saniye cinsinden girin."
            )

            with gr.Row():

                with gr.Column():

                    administrative = gr.Number(
                        label="Yönetim sayfası ziyaret sayısı",
                        value=0,
                        precision=0
                    )

                    administrative_duration = gr.Number(
                        label="Yönetim sayfalarında geçirilen süre (saniye)",
                        value=0
                    )

                    informational = gr.Number(
                        label="Bilgilendirme sayfası ziyaret sayısı",
                        value=0,
                        precision=0
                    )

                with gr.Column():

                    informational_duration = gr.Number(
                        label="Bilgilendirme sayfalarında geçirilen süre (saniye)",
                        value=0
                    )

                    product_related = gr.Number(
                        label="Ürün sayfası ziyaret sayısı",
                        value=1,
                        precision=0
                    )

                    product_related_duration = gr.Number(
                        label="Ürün sayfalarında geçirilen süre (saniye)",
                        value=30
                    )

        # 2. OTURUM VE ZİYARETÇİ BİLGİLERİ

        with gr.Accordion("2. Oturum ve Ziyaretçi Davranışları", open=True):

            gr.Markdown(
                "Ziyaretçinin siteden ayrılma oranlarını, ziyaret ayını "
                "ve ziyaretçi türünü belirtin."
            )

            with gr.Row():

                with gr.Column():

                    bounce_rates = gr.Slider(
                        label="Hemen çıkma oranı",
                        minimum=0,
                        maximum=1,
                        value=0.02,
                        step=0.001
                    )

                    gr.Markdown(
                        "Ziyaretçinin etkileşim kurmadan ayrılma oranı."
                    )

                    exit_rates = gr.Slider(
                        label="Sayfadan çıkış oranı",
                        minimum=0,
                        maximum=1,
                        value=0.04,
                        step=0.001
                    )

                    gr.Markdown(
                        "Ziyaretçinin ilgili sayfadan ayrılma oranı."
                    )

                    special_day = gr.Slider(
                        label="Özel gün yakınlık değeri",
                        minimum=0,
                        maximum=1,
                        value=0,
                        step=0.1
                    )

                with gr.Column():

                    month = gr.Dropdown(
                        choices=[
                            ("Şubat", "Feb"),
                            ("Mart", "Mar"),
                            ("Mayıs", "May"),
                            ("Haziran", "June"),
                            ("Temmuz", "Jul"),
                            ("Ağustos", "Aug"),
                            ("Eylül", "Sep"),
                            ("Ekim", "Oct"),
                            ("Kasım", "Nov"),
                            ("Aralık", "Dec")
                        ],
                        label="Ziyaret edilen ay",
                        value="May"
                    )

                    visitor_type = gr.Dropdown(
                        choices=[
                            ("Geri dönen ziyaretçi", "Returning_Visitor"),
                            ("Yeni ziyaretçi", "New_Visitor"),
                            ("Diğer", "Other")
                        ],
                        label="Ziyaretçi türü",
                        value="Returning_Visitor"
                    )

                    weekend = gr.Checkbox(
                        label="Ziyaret hafta sonu gerçekleşti",
                        value=False
                    )

        # 3. TEKNİK VE TRAFİK BİLGİLERİ

        with gr.Accordion("3. Teknik ve Trafik Bilgileri", open=False):

            gr.Markdown(
                "Bu değerler veri setindeki kategorik kodlardır. "
                "Gerçek cihaz veya bölge isimleri değildir."
            )

            with gr.Row():

                operating_systems = gr.Number(
                    label="İşletim sistemi kodu",
                    value=2,
                    precision=0
                )

                browser = gr.Number(
                    label="Tarayıcı kodu",
                    value=2,
                    precision=0
                )

            with gr.Row():

                region = gr.Number(
                    label="Bölge kodu",
                    value=1,
                    precision=0
                )

                traffic_type = gr.Number(
                    label="Trafik kaynağı kodu",
                    value=2,
                    precision=0
                )

        # TAHMİN BUTONU

        gr.Markdown("---")

        predict_button = gr.Button(
            "Satın Alma Olasılığını Hesapla",
            variant="primary",
            size="lg"
        )

        # TAHMİN SONUÇLARI

        gr.Markdown("## Tahmin Sonucu")

        result_output = gr.Markdown()

        probability_output = gr.Number(
            label="Satın Alma Olasılığı (%)",
            precision=2,
            interactive=False
        )

        result_html = gr.HTML()

        # MODEL FONKSİYONUNU BUTONA BAĞLA

        predict_button.click(
            fn=predict_purchase,
            inputs=[
                administrative,
                administrative_duration,
                informational,
                informational_duration,
                product_related,
                product_related_duration,
                bounce_rates,
                exit_rates,
                special_day,
                month,
                operating_systems,
                browser,
                region,
                traffic_type,
                visitor_type,
                weekend
            ],
            outputs=[
                result_output,
                probability_output,
                result_html
            ]
        )


    # -------------------------------------------------
    # SEKME 3: PROJE HAKKINDA
    # -------------------------------------------------

    with gr.Tab("Proje Hakkında"):


        # PROJEYE KISA GİRİŞ

        gr.HTML("""
        <div style="
            background:#ffffff;
            border:1px solid #e5e7ef;
            border-left:5px solid #6657d9;
            border-radius:12px;
            padding:24px 28px;
            margin-bottom:24px;
        ">
            <div style="
                color:#6657d9;
                font-size:12px;
                font-weight:700;
                letter-spacing:1.5px;
                margin-bottom:10px;
            ">
                PROJE TANITIMI
            </div>

            <h2 style="
                color:#26324a;
                margin:0 0 12px 0;
                font-size:23px;
            ">
                E-ticarette ziyaretçi davranışlarının analizi
            </h2>

            <p style="
                color:#667085;
                line-height:1.8;
                margin:0;
                font-size:15px;
            ">
                Bu uygulama, ziyaretçilerin site içindeki davranışlarını
                analiz ederek satın alma olasılığını tahmin eder.
                Makine öğrenmesi modeli, ziyaret verilerinden yararlanarak
                kullanıcıya anlaşılır bir tahmin sonucu sunar.
            </p>
        </div>
        """)
      

        # PROJENİN AMACI

        gr.Markdown("## Projenin Amacı")

        gr.HTML("""
        <div style="
            background: white;
            padding: 26px;
            border: 1px solid #e8eaf2;
            border-radius: 16px;
            line-height: 1.9;
            color: #47516a;
            margin-bottom: 20px;
        ">
            <h3 style="color: #303956; margin-top: 0;">
                Proje Hakkında
            </h3>

            Bu projenin amacı, e-ticaret sitelerini ziyaret eden
            kullanıcıların davranışlarını inceleyerek satın alma
            eğilimlerini makine öğrenmesi yardımıyla tahmin etmektir.

            <br><br>

            Sistem; sayfa ziyaret sayılarını, sayfalarda geçirilen
            süreleri, oturum davranışlarını ve ziyaretçi türlerini
            değerlendirerek bir satın alma olasılığı üretir.

            <br><br>

            Böylece ziyaretçi davranışlarından elde edilen verilerin
            e-ticaret karar süreçlerinde nasıl kullanılabileceği
            gösterilir.
        </div>
        """)

        # PROJE ÖZET KARTLARI

        gr.Markdown("## Proje Özeti")

        with gr.Row():

            gr.HTML("""
            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:15px;
                padding:22px;
                min-height:110px;
            ">
                <div style="color:#788198;font-size:13px;">
                    Makine Öğrenmesi Modeli
                </div>
                <div style="
                    color:#30266f;
                    font-size:24px;
                    font-weight:700;
                    margin-top:12px;
                ">
                    Random Forest
                </div>
            </div>
            """)

            gr.HTML(f"""
            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:15px;
                padding:22px;
                min-height:110px;
            ">
                <div style="color:#788198;font-size:13px;">
                    Veri Setindeki Kayıt
                </div>
                <div style="
                    color:#30266f;
                    font-size:24px;
                    font-weight:700;
                    margin-top:12px;
                ">
                    {total_sessions:,}
                </div>
            </div>
            """)

            gr.HTML(f"""
            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:15px;
                padding:22px;
                min-height:110px;
            ">
                <div style="color:#788198;font-size:13px;">
                    Model Karar Eşiği
                </div>
                <div style="
                    color:#30266f;
                    font-size:24px;
                    font-weight:700;
                    margin-top:12px;
                ">
                    {threshold:.2f}
                </div>
            </div>
            """)

        # KULLANILAN TEKNOLOJİLER

        gr.Markdown("## Kullanılan Teknolojiler")

        gr.HTML("""
        <div style="
            display:grid;
            grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
            gap:14px;
            margin-bottom:20px;
        ">

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">🐍</div>
                <h3 style="color:#30266f;">Python</h3>
                <p style="color:#687386;line-height:1.6;">
                    Uygulama geliştirme ve modelleme dili.
                </p>
            </div>

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">📊</div>
                <h3 style="color:#30266f;">Pandas</h3>
                <p style="color:#687386;line-height:1.6;">
                    Veri işleme ve veri analizi.
                </p>
            </div>

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">🤖</div>
                <h3 style="color:#30266f;">Scikit-learn</h3>
                <p style="color:#687386;line-height:1.6;">
                    Veri ön işleme ve makine öğrenmesi.
                </p>
            </div>

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">🌲</div>
                <h3 style="color:#30266f;">Random Forest</h3>
                <p style="color:#687386;line-height:1.6;">
                    Satın alma olasılığının tahmin edilmesi.
                </p>
            </div>

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">🖥️</div>
                <h3 style="color:#30266f;">Gradio</h3>
                <p style="color:#687386;line-height:1.6;">
                    Etkileşimli web arayüzü.
                </p>
            </div>

            <div style="
                background:white;
                border:1px solid #e8eaf2;
                border-radius:14px;
                padding:20px;
            ">
                <div style="font-size:25px;">📈</div>
                <h3 style="color:#30266f;">Matplotlib</h3>
                <p style="color:#687386;line-height:1.6;">
                    Grafik ve veri görselleştirme.
                </p>
            </div>

        </div>
        """)

        # MODELİN ÇALIŞMA SÜRECİ

        gr.Markdown("## Modelin Çalışma Süreci")

        gr.HTML("""
        <div style="
            background:white;
            border:1px solid #e8eaf2;
            border-radius:16px;
            padding:25px;
        ">

            <div style="display:flex;gap:16px;margin-bottom:23px;">
                <div style="
                    background:#eeeaff;
                    color:#5143b8;
                    border-radius:12px;
                    min-width:42px;
                    height:42px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:bold;
                ">01</div>
                <div>
                    <b style="color:#303956;">Veri Girişi</b>
                    <p style="color:#687386;margin:6px 0;">
                        Ziyaretçinin sayfa ve oturum bilgileri alınır.
                    </p>
                </div>
            </div>

            <div style="display:flex;gap:16px;margin-bottom:23px;">
                <div style="
                    background:#eeeaff;
                    color:#5143b8;
                    border-radius:12px;
                    min-width:42px;
                    height:42px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:bold;
                ">02</div>
                <div>
                    <b style="color:#303956;">Veri Ön İşleme</b>
                    <p style="color:#687386;margin:6px 0;">
                        Girilen veriler eğitilmiş modelin beklediği
                        biçime dönüştürülür.
                    </p>
                </div>
            </div>

            <div style="display:flex;gap:16px;margin-bottom:23px;">
                <div style="
                    background:#eeeaff;
                    color:#5143b8;
                    border-radius:12px;
                    min-width:42px;
                    height:42px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:bold;
                ">03</div>
                <div>
                    <b style="color:#303956;">Random Forest Analizi</b>
                    <p style="color:#687386;margin:6px 0;">
                        Model ziyaretçi özelliklerini değerlendirir.
                    </p>
                </div>
            </div>

            <div style="display:flex;gap:16px;margin-bottom:23px;">
                <div style="
                    background:#eeeaff;
                    color:#5143b8;
                    border-radius:12px;
                    min-width:42px;
                    height:42px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:bold;
                ">04</div>
                <div>
                    <b style="color:#303956;">Olasılık Hesaplama</b>
                    <p style="color:#687386;margin:6px 0;">
                        Model satın alma olasılığını üretir.
                    </p>
                </div>
            </div>

            <div style="display:flex;gap:16px;">
                <div style="
                    background:#e8f7ef;
                    color:#16834b;
                    border-radius:12px;
                    min-width:42px;
                    height:42px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    font-weight:bold;
                ">05</div>
                <div>
                    <b style="color:#303956;">Tahmin Sonucu</b>
                    <p style="color:#687386;margin:6px 0;">
                        Olasılık karar eşiğiyle karşılaştırılır
                        ve kullanıcıya sonuç sunulur.
                    </p>
                </div>
            </div>

        </div>
        """)

        # VERİ SETİ BİLGİSİ

        gr.Markdown("## Veri Seti")

        gr.HTML(f"""
        <div style="
            background:white;
            border:1px solid #e8eaf2;
            border-radius:16px;
            padding:25px;
            line-height:1.8;
        ">
            <h3 style="color:#30266f;margin-top:0;">
                Online Shoppers Purchasing Intention
            </h3>

            <p style="color:#687386;">
                Projede e-ticaret ziyaretçilerinin davranışlarını
                içeren Online Shoppers Purchasing Intention
                veri seti kullanılmaktadır.
            </p>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:25px;
                margin-top:18px;
            ">
                <div>
                    <div style="color:#788198;font-size:13px;">
                        Toplam kayıt
                    </div>
                    <b style="font-size:23px;color:#303956;">
                        {total_sessions:,}
                    </b>
                </div>

                <div>
                    <div style="color:#788198;font-size:13px;">
                        Model giriş özelliği
                    </div>
                    <b style="font-size:23px;color:#303956;">
                        16
                    </b>
                </div>

                <div>
                    <div style="color:#788198;font-size:13px;">
                        Tahmin hedefi
                    </div>
                    <b style="font-size:23px;color:#303956;">
                        Revenue
                    </b>
                </div>
            </div>
        </div>
        """)
  

   
    # -------------------------------------------------
    # ALT BİLGİ
    # -------------------------------------------------

    gr.Markdown("""
    ---

    <center>

    **E-Ticaret Akıllı Satın Alma Tahmin Sistemi**

    Veri Bilimi ve Makine Öğrenmesi Projesi

    </center>
    """)


# =====================================================
# 7. UYGULAMAYI BAŞLAT
# =====================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS
    )
