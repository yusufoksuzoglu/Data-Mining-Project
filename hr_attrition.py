import pandas as pd
import numpy as np
df = pd.read_csv("IBM_HR_Attrition_Modified.csv")
df.head()
# 1. GENEL YAPI VE TEKRAR EDEN KAYITLAR
print("=== 1. GENEL BAKIŞ ===")
print("Boyut (Satır, Sütun):", df.shape)
print("Birebir tekrar eden (Duplicate) satır sayısı:", df.duplicated().sum())

# 2. TÜM SÜTUNLARDA EKSİK DEĞER (NaN) TARAMASI
print("\n=== 2. EKSİK DEĞER (NaN) TARAMASI ===")
eksik = df.isnull().sum()
eksik_yuzde = (eksik / len(df) * 100).round(2)
print(pd.DataFrame({"Eksik Sayısı": eksik[eksik > 0], "Oran (%)": eksik_yuzde[eksik > 0]}))

# 3. TÜM SAYISAL SÜTUNLARIN ÖZET TABLOSU (Min, Max, Std Kontrolü)
print("\n=== 3. TÜM SAYISAL SÜTUNLARIN ÖZETİ ===")
sayisal_ozet = df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
print(sayisal_ozet.to_string())

# 4. SÜREKLİ SAYISAL DEĞİŞKENLERDE OTOMATİK AYKIRI DEĞER (IQR) TARAMASI
print("\n=== 4. OTOMATİK AYKIRI DEĞER (IQR) TARAMASI ===")
sayisal_cols = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique() > 1]
for col in sayisal_cols:
    if df[col].nunique() > 10:  # 1-4 arası anket puanlarını hariç tut
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        alt_sinir = Q1 - 1.5 * IQR
        ust_sinir = Q3 + 1.5 * IQR
        aykiri = ((df[col] < alt_sinir) | (df[col] > ust_sinir)).sum()
        if aykiri > 0:
            print(f"{col:24s} | Aykırı: {aykiri:3d} | Min: {df[col].min():8.1f} | Max: {df[col].max():8.1f} | Üst Sınır: {ust_sinir:8.1f}")

# 5. TÜM KATEGORİK SÜTUNLARIN İÇERİĞİ VE ATTRITION ORANLARI
print("\n=== 5. TÜM KATEGORİK SÜTUNLAR VE ATTRITION (%) ===")
kat_cols = df.select_dtypes(include=["object"]).columns
for col in kat_cols:
    if col != "Attrition":
        print(f"\n--- {col} (Benzersiz değer: {df[col].nunique()}) ---")
        tablo = pd.crosstab(df[col], df["Attrition"], margins=True)
        tablo["Ayrılma (%)"] = (tablo["Yes"] / tablo["All"] * 100).round(1)
        print(tablo[["No", "Yes", "Ayrılma (%)"]])

# 6. TÜM SAYISAL SÜTUNLARIN HEDEF DEĞİŞKEN (ATTRITION) İLE KORELASYONU
print("\n=== 6. SAYISAL SÜTUNLARIN ATTRITION İLE KORELASYONU ===")
hedef_sayisal = df["Attrition"].map({"No": 0, "Yes": 1})
korelasyonlar = df[sayisal_cols].corrwith(hedef_sayisal).dropna().sort_values()
print(korelasyonlar.round(4).to_string())

# 7. BİRBİRİYLE AŞIRI KORELASYONLU (|r| > 0.80) TÜM SÜTUN ÇİFTLERİ
print("\n=== 7. YÜKSEK KORELASYONLU SÜTUN ÇİFTLERİ (|r| > 0.80) ===")
corr_mat = df[sayisal_cols].corr().abs()
for i in range(len(corr_mat.columns)):
    for j in range(i + 1, len(corr_mat.columns)):
        if corr_mat.iloc[i, j] > 0.80:
            print(f"{corr_mat.columns[i]} <-> {corr_mat.columns[j]}: r = {corr_mat.iloc[i, j]:.4f}")
from scipy.stats import pearsonr, chi2_contingency
from sklearn.feature_selection import mutual_info_classif

# Tekrar eden satırları ve gizli eksikleri (<undefined>) temizleyerek teste hazırla
df_test = df.drop_duplicates().copy()
df_test["JobRole"] = df_test["JobRole"].replace("<undefined>", np.nan)
y_hedef = df_test["Attrition"].map({"No": 0, "Yes": 1})

# 1. TEST: Sabit Sütunlar
sabitler = [c for c in df_test.columns if df_test[c].nunique() <= 1]
print("1) SABİT SÜTUNLAR (Varyans = 0):", sabitler)

# 2. TEST: Sayısal Sütunlarda Doğrusal (Pearson) + Doğrusal Olmayan (Mutual Info) Testi
sayisal_cols = [c for c in df_test.select_dtypes(include=[np.number]).columns if c not in sabitler]

sayisal_sonuc = []
for col in sayisal_cols:
    s = df_test[col].fillna(df_test[col].median())
    r, p_val = pearsonr(s, y_hedef)
    mi = mutual_info_classif(s.values.reshape(-1, 1), y_hedef, random_state=42)[0]
    sayisal_sonuc.append({
        "Sütun": col,
        "Korelasyon (r)": round(r, 4),
        "p-değeri": round(p_val, 4),
        "Mutual_Info": round(mi, 4)
    })

print("\n2) SAYISAL SÜTUNLARIN ANLAMLILIK TABLOSU (Sırasıyla en anlamsızdan en anlamlıya):")
print(pd.DataFrame(sayisal_sonuc).sort_values(by="p-değeri", ascending=False).to_string(index=False))

# 3. TEST: Kategorik Sütunlarda Ki-Kare (Chi-Square) Bağımsızlık Testi
kat_cols = [c for c in df_test.select_dtypes(include=["object"]).columns if c not in ["Attrition"] + sabitler]

kat_sonuc = []
for col in kat_cols:
    tablo = pd.crosstab(df_test[col].fillna("Missing"), df_test["Attrition"])
    chi2, p_val, _, _ = chi2_contingency(tablo)
    kat_sonuc.append({
        "Sütun": col,
        "Ki-Kare (chi2)": round(chi2, 4),
        "p-değeri": round(p_val, 4)
    })

print("\n3) KATEGORİK SÜTUNLARIN Kİ-KARE BAĞIMSIZLIK TESTİ (En anlamsızdan en anlamlıya):")
print(pd.DataFrame(kat_sonuc).sort_values(by="p-değeri", ascending=False).to_string(index=False))

# 4. TEST: Birbirinin Kopyası Olan (Çoklu Doğrusal Bağlantı |r| > 0.80) Sütunlar
print("\n4) AŞIRI KORELASYONLU SÜTUN ÇİFTLERİ (|r| > 0.80):")
corr_mat = df_test[sayisal_cols].corr().abs()
for i in range(len(corr_mat.columns)):
    for j in range(i + 1, len(corr_mat.columns)):
        if corr_mat.iloc[i, j] > 0.80:
            print(f"{corr_mat.columns[i]} <-> {corr_mat.columns[j]}: r = {corr_mat.iloc[i, j]:.4f}")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Tekrar eden 29 satırı sil
df_clean = df.drop_duplicates().copy()

# 2. İstatistiksel test sonuçlarına göre anlamsız / kopya sütunları çıkar
silinecekler = [
    "EmployeeCount", "Over18", "StandardHours",                     # Sabit sütunlar (std = 0)
    "EmployeeNumber",                                               # Kimlik numarası
    "CareerTenure", "CompensationEstimate",                         # Kopya / yüksek korelasyonlu sütunlar
    "SurveyScore", "DepartmentGroup",                               # Yapay gürültü sütunları
    "PerformanceRating", "HourlyRate", "MonthlyRate", "PercentSalaryHike"  # p > 0.50 ve MI ~ 0 olan sütunlar
]
df_clean = df_clean.drop(columns=silinecekler)

# 3. Gizli eksik değer olan '<undefined>' etiketini gerçek NaN yap
df_clean["JobRole"] = df_clean["JobRole"].replace("<undefined>", np.nan)

# 4. Özellikler (X) ve Hedef Değişken (y) ayrımı
X = df_clean.drop(columns=["Attrition"])
y = df_clean["Attrition"].map({"No": 0, "Yes": 1})

# 5. Veri sızıntısını önlemek adına eldeki Seti Eğitim (%80) ve Test (%20) olarak böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 6. Aykırı değerlerin üst sınıra baskılanması (Sınır sadece X_train'den hesaplanır)
for col in ["MonthlyIncome", "DistanceFromHome"]:
    Q1 = X_train[col].quantile(0.25)
    Q3 = X_train[col].quantile(0.75)
    ust_sinir = Q3 + 1.5 * (Q3 - Q1)
    X_train[col] = X_train[col].clip(upper=ust_sinir)
    X_test[col] = X_test[col].clip(upper=ust_sinir)

# 7. Eksik değerleri doldur (Sayısal -> medyan, Kategorik -> en sık görülen değer olacak şekilde)
sayisal_sutunlar = X_train.select_dtypes(include=[np.number]).columns
kategorik_sutunlar = X_train.select_dtypes(include=["object"]).columns

for col in sayisal_sutunlar:
    medyan = X_train[col].median()
    X_train[col] = X_train[col].fillna(medyan)
    X_test[col] = X_test[col].fillna(medyan)

for col in kategorik_sutunlar:
    en_sik = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(en_sik)
    X_test[col] = X_test[col].fillna(en_sik)

# 8. Kategorik sütunları 0-1 sütunlarına çevir (One-Hot Encoding)
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 9. Sayısal sütunları ölçekle (StandardScaler - Yüksek değerli sütunların aşırı ağırlıklandırılmasının önlenmesi)
scaler = StandardScaler()
X_train[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])
X_test[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])

print("Temiz tablo boyutu:", df_clean.shape)
print("Eğitim seti (X_train):", X_train.shape, "| Eksik değer:", X_train.isnull().sum().sum())
print("Test seti (X_test):   ", X_test.shape, "| Eksik değer:", X_test.isnull().sum().sum())
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1. Model: Logistic Regression (Doğrusal ve olasılıksal model)
log_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)              # 0 veya 1 sınıf tahmini
y_prob_log = log_model.predict_proba(X_test)[:, 1]  # İşten ayrılma (1) olasılığı

# 2. Model: Random Forest (Doğrusal olmayan ağaç topluluğu modeli)
rf_model = RandomForestClassifier(
    n_estimators=200,         # 200 farklı karar ağacı kur
    max_depth=6,              # Ezberlemeyi (overfitting) önlemek için ağaç derinliği sınırı
    class_weight="balanced",  # %16'lık azınlık sınıfını dengele
    random_state=42
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

print("Modeller başarıyla eğitildi.")
print("Test setindeki gerçek 'Yes' (ayrılan) sayısı:", y_test.sum())
print("Logistic Regression'ın 'Yes' dediği kişi sayısı:", y_pred_log.sum())
print("Random Forest'ın 'Yes' dediği kişi sayısı:      ", y_pred_rf.sum())
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# 1. Tüm metrikleri tek karşılaştırma tablosunda topla
sonuc_tablosu = pd.DataFrame({
    "Metrik": [
        "Accuracy (Genel Doğruluk)",
        "Precision (Kesinlik - Yes)",
        "Recall (Duyarlılık - Yes)",
        "F1-Score (Yes)",
        "ROC-AUC"
    ],
    "Logistic Regression": [
        accuracy_score(y_test, y_pred_log),
        precision_score(y_test, y_pred_log),
        recall_score(y_test, y_pred_log),
        f1_score(y_test, y_pred_log),
        roc_auc_score(y_test, y_prob_log)
    ],
    "Random Forest": [
        accuracy_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_rf),
        roc_auc_score(y_test, y_prob_rf)
    ]
}).round(4)

print("=== MODEL PERFORMANS KARŞILAŞTIRMA TABLOSU ===")
print(sonuc_tablosu.to_string(index=False))

# 2. Confusion Matrix ve ROC Eğrisi Görselleştirmesi
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Grafik A: Logistic Regression Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Tahmin: No (0)", "Tahmin: Yes (1)"],
            yticklabels=["Gerçek: No (0)", "Gerçek: Yes (1)"])
axes[0].set_title("Logistic Regression - Confusion Matrix")

# Grafik B: Random Forest Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[1],
            xticklabels=["Tahmin: No (0)", "Tahmin: Yes (1)"],
            yticklabels=["Gerçek: No (0)", "Gerçek: Yes (1)"])
axes[1].set_title("Random Forest - Confusion Matrix")

# Grafik C: ROC Eğrisi Karşılaştırması
fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

axes[2].plot(fpr_log, tpr_log, label=f"Logistic Regression (AUC = {roc_auc_score(y_test, y_prob_log):.3f})", linewidth=2)
axes[2].plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_score(y_test, y_prob_rf):.3f})", linewidth=2)
axes[2].plot([0, 1], [0, 1], "k--", label="Rastgele Tahmin (AUC = 0.500)")
axes[2].set_xlabel("False Positive Rate (Yanlış Alarm Oranı)")
axes[2].set_ylabel("True Positive Rate (Recall)")
axes[2].set_title("ROC Eğrisi Karşılaştırması")
axes[2].legend(loc="lower right")

plt.tight_layout()
plt.show()
