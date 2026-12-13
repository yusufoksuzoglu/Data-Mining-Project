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

# 1. TEST: Sabit (Varyansı 0) Sütunlar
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

print("\n2) SAYISAL SÜTUNLARIN ANLAMLILIK TABLOSU (En anlamsızdan en anlamlıya):")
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
