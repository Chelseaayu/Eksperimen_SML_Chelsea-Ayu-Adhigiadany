"""
automate_Chelsea-Ayu-Adhigiadany.py

File otomatisasi preprocessing untuk dataset Telco Customer Churn.
Merupakan hasil konversi dari notebook eksperimen
(Eksperimen_Chelsea-Ayu-Adhigiadany.ipynb).

Berisi fungsi-fungsi yang melakukan:
1. Data loading
2. Pembersihan data (missing value, duplikat, kolom tidak relevan)
3. Encoding fitur kategorikal
4. Standarisasi fitur numerik
5. Train-test split

Fungsi utama `preprocess_data` mengembalikan data yang siap dilatih.
"""

import argparse
import os

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Kolom numerik yang akan distandarisasi
NUM_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"


def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    df = pd.read_csv(path)
    print(f"[INFO] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: hapus kolom tidak relevan, tangani missing value & duplikat."""
    data = df.copy()

    # 1. Hapus kolom customerID jika ada
    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    # 2. Konversi TotalCharges ke numerik dan imputasi median
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

    # 3. Hapus duplikat
    data = data.drop_duplicates().reset_index(drop=True)

    print(f"[INFO] Setelah pembersihan: {data.shape[0]} baris, "
          f"sisa missing values: {int(data.isnull().sum().sum())}.")
    return data


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan Label Encoding pada seluruh fitur kategorikal."""
    data = df.copy()
    cat_features = data.select_dtypes(include="object").columns.tolist()

    for col in cat_features:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])

    print(f"[INFO] Encoding selesai untuk kolom: {cat_features}")
    return data


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """Standarisasi fitur numerik menggunakan StandardScaler."""
    data = df.copy()
    scaler = StandardScaler()
    existing = [c for c in NUM_FEATURES if c in data.columns]
    data[existing] = scaler.fit_transform(data[existing])
    print(f"[INFO] Standarisasi selesai untuk kolom: {existing}")
    return data


def preprocess_data(path: str, save_path: str = None, test_size: float = 0.2,
                    random_state: int = 42):
    """
    Pipeline preprocessing lengkap.

    Parameter
    ---------
    path : str
        Lokasi file CSV mentah.
    save_path : str, opsional
        Bila diisi, dataset hasil preprocessing akan disimpan ke path ini.
    test_size : float
        Proporsi data uji.
    random_state : int
        Seed agar hasil reproducible.

    Return
    ------
    X_train, X_test, y_train, y_test : data siap dilatih.
    """
    df = load_data(path)
    df = clean_data(df)
    df = encode_features(df)
    df = scale_features(df)

    # Pisahkan fitur dan target
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Simpan dataset hasil preprocessing (gabungan fitur + target)
    if save_path:
        df_clean = X.copy()
        df_clean[TARGET_COL] = y.values
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df_clean.to_csv(save_path, index=False)
        print(f"[INFO] Dataset hasil preprocessing disimpan ke: {save_path}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[INFO] Train-test split selesai. "
          f"X_train={X_train.shape}, X_test={X_test.shape}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Otomatisasi preprocessing dataset Telco Customer Churn."
    )
    parser.add_argument(
        "--input",
        default="../Telco-Customer-Churn_raw.csv",
        help="Path ke file dataset mentah (CSV).",
    )
    parser.add_argument(
        "--output",
        default="Telco-Customer-Churn_preprocessing.csv",
        help="Path untuk menyimpan dataset hasil preprocessing.",
    )
    args = parser.parse_args()

    preprocess_data(args.input, save_path=args.output)
    print("[SELESAI] Preprocessing otomatis berhasil dijalankan.")
