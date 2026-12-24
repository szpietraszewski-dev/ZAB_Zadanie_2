# -*- coding: utf-8 -*-
"""
Praca zaliczeniowa nr 2 (229090) - Modele segmentacyjne
PUNKT 1 (cz. A), plik 1/2: wczytanie danych i czyszczenie
Autor: Adam

Wejście:  DATA_DIR/policydata_13.12.2026.csv
Wyjście:  out/policydata_clean.csv  -> oczyszczony zbiór dla CAŁEGO zespołu
          out/tabele/t01-t03        -> t03 = log czyszczenia (reguła, n, %, decyzja)
          out/wykresy/w01
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from config import *

setup()

# =============================================================================
# 1. WCZYTANIE I KONTROLA STRUKTURY
# =============================================================================
header("1. Wczytanie danych")
df = pd.read_csv(os.path.join(DATA_DIR, FILE_NAME), sep = ";")
N0 = len(df)
print("Wymiary:", df.shape)
print(df.dtypes.value_counts())

wymagane = CLASSIC_NUM + CLASSIC_CAT + ["policy_id", "total_miles_driven", "annual_pct_driven"]
brakujace = [c for c in wymagane if c not in df.columns]
if brakujace:
    raise KeyError(f"Brak oczekiwanych kolumn: {brakujace}. Sprawdź nazwy w config.py")

# Ujednolicenie tekstu ("string" zachowuje braki jako <NA>; astype(str) dałby napis "nan")
for c in ["car_use", "region"]:
    df[c] = df[c].astype("string").str.strip().str.title()
    print(f"\n{c}:\n", df[c].value_counts(dropna=False))

# territory = zmienna NOMINALNA; Int64 usuwa ".0", gdy kolumna wczytała się jako float
if pd.api.types.is_numeric_dtype(df["territory"]):
    df["territory"] = df["territory"].astype("Int64")
df["territory"] = df["territory"].astype("string")
df["policy_id"] = df["policy_id"].astype("string")

# =============================================================================
# 2. DUPLIKATY
# =============================================================================
header("2. Duplikaty")
dup = pd.Series({
    "pelne_duplikaty_wierszy": df.duplicated().sum(),
    "duplikaty_policy_id": df["policy_id"].duplicated().sum(),
    "duplikaty_bez_policy_id": df.drop(columns="policy_id").duplicated().sum(),
}, name="liczba")
print(dup)
save_tab(dup.to_frame(), "t01_duplikaty")

df = df.drop_duplicates()
if df["policy_id"].duplicated().any():     # ten sam ID: zostaje rekord z najdłuższą ekspozycją
    df = (df.sort_values("duration", ascending=False)
            .drop_duplicates("policy_id", keep="first")
            .sort_index())
print("Po usunięciu duplikatów:", len(df))

# =============================================================================
# 3. BRAKI DANYCH (jawne NA)
# =============================================================================
header("3. Braki danych")
na = pd.DataFrame({"n_brakow": df.isna().sum(),
                   "pct_brakow": (df.isna().mean() * 100).round(2)})
na = na.sort_values("n_brakow", ascending=False)
print(na[na.n_brakow > 0] if na.n_brakow.sum() else "Brak jawnych braków danych.")
save_tab(na, "t02_braki")


# Zmienne celu nie są imputowane
df = df.dropna(subset=["nb_claim", "amt_claim", "duration"])
for c in CLASSIC_NUM:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())
for c in ["car_use", "region"]:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode()[0])

# =============================================================================
# 4. QUASI-BRAKI I NIESPÓJNOŚCI LOGICZNE (flagi True/False)
# =============================================================================
header("4. Quasi-braki")
dni_uzytkowania = df.annual_pct_driven * 365      # liczba dni, w których auto jeździło

F = pd.DataFrame(index=df.index)
# --- reguły logiczne (bez arbitralnych progów) ---
F["Q1_duration_poza_zakresem"] = (df.duration <= 0) | (df.duration > 366)
F["Q2a_wiek_ponizej_prawa_jazdy"] = df.insured_age < MIN_DRIVING_AGE
F["Q3_car_age_ujemny"] = df.car_age < 0
F["Q4_staz_wiekszy_niz_mozliwy"] = df.years_noclaims > (df.insured_age - MIN_DRIVING_AGE)
F["Q5_niespojne_szkody"] = (((df.nb_claim > 0) & (df.amt_claim <= 0)) |
                            ((df.nb_claim == 0) & (df.amt_claim > 0)))
F["Q6_bledy_techniczne_szkod"] = ((df.amt_claim < 0) | (df.nb_claim < 0) |
                                  (df.nb_claim % 1 != 0))
F["Q7_zerowy_przebieg_telematyczny"] = (df.total_miles_driven <= 0) & (df.duration > 0)
F["Q8_zerowy_przebieg_deklarowany"] = df[COL_ANNUAL_MILES] <= 0
F["Q10_annual_pct_poza_0_1"] = (df.annual_pct_driven < 0) | (df.annual_pct_driven > 1)
F["Q13_dni_jazdy_wiecej_niz_ekspozycja"] = dni_uzytkowania > df.duration + 1   # +1: zaokrąglenia
if all(c in df for c in DAY_COLS):
    F["Q11a_suma_dni_tyg_rozna_od_1"] = (df[DAY_COLS].sum(axis=1) - 1).abs() > PCT_TOL
if {"pct_drive_wkday", "pct_drive_wkend"} <= set(df.columns):
    F["Q11b_wkday_plus_wkend_rozne_od_1"] = (df.pct_drive_wkday + df.pct_drive_wkend - 1).abs() > PCT_TOL
if "avgdays_week" in df:
    F["Q12_avgdays_week_poza_0_7"] = (df.avgdays_week < 0) | (df.avgdays_week > 7)

# --- reguły z progami arbitralnymi (wyłącznie flagi) ---
F["Q2b_wiek_powyzej_MAX_AGE"] = df.insured_age > MAX_AGE
# Przebieg oczekiwany = deklaracja roczna x udział dni, w których auto faktycznie jeździło
expected_miles = df[COL_ANNUAL_MILES] * df.annual_pct_driven
miles_ratio = df.total_miles_driven / expected_miles.replace(0, np.nan)
F["Q9_rozbieznosc_przebiegow"] = (miles_ratio < MILES_RATIO_LOW) | (miles_ratio > MILES_RATIO_HIGH)

quasi = pd.DataFrame({"n": F.sum(), "pct": (F.mean() * 100).round(3)})
print(quasi)

# Rozkład rozbieżności przebiegów - na jego podstawie oceniamy progi Q9
r = miles_ratio.replace([np.inf, -np.inf], np.nan).dropna()
r = r[r > 0]
plt.figure(figsize=(7, 4))
plt.hist(np.log10(r), bins=80, color="steelblue")
for t in (MILES_RATIO_LOW, MILES_RATIO_HIGH):
    plt.axvline(np.log10(t), color="red", ls="--")
plt.xlabel("log10(przebieg zmierzony / przebieg oczekiwany)")
plt.ylabel("liczba polis"); plt.title("Rozbieżność przebiegów")
save_fig("w01_rozbieznosc_przebiegow")
print("\nKwantyle stosunku przebiegów:\n", r.quantile([.01, .05, .5, .95, .99]).round(3))

# =============================================================================
# 5. CZYSZCZENIE
# =============================================================================
header("5. Czyszczenie")
exp_before = (df.duration / 365).sum()

# --- USUWAMY: wartości niemożliwe oraz anomalie (decyzja zespołu: bez flag) ---
REGULY_USUN = ["Q1_duration_poza_zakresem", "Q2a_wiek_ponizej_prawa_jazdy",
               "Q2b_wiek_powyzej_MAX_AGE", "Q3_car_age_ujemny",
               "Q4_staz_wiekszy_niz_mozliwy", "Q5_niespojne_szkody",
               "Q6_bledy_techniczne_szkod", "Q7_zerowy_przebieg_telematyczny",
               "Q8_zerowy_przebieg_deklarowany", "Q9_rozbieznosc_przebiegow",
               "Q11a_suma_dni_tyg_rozna_od_1", "Q11b_wkday_plus_wkend_rozne_od_1",
               "Q13_dni_jazdy_wiecej_niz_ekspozycja"]
REGULY_USUN = [q for q in REGULY_USUN if q in F]      # Q11a/b tworzone warunkowo
usun = F[REGULY_USUN].any(axis=1)

# Ile wierszy usuwa KAŻDA reguła jako jedyna (pokazuje, które reguły najbardziej "kosztują")
tylko_ta = {q: (F[q] & (F[REGULY_USUN].sum(axis=1) == 1)).sum() for q in REGULY_USUN}
print("Wiersze usuwane wyłącznie przez daną regułę:\n", pd.Series(tylko_ta))

df = df.loc[~usun].copy()

# --- KORYGUJEMY: drobne przekroczenia zakresów w zmiennych telematycznych ---
df["annual_pct_driven"] = df.annual_pct_driven.clip(0, 1)
df["avgdays_week"] = df.avgdays_week.clip(0, 7)

df["exposure"] = df.duration / 365
df["has_claim"] = (df.nb_claim > 0).astype(int)

print(f"Usunięto {usun.sum()} wierszy ({usun.mean():.2%}), "
      f"utracona ekspozycja: {1 - df.exposure.sum() / exp_before:.2%}")
# Log czyszczenia: reguła, liczba przypadków, %, podjęta decyzja
quasi["decyzja"] = np.where(quasi.index.isin(REGULY_USUN), "usunięto",
                            "skorygowano (clip)")        # Q10 i Q12
print(quasi)
save_tab(quasi, "t03_quasi_braki")      # tabela do raportu: reguła, n, %, decyzja
# =============================================================================
# 6. EKSPORT DLA ZESPOŁU
# =============================================================================
header("6. Eksport")
df.to_csv(CLEAN_FILE, index=False, encoding="utf-8")
print(f"Zapisano: {CLEAN_FILE}  ({len(df)} obserwacji, {df.shape[1]} kolumn)")
print("Kolumny flag:", [c for c in df.columns if c.startswith("flag_")])
print("Wczytywanie w kolejnych skryptach: pd.read_csv(CLEAN_FILE, dtype=CLEAN_DTYPES)")