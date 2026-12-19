# -*- coding: utf-8 -*-
"""
Praca zaliczeniowa nr 2 (229090) - Modele segmentacyjne
PUNKT 1 (cz. A), plik 2/2: analiza zmiennych klasycznych i profil portfela
Autor: Adam

Wejście:  out/policydata_clean.csv (wynik pliku 01_wczytanie_czyszczenie.py)
Wyjście:  out/tabele/t04-t12, out/wykresy/w03-w08 -> rozdział 1.1 raportu
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from config import *

setup()

if not os.path.exists(CLEAN_FILE):
    raise FileNotFoundError(f"Brak {CLEAN_FILE} - najpierw uruchom 01_wczytanie_czyszczenie.py")
df = pd.read_csv(CLEAN_FILE, dtype=CLEAN_DTYPES)
df["territory"] = df["territory"].astype("category")
print("Wczytano oczyszczony zbiór:", df.shape)

# =============================================================================
# 1. STATYSTYKI OPISOWE
# =============================================================================
header("1. Statystyki opisowe")
desc = df[CLASSIC_NUM].describe(percentiles=[.01, .25, .5, .75, .99]).T
desc["skosnosc"] = df[CLASSIC_NUM].skew()
desc["kurtoza"] = df[CLASSIC_NUM].kurt()
desc = desc.round(2)
print(desc)
save_tab(desc, "t04_statystyki_opisowe")

for c in ["car_use", "region"]:
    t = pd.DataFrame({"n": df[c].value_counts(),
                      "pct": (df[c].value_counts(normalize=True) * 100).round(2)})
    print(f"\n{c}\n", t)
    save_tab(t, f"t05_licznosci_{c}")

# territory: liczba poziomów i małe terytoria (argument za efektem losowym w pkt 4)
terr = df.territory.value_counts()
terr_sum = pd.Series({
    "liczba_terytoriow": terr.size,
    "mediana_polis_na_terytorium": terr.median(),
    "min_polis": terr.min(), "max_polis": terr.max(),
    "terytoria_<30_polis": (terr < 30).sum(),
})
print("\nterritory\n", terr_sum)
save_tab(terr_sum.to_frame("wartosc"), "t06_territory_podsumowanie")
save_tab(terr.to_frame("n_polis"), "t07_territory_licznosci")

# =============================================================================
# 2. WYKRESY ROZKŁADÓW
# =============================================================================
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for i, c in enumerate(["insured_age", "years_noclaims", "car_age"]):
    sns.histplot(df[c], bins=40, ax=ax[0, i], color="steelblue")
    sns.boxplot(x=df[c], ax=ax[1, i], color="lightsteelblue")
    ax[0, i].set_title(c)
save_fig("w03_rozklady_wiek_staz_auto")

plt.figure(figsize=(7, 4))
sns.histplot(df.duration, bins=50, color="steelblue")
plt.title("Okres ekspozycji (dni)")
save_fig("w04_duration")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
nb = df.nb_claim.value_counts().sort_index()
ax[0].bar(nb.index.astype(str), nb.values, color="steelblue")
ax[0].set_title(f"Liczba szkód (polisy ze szkodą: {df.has_claim.mean():.1%})")
pos = df.loc[df.amt_claim > 0, "amt_claim"]
if len(pos):
    sns.histplot(np.log10(pos), bins=50, ax=ax[1], color="indianred")
    ax[1].set_xlabel("log10(amt_claim)")
    ax[1].set_title("Wartość szkód > 0 (skala log)")
save_fig("w05_szkodowosc")

q_amt = pos.quantile([.5, .9, .95, .99]).rename("amt_claim_dla_szkod>0").round(0)
print(q_amt)
save_tab(q_amt.to_frame(), "t08_kwantyle_szkod")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x="car_use", data=df, ax=ax[0], color="steelblue")
sns.countplot(x="region", data=df, ax=ax[1], color="steelblue")
save_fig("w06_car_use_region")

# =============================================================================
# 3. PROFIL SZKODOWOŚCI PORTFELA
# =============================================================================
header("3. Profil szkodowości")


def risk_profile(g):
    """Częstość, średnia szkoda i składka czysta w grupie (ilorazy sum, nie średnie ilorazów)."""
    ex, n, a = g.exposure.sum(), g.nb_claim.sum(), g.amt_claim.sum()
    return pd.Series({"n_polis": len(g), "ekspozycja": ex,
                      "czestosc": n / ex if ex else np.nan,
                      "srednia_szkoda": a / n if n else np.nan,
                      "skladka_czysta": a / ex if ex else np.nan})


portfel = risk_profile(df).round(4)
print("Cały portfel:\n", portfel)
save_tab(portfel.to_frame("wartosc"), "t09_portfel")

df["wiek_kat"] = pd.cut(df.insured_age, [0, 25, 35, 45, 55, 65, 200],
                        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"])
df["auto_kat"] = pd.cut(df.car_age, [-np.inf, 2, 5, 10, np.inf],
                        labels=["<=2", "3-5", "6-10", "10+"])
df["staz_kat"] = pd.cut(df.years_noclaims, [-1, 0, 5, 15, 30, np.inf],
                        labels=["0", "1-5", "6-15", "16-30", "30+"])

for i, grp in enumerate(["car_use", "region", "wiek_kat", "auto_kat", "staz_kat"]):
    prof = df.groupby(grp, observed=True).apply(risk_profile).round(4)
    print(f"\n{grp}\n", prof)
    save_tab(prof, f"t10_{i}_profil_{grp}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, m in zip(ax, ["czestosc", "skladka_czysta"]):
        b = a.bar(prof.index.astype(str), prof[m], color="steelblue")
        a.bar_label(b, labels=[f"n={int(v)}" for v in prof.n_polis], fontsize=7)
        a.set_title(f"{m} wg {grp}")
    save_fig(f"w07_{i}_profil_{grp}")

# =============================================================================
# 4. TESTY ZALEŻNOŚCI I KORELACJE
# =============================================================================
header("4. Testy zależności")


def cramers_v(x, y):
    """Test chi2 niezależności + siła zależności (V Cramera)."""
    ct = pd.crosstab(x, y)
    chi2, p, *_ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    return chi2, p, np.sqrt(chi2 / (n * (min(ct.shape) - 1)))


testy = []
for a, b in [("car_use", "region"), ("car_use", "has_claim"),
             ("region", "has_claim"), ("territory", "has_claim")]:
    chi2, p, v = cramers_v(df[a], df[b])
    testy.append({"test": f"chi2: {a} x {b}", "statystyka": chi2, "p": p, "V_Cramera": v})
for c in ["insured_age", "car_age", "years_noclaims", COL_ANNUAL_MILES]:
    u, p = stats.mannwhitneyu(df.loc[df.has_claim == 1, c], df.loc[df.has_claim == 0, c])
    testy.append({"test": f"Mann-Whitney: {c} wg has_claim", "statystyka": u, "p": p})
for c in ["car_use", "region"]:
    grupy = [g.insured_age.values for _, g in df.groupby(c, observed=True)]
    h, p = stats.kruskal(*grupy)
    testy.append({"test": f"Kruskal-Wallis: insured_age wg {c}", "statystyka": h, "p": p})
testy = pd.DataFrame(testy).round(4)
print(testy)
save_tab(testy, "t11_testy_zaleznosci")

corr = df[CLASSIC_NUM].corr(method="spearman").round(2)
save_tab(corr, "t12_korelacje_spearman")
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, cmap="RdBu_r", vmin=-1, vmax=1, fmt=".2f")
plt.title("Korelacje Spearmana - zmienne klasyczne")
save_fig("w08_korelacje")

print("\nGotowe: tabele w", TAB_DIR, "| wykresy w", FIG_DIR)