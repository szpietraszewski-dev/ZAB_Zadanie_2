# -*- coding: utf-8 -*-
"""
Praca zaliczeniowa nr 2 (229090) - wspólna konfiguracja projektu.
Importują ją wszystkie skrypty (01_..., 02_..., a później skrypty pozostałych osób).
Prowadzący zmienia TYLKO DATA_DIR.
"""
import os
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # wykresy zapisywane do plików, bez okien
import matplotlib.pyplot as plt
import seaborn as sns
import scipy

# =============================================================================
# ŚCIEŻKI
# =============================================================================
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"                         # <- katalog z plikiem danych (do podmiany)
FILE_NAME = "policydata_13.12.2026.csv"                         # wyniki zapisywane względem miejsca uruchomienia
CLEAN_FILE = os.path.join(OUT_DIR, "policydata_clean.csv")
TAB_DIR = os.path.join(OUT_DIR, "tabele")
FIG_DIR = os.path.join(OUT_DIR, "wykresy")
SEED = 2026

# =============================================================================
# NAZWY KOLUMN (zgodne z oryginalnym plikiem - uwaga na nietypowe nazwy!)
# =============================================================================
COL_ANNUAL_MILES = "annual_miles_drive"   # w pliku bez "n" na końcu (nie "annual_miles_driven")
DAY_COLS = ["pct_drive_mon", "pct_drive_tue", "pct_drive_wed", "pct_drive_thr",  # "thr", nie "thu"
            "pct_drive_fri", "pct_drive_sat", "pct_drive_sun"]

CLASSIC_NUM = ["duration", "insured_age", "car_age", "years_noclaims",
               COL_ANNUAL_MILES, "nb_claim", "amt_claim"]
CLASSIC_CAT = ["car_use", "region", "territory"]

# Typy przy wczytywaniu oczyszczonego pliku (CSV nie pamięta typów)
CLEAN_DTYPES = {"policy_id": "string", "territory": "string",
                "car_use": "category", "region": "category"}

# =============================================================================
# PROGI REGUŁ QUASI-BRAKÓW
#  - progi LOGICZNE (wynikają z definicji zmiennej / prawa) -> mogą usuwać wiersze
#  - progi ARBITRALNE (ustalone przez nas) -> tylko flagują, nigdy nie usuwają
# =============================================================================
MIN_DRIVING_AGE = 16      # LOGICZNY: minimalny wiek prawa jazdy w USA; w danych
                          # years_noclaims często = insured_age - 16, co to potwierdza
PCT_TOL = 0.01            # LOGICZNY: tolerancja zaokrągleń przy sumie udziałów = 1
MAX_AGE = 95              # ARBITRALNY: powyżej - wartość podejrzana, tylko flaga
MILES_RATIO_LOW = 0.1     # ARBITRALNY: przebieg zmierzony < 10% oczekiwanego -> flaga
MILES_RATIO_HIGH = 10     # ARBITRALNY: przebieg zmierzony > 10x oczekiwany -> flaga


# =============================================================================
# FUNKCJE POMOCNICZE
# =============================================================================
def setup():
    """Ustawienia wspólne: ziarno, wygląd wydruków i wykresów, foldery, wersje pakietów."""
    np.random.seed(SEED)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 50)
    sns.set_theme(style="whitegrid")
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print("Python", platform.python_version())
    for m in (pd, np, matplotlib, sns, scipy):
        print(f"{m.__name__:12s}", m.__version__)


def header(txt):
    """Nagłówek sekcji w wydruku wyników."""
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


def save_tab(df_, name):
    """Zapis tabeli do CSV (utf-8-sig -> poprawne polskie znaki w Excelu)."""
    df_.to_csv(os.path.join(TAB_DIR, name + ".csv"), encoding="utf-8-sig")


def save_fig(name):
    """Zapis bieżącego wykresu do PNG i zamknięcie go (oszczędność pamięci)."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=150)
    plt.close()