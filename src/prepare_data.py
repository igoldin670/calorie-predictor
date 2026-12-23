#src/prepare_data.py
#builds data/tdee_data.csv from three published studies that measured daily
#energy expenditure with doubly labeled water. all three are CC BY, links in the README
from pathlib import Path
import pandas as pd

OUT_CSV = Path(__file__).resolve().parents[1] / "data" / "tdee_data.csv"
PLOS = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone."
KCAL_PER_MJ = 1000 / 4.184


def health_abc():
    """US adults in their 70s and early 80s (Valiani et al. 2017)."""
    d = pd.read_csv(PLOS + "0186289.s002", low_memory=False)
    d = d[d["comment"] != "TEE failed QC"]  #flagged by the study itself
    return pd.DataFrame({
        "study": "health_abc",
        "age": d["age23ee"],
        "sex": d["gender"].str.strip().map({"Men": "male", "Women": "female"}),
        "height_cm": d["height_y1"] * 100,
        "weight_kg": d["eewtk"],
        "body_fat_pct": d["eetotpf"],
        "tdee_kcal": d["eeteekcal"],
    })


def brazil():
    """Low-income women in Maceio, Brazil (Albuquerque et al. 2015)."""
    d = pd.read_excel(PLOS + "0131891.s001", engine="openpyxl")
    d = d[d["Lean mass (kg)"] <= d["Weight (Kg)"]]  #one row has more lean mass than body weight
    return pd.DataFrame({
        "study": "brazil",
        "age": d["Age (years)"],
        "sex": "female",
        "height_cm": d["Height (cm)"],
        "weight_kg": d["Weight (Kg)"],
        "body_fat_pct": d["Body fat (%)"],
        "tdee_kcal": d["TEE (kcal)"],
    })


def finland():
    """Finnish men, first measurement only, before training (Kinnunen et al. 2019)."""
    x = pd.ExcelFile(PLOS + "0219563.s003", engine="openpyxl")
    people = x.parse("Personal", header=None, skiprows=2, nrows=15).set_index(0)
    dlw = x.parse("DLW,TBW", header=None, skiprows=5, nrows=15).set_index(0)
    assert list(people.index) == list(dlw.index), "participant ids don't line up"
    return pd.DataFrame({
        "study": "finland",
        "age": people[2],
        "sex": "male",
        "height_cm": people[3] * 100,
        "weight_kg": (people[5] + people[6]) / 2,  #before and after the measurement
        "body_fat_pct": dlw[10],
        "tdee_kcal": dlw[5] * KCAL_PER_MJ,
    })


if __name__ == "__main__":
    df = pd.concat([health_abc(), brazil(), finland()], ignore_index=True)
    #if a source file ever changes, stop here instead of training on something odd
    assert df["study"].value_counts().to_dict() == {"health_abc": 301, "brazil": 66, "finland": 15}
    assert not df.isna().any().any()
    df = df.round({"height_cm": 1, "weight_kg": 1, "body_fat_pct": 1, "tdee_kcal": 0})
    df = df.astype({"age": int, "tdee_kcal": int})
    df.to_csv(OUT_CSV, index=False)
    print(f"[SAVED]  {OUT_CSV}  ({len(df)} people)")
