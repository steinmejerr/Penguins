import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Indlæs penguin-datasættet direkte fra Seaborn
data = sns.load_dataset("penguins")

# Gør, så hele datasættet vises (ingen afkortning)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

def Main():
    try:
        df = data.copy()
        print("📊 Første 5 rækker i datasættet:\n")
        print(df.head(5))

        print("\nℹ️ Info om datasættet:\n")
        df.info()

        print("\n📈 Statistisk oversigt (describe):\n")
        print(df.describe())

        print("\n❗ Manglende værdier pr. kolonne:\n")
        print(df.isna().sum())

        # print("\n📊 Hele datasættet:\n")
        # print(df)
        # print("\n✅ Datasættet er vist korrekt.")

        print(f"\nAntal rækker: {len(df)} | Antal kolonner: {len(df.columns)}")

    except KeyboardInterrupt:
        print("\n🛑 Programmet blev stoppet af brugeren (Ctrl + C).")
    except Exception as e:
        print(f"\n⚠️ Der opstod en fejl: {e}")
    finally:
        print("\n👋 Programmet er nu afsluttet.")

if __name__ == "__main__":
    Main()
