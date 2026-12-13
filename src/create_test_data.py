import os
import pandas as pd
import numpy as np

# Opprett data-mappen dersom den ikke finnes
os.makedirs("data", exist_ok=True)

# Sett random seed for repeterbare data
np.random.seed(42)

n_rows = 250

# 1. Generer datoer over et halvt år
dates = pd.date_range(start="2026-01-01", periods=n_rows, freq="D")

# 2. Generer kategorier
departments = ["IT", "Marketing", "Sales", "HR", "Finance", "Operations"]
vendors = ["Cloud Services AS", "Office Depot", "Ad Agency Ltd", "Consulting Group", "Hardware Inc"]

dept_list = np.random.choice(departments, size=n_rows)
vendor_list = np.random.choice(vendors, size=n_rows)

# 3. Generer numeriske finansdata (Budsjett, Faktisk, Spend)
budget = np.random.uniform(5000, 50000, size=n_rows).round(2)
# Legg til noen avvik for å teste variansanalyse
actual = budget + np.random.normal(loc=500, scale=4000, size=n_rows).round(2)
actual = np.maximum(actual, 1000) # Sikre positive verdier

# Legg inn noen få anomalier for Isolation Forest
actual[15] = 185000.00
actual[82] = 240000.00

# Spend-tall for Benford-test (skjevt fordelte beløp)
spend = np.random.exponential(scale=12000, size=n_rows).round(2) + 10.0

# 4. Bygg DataFrame
df = pd.DataFrame({
    "Date": dates,
    "Department": dept_list,
    "Vendor": vendor_list,
    "Budget": budget,
    "Actual": actual,
    "Spend": spend,
    "Quantity": np.random.randint(1, 50, size=n_rows)
})

# Lagre til data/financial_test_data.csv
output_path = os.path.join("data", "financial_test_data.csv")
df.to_csv(output_path, index=False)

print(f"✅ Genererte {len(df)} rader med test-data i '{output_path}'!")