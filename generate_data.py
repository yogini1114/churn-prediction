"""
generate_data.py
-----------------
Creates a small synthetic "Telco-style" customer churn dataset and saves it
to data/dataset.csv. This stands in for a real/public churn CSV so the
project can run fully offline with no external downloads.

Run once:
    python generate_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000  # number of customers (small, per SRS constraints)

customer_id = [f"CUST{i:05d}" for i in range(1, N + 1)]

age = np.random.randint(18, 75, size=N)

tenure_months = np.random.randint(0, 73, size=N)  # 0 to 72 months (6 years)

contract_type = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    size=N,
    p=[0.55, 0.25, 0.20],
)

monthly_charges = np.round(np.random.normal(loc=65, scale=25, size=N).clip(18, 150), 2)

internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], size=N, p=[0.35, 0.45, 0.20]
)

tech_support = np.random.choice(["Yes", "No"], size=N, p=[0.4, 0.6])

payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    size=N,
)

# Introduce a small number of missing values to give interns real cleaning practice
missing_idx = np.random.choice(N, size=int(N * 0.03), replace=False)
monthly_charges_with_na = monthly_charges.astype(object)
monthly_charges_with_na[missing_idx] = None

# --- Build churn label with realistic, clearly learnable relationships ---
# Base churn probability
churn_prob = np.full(N, 0.10)

# Month-to-month contracts churn much more; long contracts are sticky
churn_prob += np.where(contract_type == "Month-to-month", 0.45, 0.0)
churn_prob += np.where(contract_type == "One year", 0.05, 0.0)
churn_prob += np.where(contract_type == "Two year", -0.10, 0.0)

# Fiber optic customers churn more (pricier/less reliable), no-internet customers churn less
churn_prob += np.where(internet_service == "Fiber optic", 0.15, 0.0)
churn_prob += np.where(internet_service == "No", -0.10, 0.0)

# Longer tenure => notably less likely to churn (strong, learnable signal)
churn_prob -= (tenure_months / 72) * 0.45

# No tech support => more churn
churn_prob += np.where(tech_support == "No", 0.15, 0.0)

# Higher monthly charges => more churn
churn_prob += (monthly_charges - 65) / 100 * 0.25

# Clip to valid probability range
churn_prob = np.clip(churn_prob, 0.02, 0.95)

churn = np.where(np.random.rand(N) < churn_prob, "Yes", "No")

df = pd.DataFrame(
    {
        "customer_id": customer_id,
        "age": age,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "monthly_charges": monthly_charges_with_na,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "payment_method": payment_method,
        "churn": churn,
    }
)

df.to_csv("data/dataset.csv", index=False)
print(f"Saved {len(df)} rows to data/dataset.csv")
print(df["churn"].value_counts(normalize=True).rename("proportion"))
