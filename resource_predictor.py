import psutil
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# STEP 1: Collect System Data
# -----------------------------

data = []
print("Collecting system resource data...\n")

for i in range(50):
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory().percent
    disk = psutil.disk_usage('/').percent   

    # Create label based on simple rule
    overload = 1 if cpu > 70 or memory > 75 else 0

    data.append([cpu, memory, disk, overload])

    print(
        f"Sample {i+1}: CPU={cpu}%, "
        f"Memory={memory}%, Disk={disk}%, "
        f"Overload={overload}"
    )

# -----------------------------
# STEP 2: Create DataFrame
# -----------------------------

df = pd.DataFrame(
    data,
    columns=["cpu_usage", "memory_usage", "disk_usage", "overload"]
)

print("\nCollected Data (first 5 rows):")
print(df.head())

# -----------------------------
# STEP 3: Prepare Data
# -----------------------------

X = df[["cpu_usage", "memory_usage", "disk_usage"]]
y = df["overload"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 4: Train ML Model
# -----------------------------

model = LogisticRegression()
model.fit(X_train, y_train)

# -----------------------------
# STEP 5: Evaluate Model
# -----------------------------

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# STEP 6: Predict New Sample
# -----------------------------

# Example system state
new_sample = [[65, 80, 70]]  # CPU %, Memory %, Disk %

result = model.predict(new_sample)

print("\nPrediction for new system state:")
if result[0] == 1:
    print("⚠️ System Overload Predicted")
else:
    print("✅ System Operating Normally")
