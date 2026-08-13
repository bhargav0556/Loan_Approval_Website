import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("loan.csv")

# Remove unnecessary ID column if present
if "Loan_ID" in df.columns:
    df = df.drop("Loan_ID", axis=1)

# Remove missing values
df = df.dropna()

# Convert text columns into numbers
label_encoders = {}

for column in df.select_dtypes(include="object").columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])
    label_encoders[column] = encoder

# Separate input and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Calculate accuracy
accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)
print("Model trained successfully!")

# Save trained model
with open("loan_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save column names
with open("model_columns.pkl", "wb") as file:
    pickle.dump(list(X.columns), file)

# Save encoders
with open("label_encoders.pkl", "wb") as file:
    pickle.dump(label_encoders, file)

print("Files created successfully!")
print("1. loan_model.pkl")
print("2. model_columns.pkl")
print("3. label_encoders.pkl")