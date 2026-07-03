# Import pandas
# WHY: Read catalyst dataset
import pandas as pd

# Import train_test_split
# WHY: Split data into training and testing sets
from sklearn.model_selection import train_test_split

# Import Linear Regression model
# WHY: Our first machine learning model
from sklearn.linear_model import LinearRegression

# Load dataset
# WHY: Read catalyst data
data = pd.read_csv(
    "data/materials_data.csv"
)

# Define input features
# WHY: Variables used for prediction
X = data[
    ["Ni", "Co", "Fe", "Surface_Area_m2g"]
]

# Define target
# WHY: What we want to predict
y = data["Overpotential_mV"]

# Split dataset
# WHY: Create training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
# WHY: Build Linear Regression object
model = LinearRegression()

# Train model
# WHY: Learn patterns from training data
model.fit(
    X_train,
    y_train
)

# Predict test data
# WHY: Estimate overpotential for unseen catalysts
predictions = model.predict(
    X_test
)

# Display predictions
# WHY: See what the model predicted
print("Predicted Values")
print(predictions)

print()

# Display actual values
# WHY: Compare prediction with reality
print("Actual Values")
print(y_test.values)

# Import R² score
# WHY: Measures how well the model explains the target
from sklearn.metrics import r2_score

# Calculate R²
# WHY: Compare predictions with actual values
r2 = r2_score(
    y_test,
    predictions
)

print()
print("R2 Score")
print(r2)

# Import MAE metric
# WHY: Measures average prediction error
from sklearn.metrics import mean_absolute_error

# Calculate MAE
# WHY: Determine average error in mV
mae = mean_absolute_error(
    y_test,
    predictions
)

print()
print("MAE")
print(mae)

# Import RMSE metric
# WHY: Measures prediction error while penalizing large mistakes
from sklearn.metrics import root_mean_squared_error

# Calculate RMSE
# WHY: Determine typical prediction error with extra penalty for large errors
rmse = root_mean_squared_error(
    y_test,
    predictions
)

print()
print("RMSE")
print(rmse)

# Display model coefficients
# WHY: Shows the effect of each feature on the prediction
print()
print("MODEL COEFFICIENTS")

# Create a table of feature names and coefficients
# WHY: Makes the output easier to read
coefficients = pd.DataFrame(
    {
        "Feature": X.columns,
        "Coefficient": model.coef_
    }
)

print(coefficients)

# Import matplotlib
# WHY: Used for plotting graphs
import matplotlib.pyplot as plt

# Create a new figure
# WHY: Prepare a canvas for the coefficient chart
plt.figure(figsize=(8,6))

# Create coefficient bar chart
# WHY: Visualize feature influence
plt.bar(
    coefficients["Feature"],
    coefficients["Coefficient"]
)

# Label x-axis
# WHY: Show feature names
plt.xlabel("Feature")

# Label y-axis
# WHY: Show coefficient values
plt.ylabel("Coefficient")

# Add title
# WHY: Explain the graph purpose
plt.title("Linear Regression Coefficients")

# Add grid
# WHY: Improve readability
plt.grid(True)

# Save figure
# WHY: Keep result in repository
plt.savefig(
    "figures/model_coefficients.png",
    dpi=300,
    bbox_inches="tight"
)

# Show graph
# WHY: Display graph on screen
plt.show()

print("Coefficient graph saved successfully.")

# Save model coefficients to CSV file
# WHY: Keeps the learned feature effects as a permanent result
coefficients.to_csv(
    "results/model_coefficients.csv",
    index=False
)

# Print confirmation message
# WHY: Confirms that the coefficient table was saved successfully
print("Model coefficients saved successfully.")
