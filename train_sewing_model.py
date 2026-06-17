import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestRegressor 
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error 
import joblib 
import matplotlib.pyplot as plt 

# 1. Load the data 
try: 
    df = pd.read_csv('sewing_data_3.csv') 
    print("CSV loaded successfully!") 
except FileNotFoundError: 
    print("Error: Could not find 'sewing_data_3.csv'. Check your folder!") 
    exit()

# 2. Define Features and Target 
X = df[['fabric_ply', 'stitch_length', 'tension_setting', 'encoder_pulses']] 
y = df['total_thread_length'] 

# 3. Split 80% for training, 20% for testing 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

# 4. Initialize and Train the Random Forest 
model = RandomForestRegressor(n_estimators=100, random_state=42) 
model.fit(X_train, y_train) 

# 5. Evaluate the model 
predictions = model.predict(X_test) 
accuracy = r2_score(y_test, predictions) 
mae = mean_absolute_error(y_test, predictions) 
rmse = root_mean_squared_error(y_test, predictions)

print(f"\n--- Random Forest Results ---") 
print(f"R2 Score: {accuracy:.4f}") 
print(f"MAE: {mae:.2f} cm") 
print(f"RMSE: {rmse:.2f} cm") 

# 6. Save the model to a 'Pickle' file
joblib.dump(model, 'sewing_expert_model_3.pkl')
print("\nSuccess! Your trained model is saved as 'sewing_expert_model_3.pkl'")

# 7. Plot performance 
plt.figure(figsize=(10, 7)) 
plt.scatter(y_test, predictions, color='royalblue', alpha=0.6, label='Predicted vs Actual') 
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Fit') 

# Metrics Text Box
result_text = ( 
    f"Random Forest\n" 
    f"$R^2$: {accuracy:.4f}\n" 
    f"MAE: {mae:.2f} cm\n" 
    f"RMSE: {rmse:.2f} cm" 
) 
plt.text(0.05, 0.95, result_text, transform=plt.gca().transAxes, fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)) 

plt.xlabel("Actual Thread Length (cm)", fontsize=12) 
plt.ylabel("Predicted Thread Length (cm)", fontsize=12) 
plt.title("Random Forest Performance", fontsize=14, fontweight='bold') 
plt.legend(loc='lower right', fontsize=11) 
plt.grid(True, linestyle='--', alpha=0.7) 
plt.tight_layout()
plt.show()
