import joblib
import pandas as pd

# 1. Load the trained brain
model = joblib.load('sewing_expert_model_3.pkl')

def get_prediction():
    print("\n--- Thread Consumption Predictor ---")
    try:
        # Ask user for inputs
        ply = int(input("Enter Fabric Ply (2 or 3): "))
        density = int(input("Enter Stitch Length (3 or 4): "))
        tension = int(input("Enter Tension Setting (3, 4, or 5): "))
        pulses = int(input("Enter Encoder Pulses recorded: "))

        # Put data into a format the model understands
        # Note: Names must match the training features exactly
        input_data = pd.DataFrame([[ply, density, tension, pulses]], 
                                 columns=['fabric_ply', 'stitch_length', 'tension_setting', 'encoder_pulses'])

        # Get result
        prediction = model.predict(input_data)
        
        print(f"\n>>> Predicted Total Thread Needed: {prediction[0]:.2f} cm")
        
    except ValueError:
        print("Invalid input! Please enter numbers only.")

# Run the predictor
if __name__ == "__main__":
    while True:
        get_prediction()
        cont = input("\nDo another prediction? (y/n): ")
        if cont.lower() != 'y':
            break