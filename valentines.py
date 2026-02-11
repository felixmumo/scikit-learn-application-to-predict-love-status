#scikit learn application to predict if someone is loved or not based on hours of talking and 
#whether they will get flowers on valentines day or not
# -----------------------------------------
# Simple Scikit-learn Project
# Valentine's Day Love Prediction
# -----------------------------------------
# Import required libraries
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# Step 1: Create dataset
# X = Hours of talking and whether they will get flowers (1 for yes, 0 for no)
X = np.array([[1, 0], [2, 0], [3, 0], [4, 0], [5, 1], [6, 1], [7, 1], [8, 1]])
# y = Loved (1) or Not Loved (0)    
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
# Step 2: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)   
# Step 3: Create the model
model = LogisticRegression()
# Step 4: Train the model
model.fit(X_train, y_train)
# Step 5: Make predictions
y_pred = model.predict(X_test)
# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
# Step 7: Predict for a new person based on user input
hours_talking = int(input("Enter hours of talking: "))
flowers = int(input("Will they get flowers? (1 for yes, 0 for no): "))
result = model.predict([[hours_talking, flowers]])
print("Hours of Talking:", hours_talking)
print("Will they get flowers?", "Yes" if flowers == 1 else "No")
if result[0] == 1:
    print("Prediction: They are likely to be LOVED")
else:
    print("Prediction: They are likely to be NOT LOVED")
    