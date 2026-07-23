import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.metrics import accuracy_score


# Load Excel file
df = pd.read_excel("data/gym_recommendation.xlsx")

# Strip any extra spaces just in case
df.columns = df.columns.str.strip()

# Encode categorical features
df['Sex'] = df['Sex'].map({'Male':0, 'Female':1})
df['Hypertension'] = df['Hypertension'].map({'No':0, 'Yes':1})
df['Diabetes'] = df['Diabetes'].map({'No':0, 'Yes':1})
level_map = {'Beginner':0, 'Intermediate':1, 'Advanced':2}
df['Level'] = df['Level'].map(level_map)

# Encode target 
le_goal = LabelEncoder()
df['Fitness_Goal_Enc'] = le_goal.fit_transform(df['Fitness Goal'])

# Features and target
feature_cols = ['Age', 'Sex', 'Height', 'Weight', 'BMI', 'Hypertension', 'Diabetes', 'Level']
X = df[feature_cols]
y = df['Fitness_Goal_Enc']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Save model and label encoder
joblib.dump(clf, "models/fitness_goal_model.pkl")
joblib.dump(le_goal, "models/le_goal.pkl")

y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model training completed!")
print(f"Accuracy on test set: {accuracy*100:.2f}%")

print("Model training completed and saved!")
