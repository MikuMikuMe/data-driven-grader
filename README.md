# data-driven-grader

Creating a data-driven grader using machine learning involves several steps, including data preparation, model training, and evaluating the model. In this example, I'll demonstrate a simple grader for multiple-choice questions using a decision tree classifier. We'll simulate some student exam data and train the model to predict the correct answers.

The example focuses on automating grading for multiple-choice questions, not free-form text answers. Here is a complete Python program for this project:

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Function to generate fake exam data
def generate_data(num_students=100):
    # Assume we have 4 multiple-choice questions with 4 options each (A, B, C, D)
    np.random.seed(42)  # For reproducibility
    data = {
        'Q1': np.random.choice(['A', 'B', 'C', 'D'], num_students),
        'Q2': np.random.choice(['A', 'B', 'C', 'D'], num_students),
        'Q3': np.random.choice(['A', 'B', 'C', 'D'], num_students),
        'Q4': np.random.choice(['A', 'B', 'C', 'D'], num_students),
        'Grade': np.random.choice([0, 1], num_students)  # 1 for correct, 0 for incorrect
    }
    return pd.DataFrame(data)

# Function to preprocess data for machine learning
def preprocess_data(df):
    """
    Convert categorical data to numerical data for machine learning.
    """
    # Map each option to a numerical value
    mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4}
    df_numeric = df.replace(mapping)

    return df_numeric

# Main function to train and evaluate the model
def main():
    try:
        # Generate data
        df = generate_data()

        # Preprocess data
        df_numeric = preprocess_data(df)
        X = df_numeric.drop('Grade', axis=1)
        y = df_numeric['Grade']

        # Split data into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Initialize the classifier
        clf = DecisionTreeClassifier(random_state=42)

        # Train the classifier
        clf.fit(X_train, y_train)

        # Make predictions
        y_pred = clf.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Grading Model Accuracy: {accuracy * 100:.2f}%")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    main()
```

### Explanation:
1. **Data Generation**: The `generate_data` function simulates exam data with multiple-choice responses for 4 questions and assigns a grade (1 for correct answers and 0 for incorrect) randomly.

2. **Data Preprocessing**: The `preprocess_data` function converts categorical data (A, B, C, D) into numerical values, which can be used for training the machine learning model.

3. **Model Training and Evaluation**: We use a `DecisionTreeClassifier` to train the model and evaluate its accuracy on the test data. The `train_test_split` splits the data into training and testing sets.

4. **Error Handling**: The `try-except` block in the `main` function ensures that any runtime errors are caught and reported.

While this example uses a simple decision tree approach with synthetic data, a real-world implementation would likely require more sophisticated models and feature engineering, and would work with real collected data from exams or homework assignments.