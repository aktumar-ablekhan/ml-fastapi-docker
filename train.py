from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-experiment")

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# try a few values of C (hyperparameter)
for C in [0.1, 1.0, 10.0]:
    with mlflow.start_run(run_name=f"logreg_C={C}"):
        model = LogisticRegression(C=C, max_iter=200)
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")

        # parameters
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", C)
        mlflow.log_param("max_iter", 200)

        # metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        # model artifact + registry
        mlflow.sklearn.log_model(
            model, name="model", registered_model_name="iris-classifier"
        )

        print(f"C={C} accuracy={accuracy:.3f} f1={f1:.3f}")

# the last model is saved for the API
joblib.dump(model, "model.joblib")
print("Model saved to model.joblib")
