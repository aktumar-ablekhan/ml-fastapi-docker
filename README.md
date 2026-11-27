# ML FastAPI Docker

Simple project: train a model on the Iris dataset and serve it with FastAPI in Docker.

## Files
- `train.py` - trains Logistic Regression and saves `model.joblib`
- `main.py` - FastAPI app
- `Dockerfile` - container instructions
- `requirements.txt` - dependencies

## Run locally
```
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs to test the API.

## Run with Docker
```
docker build -t ml-api .
docker run -p 8000:8000 ml-api
```
Open http://localhost:8000/docs

## Endpoints
- `GET /` - returns `{"message": "ML API is running"}`
- `POST /predict` - example body:
```
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```
Response: `{"prediction": "setosa"}`

## SIS-3: Streamlit + MLflow

Install extra packages:
```
pip install -r requirements-ml.txt
```

### MLflow
```
python train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000
- Experiment: `iris-experiment` (3 runs with different `C`)
- Logged: parameters (`C`, `max_iter`), metrics (`accuracy`, `f1_score`), model artifact
- Model Registry: `iris-classifier` (versions 1, 2, 3)

### Streamlit frontend
Start the API first (uvicorn or Docker), then:
```
streamlit run app.py
```
Open http://localhost:8501, enter the flower measurements and press Predict.
