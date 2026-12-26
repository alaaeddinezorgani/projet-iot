
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import onnxruntime as ort
import numpy as np

app = FastAPI(
    title="FP32 Model API",
    description="API de prédiction avec un modèle ONNX FP32",
    version="1.0.0"
)

# Chargement du modèle ONNX
MODEL_PATH = "model/model_fp32.onnx"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

class PredictionRequest(BaseModel):
    features: list[float]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model": "FP32",
        "provider": session.get_providers()
    }

@app.post("/predict")
def predict(request: PredictionRequest):

    # Vérifier le nombre de caractéristiques
    if len(request.features) != 3:
        raise HTTPException(
            status_code=422,
            detail="Le modèle attend exactement 3 caractéristiques."
        )

    # Préparer les données
    input_data = np.array(
        [request.features],
        dtype=np.float32
    )

    # Exécuter le modèle ONNX
    logits = session.run(
        ["logits"],
        {"input": input_data}
    )[0]

    # Calculer les probabilités avec Softmax
    scores = logits[0]
    probabilities = np.exp(scores - np.max(scores))
    probabilities = probabilities / np.sum(probabilities)

    predicted_class = int(np.argmax(probabilities))

    return {
        "model": "FP32",
        "predicted_class": predicted_class,
        "logits": scores.tolist(),
        "probabilities": probabilities.tolist()
    }

