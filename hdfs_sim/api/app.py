import os
import yaml
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
from stable_baselines3 import PPO
app = FastAPI(title='HDFS Replication Simulator API')
model = None

class PredictRequest(BaseModel):
    observation: List[float]

class PredictResponse(BaseModel):
    actions: List[int]

@app.on_event('startup')
def load_model():
    global model
    model_path = os.environ.get('HDFS_MODEL_PATH')
    if model_path and os.path.exists(model_path):
        print(f'Loading model from {model_path}...')
        model = PPO.load(model_path)
        print('Model loaded successfully.')
    else:
        print('Warning: No model loaded. Set HDFS_MODEL_PATH environment variable to load a PPO model. Falling back to static baseline behavior is not implemented here but you can handle it.')

@app.post('/predict', response_model=PredictResponse)
def predict_replication(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail='Model is not loaded on the server.')
    obs = np.array(request.observation, dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    return PredictResponse(actions=action.tolist())

@app.get('/health')
def health_check():
    return {'status': 'ok', 'model_loaded': model is not None}