from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pycaret.clustering import load_model, predict_model

# 1. Memuat Model Klasterisasi
# Pastikan nama file sesuai dengan yang Anda simpan di notebook
model_nama = 'pipeline_wine_cluster'
model = load_model(model_nama)

# 2. Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="Wine Clustering API - PENS Applied Data Science",
    description="API untuk melakukan segmentasi karakteristik kimiawi wine ke dalam kelompok (Cluster).",
    version="1.0.0"
)

# 3. Mendefinisikan Skema Input (Wine Features)
# Sesuai dengan kolom dataset wine.csv tanpa 'quality' dan 'type'
class WineFeatures(BaseModel):
    fixed_acidity: float = 7.4
    volatile_acidity: float = 0.70
    citric_acid: float = 0.00
    residual_sugar: float = 1.9
    chlorides: float = 0.076
    free_sulfur_dioxide: float = 11.0
    total_sulfur_dioxide: float = 34.0
    density: float = 0.9978
    pH: float = 3.51
    sulphates: float = 0.56
    alcohol: float = 9.4

# 4. Membuat Endpoint Prediksi

@app.post("/predict")
def predict_wine_cluster(data: WineFeatures):
    # Mengubah format input menjadi DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Penyesuaian nama kolom: Pydantic menggunakan '_' 
    # sedangkan dataset asli menggunakan spasi (misal: 'fixed acidity')
    input_df.columns = [col.replace('_', ' ') for col in input_df.columns]
    
    # Melakukan penentuan klaster
    predictions = predict_model(model, data=input_df)
    
    # Mengekstrak hasil klaster (biasanya 'Cluster 0', 'Cluster 1', dst)
    assigned_cluster = predictions['Cluster'].iloc[0]
    
    return {
        "status": "success",
        "input_data": data.dict(),
        "assigned_cluster": assigned_cluster,
        "interpretation": f"Sampel ini masuk ke dalam kategori {assigned_cluster}"
    }