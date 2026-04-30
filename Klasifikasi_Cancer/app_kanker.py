from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pycaret.classification import load_model, predict_model

# 1. Memuat Model PyCaret
# Pastikan nama di bawah ini sama persis dengan nama file .pkl Anda (tanpa ekstensi .pkl)
model_nama = 'pipeline_kanker_final' 
model = load_model(model_nama)

# 2. Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="Cancer Classification API",
    description="API untuk memprediksi klasifikasi kanker menggunakan model Extra Trees.",
    version="1.0.0"
)

# 3. Mendefinisikan Skema Input Data (Pydantic)
# Sesuai dengan kolom fitur pada dataset cancer.csv
class PatientFeatures(BaseModel):
    age: int = 5
    menopause: int = 1
    tumor_size: int = 1
    inv_nodes: int = 1
    node_caps: int = 2
    deg_malig: int = 1
    breast: int = 3
    breast_quad: int = 1
    irradiat: int = 1

# 4. Membuat Endpoint Prediksi
@app.post("/predict")
def predict_cancer(data: PatientFeatures):
    # Mengubah format input (JSON) menjadi DataFrame Pandas
    input_df = pd.DataFrame([data.dict()])
    
    # Penyesuaian nama kolom: Pydantic menggunakan underscore (tumor_size),
    # sedangkan dataset asli menggunakan tanda hubung (tumor-size). Kita kembalikan formatnya.
    input_df.columns = [col.replace('_', '-') for col in input_df.columns]
    
    # Melakukan prediksi menggunakan model PyCaret
    predictions = predict_model(model, data=input_df)
    
    # Mengekstrak hasil (Label 0/1 dan Probabilitas)
    pred_label = int(predictions['prediction_label'].iloc[0])
    pred_score = float(predictions['prediction_score'].iloc[0])
    
    # Membuat format output response JSON
    hasil_interpretasi = "Positif Kanker (Class 1)" if pred_label == 1 else "Negatif Kanker (Class 0)"
    
    return {
        "status": "success",
        "input_data": data.dict(),
        "prediction_class": pred_label,
        "confidence_score": f"{pred_score * 100:.2f}%",
        "interpretation": hasil_interpretasi
    }