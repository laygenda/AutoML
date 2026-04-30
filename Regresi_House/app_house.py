from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pycaret.regression import load_model, predict_model

# 1. Memuat Model Regresi
model_nama = 'pipeline_house_final'
model = load_model(model_nama)

# 2. Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="House Price Prediction API",
    description="API untuk memprediksi harga jual rumah.",
    version="1.0.0"
)

# 3. Mendefinisikan Skema Input (Hanya Top 10 Features)
class HouseFeatures(BaseModel):
    OverallQual: int = 7
    GrLivArea: int = 1700
    TotalBsmtSF: int = 1000
    stFlrSF: int = 1100  
    YearBuilt: int = 2003
    GarageArea: int = 500
    FullBath: int = 2
    BsmtFinSF1: int = 700
    LotArea: int = 8500
    Fireplaces: int = 1

# 4. Membuat Endpoint Prediksi
@app.post("/predict")
def predict_house_price(data: HouseFeatures):
    # Mengubah format input menjadi DataFrame
    input_df = pd.DataFrame([data.dict()])
    input_df.columns = [col.replace('stFlrSF', '1stFlrSF') for col in input_df.columns]

    missing_cols = ['MSSubClass', 'MSZoning', 'LotFrontage', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 'OverallCond', 'YearRemodAdd', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'MasVnrArea', 'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', '2ndFlrSF', 'LowQualFinSF', 'BsmtFullBath', 'BsmtHalfBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'KitchenQual', 'TotRmsAbvGrd', 'Functional', 'FireplaceQu', 'GarageType', 'GarageYrBlt', 'GarageFinish', 'GarageCars', 'GarageQual', 'GarageCond', 'PavedDrive', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'PoolQC', 'Fence', 'MiscFeature', 'MiscVal', 'MoSold', 'YrSold', 'SaleType', 'SaleCondition']
    
    for col in missing_cols:
        input_df[col] = None
        
    # Melakukan prediksi
    predictions = predict_model(model, data=input_df)
    
    # Mengekstrak hasil prediksi (SalePrice)
    predicted_price = float(predictions['prediction_label'].iloc[0])
    
    return {
        "status": "success",
        "input_features": data.dict(),
        "predicted_sale_price": f"${predicted_price:,.2f}",
        "currency": "USD"
    }