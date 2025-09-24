from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# 加载模型
resale_model = joblib.load("resale_model.pkl")
rental_model = joblib.load("rental_model.pkl")

app = FastAPI(title="Real Estate Price Prediction API")

# 定义请求数据模型
class PropertyData(BaseModel):
    Property_Project: str
    Property_Type: str
    Address_Block: str
    Address_Floor: int
    GFA_m2: float
    Furnishing: str
    Number_of_Bedrooms: int
    Number_of_Bathrooms: int

@app.post("/predict")
def predict(data: PropertyData):
    # 转为 DataFrame
    df = pd.DataFrame([data.dict()])

    # 预测
    resale_price = float(resale_model.predict(df)[0])
    rental_fee = float(rental_model.predict(df)[0])

    return {
        "resale_price": resale_price,
        "rental_fee": rental_fee
    }
