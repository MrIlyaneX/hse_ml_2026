"""Много код-шаблона взял из демо, что было на лекции - https://github.com/Murcha1990/ML_AI26/blob/main/Week2_Regression/Streamlit/demo/app.py"""

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "ridge_model.pickle"

# взял, чтоб можно было подтянуть данные-тест и по ним строить графики - либо по csv что передаст юзер
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


@st.cache_resource
def load_model():
    with open(ARTIFACT_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train_data():
    return pd.read_csv(TRAIN_URL)


saved = load_model()
model = saved["Ridge"]
encoder = saved["OneHotEncoder"]
cat_cols = saved["cat_cols"]
features = saved["features"]
scaler = saved["StandardScaler"]
categories = dict(zip(cat_cols, encoder.categories_))

st.title("Предсказание цен на машину")
st.caption("По заданным данным скажем, за сколько можно продать или купить авто")

with st.form("car"):
    name = st.text_input("Марка и модель", placeholder="Maruti Swift")
    left, right = st.columns(2)

    with left:
        year = st.number_input("Год выпуска", value=2015)
        km_driven = st.number_input("Пробег, км", min_value=0, value=60_000)
        fuel = st.selectbox("Топливо", categories["fuel"])
        seller_type = st.selectbox("Тип продавца", categories["seller_type"])
        transmission = st.selectbox("Коробка передач", categories["transmission"])
        owner = st.selectbox("Категория владельца", categories["owner"])

    with right:
        mileage = st.number_input("Экономичность, км/л или км/кг", value=18.0)
        engine = st.number_input("Объём двигателя, кубики", value=1200)
        max_power = st.number_input("Мощность, bhp", value=80.0)
        torque = st.number_input("Крутящий момент, Н*м", value=190.0)
        rpm = st.number_input("Обороты при пиковом моменте, об/мин", value=2000)
        seats = st.selectbox("Число мест", categories["seats"])

    submitted = st.form_submit_button("Предсказать")

if submitted:
    if not name.strip():
        st.error("Уткажи марку и модель")
    else:
        car = pd.DataFrame(
            [
                {
                    "name": name.strip()[0],
                    "year": year,
                    "km_driven": km_driven,
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                    "mileage": mileage,
                    "engine": engine,
                    "max_power": max_power,
                    "torque": torque,
                    "max_torque_rpm": rpm,
                    "seats": seats,
                }
            ]
        )

        encoded = encoder.transform(car[cat_cols])
        car = car.drop(columns=cat_cols).join(encoded)
        scaled = scaler.transform(car[features])
        price = model.predict(scaled)[0]
        st.metric("Прогноз цены", f"{price:,.0f}")

st.subheader("Анализ данных")
uploaded = st.file_uploader("Свой CSV для графиков (по дефолту тот что был в блокноте)", type="csv")

try:
    data = pd.read_csv(uploaded) if uploaded is not None else load_train_data()
except Exception as e:
    st.warning(f"Не удалось прочитать данные для графиков : {e}")
else:
    if "year" not in data:
        st.info("Нужна колонка year")
    else:
        data["year"] = pd.to_numeric(data["year"], errors="coerce")
        st.bar_chart(data.groupby("year").size().rename("Кол-во машин"))

        if "selling_price" in data:
            data["selling_price"] = pd.to_numeric(data["selling_price"], errors="coerce")
            median_price = data.groupby("year")["selling_price"].median()
            st.line_chart(median_price.rename("Медианная цена"))

st.subheader("Коэффициенты Ridge модели")
weights = pd.Series(model.coef_, index=features, name="Коэффициенты")
top_features = weights.abs().nlargest(15).index
st.bar_chart(weights.loc[top_features], horizontal=True)
