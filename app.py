

import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Araç Hasar Tahmini", page_icon="🚗")

with open("Random_Forest_Oversampling.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🚗 Araç Hasar Tahmin Sistemi")
st.write("Araç ve müşteri bilgilerini girerek hasar tahmini yapabilirsiniz.")

st.subheader("Sayısal Özellikler")

numeric_features = [
    "subscription_length", "vehicle_age", "customer_age",
    "region_density", "max_torque", "max_power", "airbags",
    "displacement", "cylinder", "turning_radius", "length",
    "width", "gross_weight", "ncap_rating"
]

values = {}

labels = {
    "subscription_length": "Sigorta Süresi",
    "vehicle_age": "Araç Yaşı",
    "customer_age": "Müşteri Yaşı",
    "region_density": "Bölge Yoğunluğu",
    "max_torque": "Maksimum Tork",
    "max_power": "Maksimum Güç",
    "airbags": "Hava Yastığı Sayısı",
    "displacement": "Motor Hacmi",
    "cylinder": "Silindir Sayısı",
    "turning_radius": "Dönüş Yarıçapı",
    "length": "Araç Uzunluğu",
    "width": "Araç Genişliği",
    "gross_weight": "Brüt Ağırlık",
    "ncap_rating": "NCAP Puanı"
}

for col in numeric_features:
    values[col] = st.number_input(labels[col], value=0.0)

st.subheader("Araç Özellikleri")

binary_features = [
    "is_esc", "is_adjustable_steering", "is_tpms",
    "is_parking_sensors", "is_parking_camera",
    "is_front_fog_lights", "is_rear_window_wiper",
    "is_rear_window_washer", "is_rear_window_defogger",
    "is_brake_assist", "is_power_door_locks",
    "is_central_locking", "is_power_steering",
    "is_driver_seat_height_adjustable",
    "is_day_night_rear_view_mirror", "is_ecw",
    "is_speed_alert"
]

for col in binary_features:
    values[col] = int(st.selectbox(
        col.replace("is_", "").replace("_", " ").title(),
        ["Hayır", "Evet"]
    ) == "Evet")

st.subheader("Kategorik Özellikler")

categories = {
    "region_code": ["C10", "C11", "C12", "C13", "C14", "C15",
                    "C16", "C17", "C18", "C19", "C2", "C20",
                    "C21", "C22", "C3", "C4", "C5", "C6",
                    "C7", "C8", "C9"],
    "segment": ["B1", "B2", "C1", "C2", "Utility"],
    "model": ["M10", "M11", "M2", "M3", "M4", "M5",
              "M6", "M7", "M8", "M9"],
    "fuel_type": ["Diesel", "Petrol"],
    "engine_type": [
        "1.2 L K Series Engine",
        "1.2 L K12N Dualjet",
        "1.5 L U2 CRDi",
        "1.5 Turbocharged Revotorq",
        "1.5 Turbocharged Revotron",
        "F8D Petrol Engine",
        "G12B",
        "K Series Dual jet",
        "K10C",
        "i-DTEC"
    ],
    "rear_brakes_type": ["Drum"],
    "transmission_type": ["Manual"],
    "steering_type": ["Manual", "Power"]
}

selected_categories = {}

for col, options in categories.items():
    selected_categories[col] = st.selectbox(
        col.replace("_", " ").title(),
        ["Diğer (referans kategori)"] + options
    )

if st.button("Hasar Tahmini Yap"):

    for col, options in categories.items():
        for option in options:
            values[f"{col}_{option}"] = int(
                selected_categories[col] == option
            )

    input_data = pd.DataFrame([values])

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Tahmin Sonucu")

    if prediction == 1:
        st.error("Araçta hasar kaydı tahmin edildi.")
    else:
        st.success("Araçta hasar kaydı tahmin edilmedi.")

    st.write(f"Hasar tahmin olasılığı: %{probability * 100:.2f}")

