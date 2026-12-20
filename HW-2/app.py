import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title="MLOps26 — Prediction Analysis", layout="wide")
st.title("MLOps26 — Анализ предсказаний модели")
st.markdown("Загрузите CSV с предсказаниями (базовая и новая выборки) для сравнения распределений.")

base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"], key="base")
new_file = st.file_uploader("Новая выборка (CSV)", type=["csv"], key="new")

if base_file is None or new_file is None:
    st.info("Загрузите оба CSV-файла (base и new), чтобы увидеть сравнение.")
    st.stop()

base = pd.read_csv(base_file)
new = pd.read_csv(new_file)

pred_col = None
for candidate in ["prediction", "predicted_price", "price"]:
    if candidate in base.columns and candidate in new.columns:
        pred_col = candidate
        break

if pred_col is None:
    st.error(f"Не найдена колонка предсказания. Ожидается одна из: prediction, predicted_price, price.\n"
             f"Колонки base: {base.columns.tolist()}\nКолонки new: {new.columns.tolist()}")
    st.stop()

st.subheader("Сводка по объектам")
c1, c2 = st.columns(2)
c1.metric("Base rows", len(base))
c2.metric("New rows", len(new))

st.subheader("Распределение предсказаний")
fig1, ax1 = plt.subplots(figsize=(8, 4))
base[pred_col].plot(kind="hist", bins=20, alpha=0.6, label="base", ax=ax1)
new[pred_col].plot(kind="hist", bins=20, alpha=0.6, label="new", ax=ax1)
ax1.set_xlabel(pred_col)
ax1.set_ylabel("Count")
ax1.legend()
st.pyplot(fig1)

st.subheader("Сравнение статистик")
stats = pd.DataFrame({
    "base": base[pred_col].describe(),
    "new": new[pred_col].describe(),
})
st.dataframe(stats)

st.subheader("Распределение по категориям (если есть)")
if "room_type" in base.columns and "room_type" in new.columns:
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    base.groupby("room_type")[pred_col].mean().plot(kind="bar", alpha=0.6, label="base", ax=ax2)
    new.groupby("room_type")[pred_col].mean().plot(kind="bar", alpha=0.6, label="new", ax=ax2)
    ax2.set_ylabel(f"Mean {pred_col}")
    ax2.legend()
    st.pyplot(fig2)
else:
    st.info("Колонка room_type отсутствует — пропускаем категориальную визуализацию.")