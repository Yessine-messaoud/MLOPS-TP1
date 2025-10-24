import streamlit as st
from sklearn.datasets import load_iris
from prediction import predict_from_path
from pathlib import Path

st.title("Prédiction d'espèces Iris")
st.write("Entrez les caractéristiques d'une fleur Iris et cliquez sur 'Prédire' pour obtenir la classe prédite et les probabilités.")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("Longueur du sépale (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Largeur du sépale (cm)", 2.0, 4.5, 3.0, 0.1)

with col2:
    petal_length = st.slider("Longueur du pétale (cm)", 1.0, 7.0, 4.35, 0.1)
    petal_width = st.slider("Largeur du pétale (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("Prédire"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    try:
        result = predict_from_path(features, save_path=None, return_proba=True)
        preds = result.get("predictions", [])
        probs = result.get("probabilities", [])

        iris = load_iris()
        if preds:
            pred_idx = int(preds[0])
            pred_name = iris.target_names[pred_idx]
            st.success(f"Prédiction: {pred_name} (classe {pred_idx})")
        else:
            st.warning("Aucune prédiction retournée par le modèle.")

        if probs:
            prob_list = probs[0]
            prob_map = {iris.target_names[i]: float(prob_list[i]) for i in range(len(prob_list))}
            st.write("Probabilités:")
            st.write(prob_map)
    except Exception as e:
        st.error(f"Erreur lors de la prédiction : {e}")
        