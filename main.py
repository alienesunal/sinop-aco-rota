import streamlit as st
from streamlit_folium import st_folium

from config import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_EVAPORATION,
    DEFAULT_INITIAL_PHEROMONE,
    DEFAULT_NUM_ANTS,
    DEFAULT_NUM_ITERATIONS,
    DEFAULT_Q,
    START_NODE_INDEX,
)
from core.ant_algorithm import AntColonyTSP
from core.matrix_utils import get_locations_and_matrix
from data.coordinates import LOCATIONS
from visual.plotting import build_route_map, plot_convergence

st.set_page_config(
    page_title="Sinop Okul Dağıtım Rotası - ACO",
    page_icon="🚚",
    layout="wide",
)

st.title("Sinop İl MEM → 15 Okul En Kısa Rota Optimizasyonu (ACO)")
st.caption(
    "Karınca Kolonisi Algoritması (Ant Colony Optimization) ve gerçek sürüş mesafe matrisi ile rota planlama uygulaması."
)

try:
    places, dist_matrix = get_locations_and_matrix(LOCATIONS)
except Exception as exc:
    st.error(f"Konum veya mesafe matrisi yüklenirken hata oluştu: {exc}")
    st.stop()

st.sidebar.header("ACO Parametreleri")
num_ants = st.sidebar.slider("Karınca Sayısı", min_value=5, max_value=100, value=DEFAULT_NUM_ANTS, step=5)
num_iterations = st.sidebar.slider(
    "İterasyon Sayısı", min_value=10, max_value=300, value=DEFAULT_NUM_ITERATIONS, step=10
)
alpha = st.sidebar.slider("Feromon Etkisi (α)", min_value=0.1, max_value=5.0, value=DEFAULT_ALPHA, step=0.1)
beta = st.sidebar.slider("Mesafe/Sezgisel Etkisi (β)", min_value=0.1, max_value=6.0, value=DEFAULT_BETA, step=0.1)
evaporation = st.sidebar.slider(
    "Buharlaşma Oranı (ρ)", min_value=0.05, max_value=0.90, value=DEFAULT_EVAPORATION, step=0.05
)
use_seed = st.sidebar.checkbox("Tekrarlanabilirlik için sabit tohum (seed=42) kullan", value=False)
run_clicked = st.sidebar.button("Algoritmayı Çalıştır", type="primary", use_container_width=True)

with st.expander(f"Kayıtlı Noktalar ({len(places)} Adet: 1 Merkez + 15 Okul)", expanded=False):
    place_rows = [
        {
            "No": p["id"],
            "Tür": "Başlangıç/Dönüş (İl MEM)" if p["id"] == START_NODE_INDEX else "Okul",
            "Nokta": p.get("query", p["name"]),
            "Enlem": round(p["lat"], 5),
            "Boylam": round(p["lng"], 5),
        }
        for p in places
    ]
    st.dataframe(place_rows, use_container_width=True, hide_index=True)

if "aco_result" not in st.session_state or run_clicked:
    seed_val = 42 if use_seed else None
    optimizer = AntColonyTSP(
        distance_matrix=dist_matrix,
        num_ants=num_ants,
        num_iterations=num_iterations,
        alpha=alpha,
        beta=beta,
        evaporation_rate=evaporation,
        q=DEFAULT_Q,
        initial_pheromone=DEFAULT_INITIAL_PHEROMONE,
        start_node=START_NODE_INDEX,
        seed=seed_val,
    )
    st.session_state["aco_result"] = optimizer.run()

result = st.session_state["aco_result"]

col1, col2, col3 = st.columns(3)
col1.metric("En Kısa Toplam Mesafe", f"{result.best_distance:.3f} km")
col2.metric("Ziyaret Edilen Durak Sayısı", f"{len(places) - 1} Okul")
col3.metric("Başlangıç İterasyon En İyi", f"{result.global_best_history[0]:.3f} km")

map_col, chart_col = st.columns([1.25, 1.0])

with map_col:
    st.subheader("En Kısa Rota Haritası")
    route_map = build_route_map(places, result.best_tour)
    st_folium(route_map, width=None, height=460, returned_objects=[])

with chart_col:
    st.subheader("İterasyonlara Göre Mesafe Değişimi")
    fig = plot_convergence(result.iteration_best, result.global_best_history)
    st.pyplot(fig, use_container_width=True)

st.subheader("Adım Adım Rota Sıralaması")
step_rows = []
cumulative_km = 0.0
for idx in range(len(result.best_tour) - 1):
    u = result.best_tour[idx]
    v = result.best_tour[idx + 1]
    seg_km = float(dist_matrix[u][v])
    cumulative_km = round(cumulative_km + seg_km, 3)
    step_rows.append({
        "Adım": idx + 1,
        "Çıkış": places[u].get("query", places[u]["name"]),
        "Varış": places[v].get("query", places[v]["name"]),
        "Segment Mesafe (km)": round(seg_km, 3),
        "Kümülatif Mesafe (km)": cumulative_km,
    })

st.dataframe(step_rows, use_container_width=True, hide_index=True)