import os
import folium
import matplotlib.pyplot as plt


def plot_convergence(
    iteration_best: list[float],
    global_best_history: list[float],
    save_path: str = os.path.join("figure", "convergence.png"),
) -> plt.Figure:
    """İterasyonlara göre en kısa mesafe (yakınsama) grafiğini oluşturur ve kaydeder."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    iterations = list(range(1, len(global_best_history) + 1))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(iterations, iteration_best, marker="o", markersize=3, linewidth=1.2, alpha=0.65, label="İterasyon En İyi (km)")
    ax.plot(iterations, global_best_history, linewidth=2.2, label="Genel En Kısa Mesafe (km)")
    ax.set_title("ACO Yakınsama Grafiği (Sinop 15 Okul Rotası)")
    ax.set_xlabel("İterasyon")
    ax.set_ylabel("Toplam Sürüş Mesafesi (km)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    return fig


def build_route_map(places: list[dict], tour: list[int]) -> folium.Map:
    """En kısa rotayı gerçek koordinatlar üzerinde Folium haritasına çizer."""
    if not places or not tour:
        return folium.Map(location=[42.0231, 35.1531], zoom_start=9)

    start_place = places[tour[0]]
    route_map = folium.Map(
        location=[start_place["lat"], start_place["lng"]],
        zoom_start=9,
        tiles="OpenStreetMap",
    )

    route_coords: list[tuple[float, float]] = []
    for step_idx, node_idx in enumerate(tour):
        p = places[node_idx]
        lat, lon = p["lat"], p["lng"]
        route_coords.append((lat, lon))

        is_start_or_end = step_idx == 0 or step_idx == len(tour) - 1
        label = (
            f"{'Başlangıç/Dönüş' if step_idx == 0 else 'Dönüş (Bitiş)'} - {p.get('query', p['name'])}"
            if is_start_or_end
            else f"{step_idx}. Durak: {p.get('query', p['name'])}"
        )
        color = "red" if is_start_or_end else "blue"

        folium.Marker(
            location=[lat, lon],
            popup=label,
            tooltip=label,
            icon=folium.Icon(color=color, icon="info-sign"),
        ).add_to(route_map)

    folium.PolyLine(
        locations=route_coords,
        color="crimson",
        weight=4,
        opacity=0.85,
        tooltip="En Kısa Rota",
    ).add_to(route_map)

    return route_map