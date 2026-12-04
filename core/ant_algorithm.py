from dataclasses import dataclass
import numpy as np


@dataclass
class ACOResult:
    best_tour: list[int]       
    best_distance: float       
    iteration_best: list[float]
    global_best_history: list[float] 
    pheromone: np.ndarray      


class AntColonyTSP:
    """
    Sabit bir başlangıç düğümünden (ör. İl Milli Eğitim Müdürlüğü) çıkıp
    tüm noktaları tam birer kez ziyaret ederek başlangıca dönen en kısa
    rotayı bulan Karınca Kolonisi Algoritması (ACO).
    """

    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_ants: int = 20,
        num_iterations: int = 80,
        alpha: float = 1.0,
        beta: float = 3.0,
        evaporation_rate: float = 0.3,
        q: float = 100.0,
        initial_pheromone: float = 1.0,
        start_node: int = 0,
        seed: int | None = None,
    ) -> None:
        self.dist = np.array(distance_matrix, dtype=float)
        if self.dist.ndim != 2 or self.dist.shape[0] != self.dist.shape[1]:
            raise ValueError("Mesafe matrisi kare (N x N) olmalıdır.")

        self.num_nodes = self.dist.shape[0]
        self.num_ants = max(1, int(num_ants))
        self.num_iterations = max(1, int(num_iterations))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rho = float(np.clip(evaporation_rate, 0.01, 0.99))
        self.q = float(q)
        self.start_node = int(start_node)
        self.rng = np.random.default_rng(seed)

        with np.errstate(divide="ignore", invalid="ignore"):
            heuristic = np.where(self.dist > 0, 1.0 / self.dist, 0.0)
        np.fill_diagonal(heuristic, 0.0)
        self.heuristic = heuristic

        self.pheromone = np.full(
            (self.num_nodes, self.num_nodes),
            float(initial_pheromone),
            dtype=float,
        )
        np.fill_diagonal(self.pheromone, 0.0)

    def tour_distance(self, tour: list[int]) -> float:
        """Verilen kapalı turun toplam mesafesini (km) hesaplar."""
        total = 0.0
        for i in range(len(tour) - 1):
            total += float(self.dist[tour[i]][tour[i + 1]])
        return round(total, 3)

    def _select_next_node(self, current: int, unvisited: set[int]) -> int:
        """
        P_ij = (tau_ij^alpha * eta_ij^beta) / sum((tau_ik^alpha * eta_ik^beta))
        olasılık dağılımına göre sonraki noktayı seçer.
        """
        candidates = list(unvisited)
        tau_vals = np.array([self.pheromone[current][j] for j in candidates], dtype=float)
        eta_vals = np.array([self.heuristic[current][j] for j in candidates], dtype=float)

        weights = (np.maximum(tau_vals, 1e-12) ** self.alpha) * (
            np.maximum(eta_vals, 1e-12) ** self.beta
        )
        weight_sum = float(np.sum(weights))

        if weight_sum <= 0.0 or not np.isfinite(weight_sum):
       
            return int(self.rng.choice(candidates))

        probs = weights / weight_sum
        return int(self.rng.choice(candidates, p=probs))

    def _construct_ant_tour(self) -> list[int]:
        """Tek bir karıncanın start_node'dan başlayıp tüm düğümleri gezerek dönüş turunu üretir."""
        tour = [self.start_node]
        unvisited = set(range(self.num_nodes)) - {self.start_node}
        current = self.start_node

        while unvisited:
            next_node = self._select_next_node(current, unvisited)
            tour.append(next_node)
            unvisited.remove(next_node)
            current = next_node

        tour.append(self.start_node)
        return tour

    def _update_pheromones(self, ant_tours: list[tuple[list[int], float]]) -> None:
        """Feromon buharlaşmasını uygular ve karıncaların bıraktığı feromonları ekler."""
      
        self.pheromone *= 1.0 - self.rho

        for tour, dist_val in ant_tours:
            if dist_val <= 0.0 or not np.isfinite(dist_val):
                continue
            deposit = self.q / dist_val
            for i in range(len(tour) - 1):
                u, v = tour[i], tour[i + 1]
                self.pheromone[u][v] += deposit
                self.pheromone[v][u] += deposit * 0.5  

        np.clip(self.pheromone, 1e-6, 1e4, out=self.pheromone)
        np.fill_diagonal(self.pheromone, 0.0)

    def run(self) -> ACOResult:
        """Tüm iterasyonları çalıştırır ve en iyi rotayı döndürür."""
        best_tour: list[int] = []
        best_distance: float = float("inf")
        iteration_best: list[float] = []
        global_best_history: list[float] = []

        for _ in range(self.num_iterations):
            ant_tours: list[tuple[list[int], float]] = []
            iter_min_dist = float("inf")

            for _ in range(self.num_ants):
                tour = self._construct_ant_tour()
                dist_val = self.tour_distance(tour)
                ant_tours.append((tour, dist_val))

                if dist_val < iter_min_dist:
                    iter_min_dist = dist_val

                if dist_val < best_distance:
                    best_distance = dist_val
                    best_tour = tour.copy()

            self._update_pheromones(ant_tours)
            iteration_best.append(round(iter_min_dist, 3))
            global_best_history.append(round(best_distance, 3))

        return ACOResult(
            best_tour=best_tour,
            best_distance=round(best_distance, 3),
            iteration_best=iteration_best,
            global_best_history=global_best_history,
            pheromone=self.pheromone.copy(),
        )