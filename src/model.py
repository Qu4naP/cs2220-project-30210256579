import numpy as np


class TrafficCorridorModel:
    """Stores assigned PRJ-12 parameters and physical traffic functions."""

    def __init__(self):
        #BPR parameters: Route 1 (Highway) and Route 2 (Arterial bypass)
        self.t01 = 14.0
        self.C1 = 2400.0
        self.alpha1 = 0.15
        self.beta1 = 4.0
        self.t02 = 18.5
        self.C2 = 1600.0
        self.alpha2 = 0.25
        self.beta2 = 3.5
        # Assigned demand sweep and travel-time budgets
        self.Q_tot_list = [1800.0, 2600.0, 3400.0, 4200.0, 5000.0]
        self.t_budget_list = [16.0, 20.0, 25.0, 35.0]
        #Greenshields parameters for LWR shockwave speed (q_max = 80 * 120 / 4 = 2400 veh/h)
        self.v_free = 80.0   # km/h
        self.k_jam = 120.0   # veh/km
    #1. BPR travel-time functions (Workstreams B & D)
    def bpr_time_route1(self, v):
        return self.t01 * (1.0 + self.alpha1 * (v / self.C1) ** self.beta1)
    def bpr_time_route2(self, v):
        return self.t02 * (1.0 + self.alpha2 * (v / self.C2) ** self.beta2)
    def dbpr1_dv(self, v):
        """Analytical derivative dt_1/dv for finite-difference verification."""
        return (
            self.t01
            * self.alpha1
            * self.beta1
            * ((v / self.C1) ** (self.beta1 - 1.0))
            / self.C1
        )
    def d2bpr1_dv2(self, v):
        """Second derivative d^2(t_1)/dv^2 for Taylor approximation."""
        return (
            self.t01
            * self.alpha1
            * self.beta1
            * (self.beta1 - 1.0)
            * ((v / self.C1) ** (self.beta1 - 2.0))
            / (self.C1 ** 2)
        )
    #2. Square intersection grid network (Workstream A)
    def build_grid_network(self, grid_size=3, recirc_factor=0.65, seed=42):
        """Build turning-fraction matrix P (N x N, N = grid_size^2) and inflow vector d.
        P[j, i] is the fraction of flow leaving intersection j toward intersection i."""
        n = grid_size * grid_size
        P = np.zeros((n, n), dtype=float)
        for r in range(grid_size):
            for c in range(grid_size):
                idx = r * grid_size + c
                neighbors = []
                if c + 1 < grid_size:
                    neighbors.append(r * grid_size + (c + 1))  # east
                if c - 1 >= 0:
                    neighbors.append(r * grid_size + (c - 1))  # west
                if r + 1 < grid_size:
                    neighbors.append((r + 1) * grid_size + c)  # south
                if r - 1 >= 0:
                    neighbors.append((r - 1) * grid_size + c)  # north
                # Boundary nodes have higher exit fractions than interior nodes
                if len(neighbors) == 4:
                    stay_prob = recirc_factor
                elif len(neighbors) == 3:
                    stay_prob = recirc_factor * 0.78
                else:
                    stay_prob = recirc_factor * 0.55
                weights = np.linspace(1.2, 0.8, len(neighbors))
                weights = weights / np.sum(weights)
                for nb, w in zip(neighbors, weights):
                    P[idx, nb] = stay_prob * w
        rng = np.random.default_rng(seed)
        d = rng.uniform(600.0, 1400.0, size=n)
        d = np.round(d, 1)
        A = np.eye(n) - P.T
        exit_fractions = 1.0 - np.sum(P, axis=1)
        return A, P, d, exit_fractions
    #3. 24-hour bi-modal traffic profile (Workstreams C & D)
    def traffic_profile_24h(self, t):
        """Synthetic 24-hour traffic volume q(t) with AM (8:00) and PM (17:30) peaks."""
        t = np.asarray(t, dtype=float)
        base = 420.0 + 180.0 * np.sin(np.pi * (t - 6.0) / 18.0) ** 2
        am_peak = 1650.0 * np.exp(-0.5 * ((t - 8.0) / 1.45) ** 2)
        pm_peak = 1850.0 * np.exp(-0.5 * ((t - 17.5) / 1.75) ** 2)
        return base + am_peak + pm_peak
    #4. Greenshields flow-density relation (Workstream D)
    def greenshields_flow(self, k):
        return self.v_free * k * (1.0 - k / self.k_jam)
    def greenshields_shockwave_exact(self, k):
        """Analytical LWR shockwave speed w = dq/dk."""
        return self.v_free * (1.0 - 2.0 * k / self.k_jam)
if __name__ == "__main__":
    model = TrafficCorridorModel()
    A, P, d, exit_frac = model.build_grid_network(grid_size=3)
    print("9-intersection matrix shape:", A.shape)
    print("Total inflow sum(d) [veh/h]:", np.sum(d))
    print("Route 1 travel time at v = C1 [min]:", model.bpr_time_route1(model.C1))