import numpy as np
import pandas as pd


class InterpolatorSuite:

    @staticmethod
    def uniform_nodes(a, b, degree):
        return np.linspace(a, b, degree + 1, dtype=float)

    @staticmethod
    def chebyshev_nodes(a, b, degree):
        n = degree + 1
        k = np.arange(n)
        x_cheb = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * n))
        nodes = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        return np.sort(nodes)

    def lagrange_eval(self, x_nodes, y_nodes, x_eval):
        x_nodes = np.asarray(x_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        x_eval = np.asarray(x_eval, dtype=float)

        n = len(x_nodes)
        result = np.zeros_like(x_eval, dtype=float)

        for i in range(n):
            basis = np.ones_like(x_eval, dtype=float)
            for j in range(n):
                if j != i:
                    basis *= (x_eval - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            result += y_nodes[i] * basis

        return result

    def newton_divided_diff_coeffs(self, x_nodes, y_nodes):
        x_nodes = np.asarray(x_nodes, dtype=float)
        coeffs = np.array(y_nodes, dtype=float, copy=True)
        n = len(x_nodes)

        for j in range(1, n):
            coeffs[j:n] = (coeffs[j:n] - coeffs[j - 1 : n - 1]) / (
                x_nodes[j:n] - x_nodes[0 : n - j]
            )
        return coeffs

    def newton_eval(self, x_nodes, y_nodes, x_eval):
        x_nodes = np.asarray(x_nodes, dtype=float)
        x_eval = np.asarray(x_eval, dtype=float)
        coeffs = self.newton_divided_diff_coeffs(x_nodes, y_nodes)

        n = len(coeffs)
        result = np.full_like(x_eval, coeffs[-1], dtype=float)
        for k in range(n - 2, -1, -1):
            result = result * (x_eval - x_nodes[k]) + coeffs[k]
        return result

    def build_24h_dataset(self, model, num_points=241):
        t_grid = np.linspace(0.0, 24.0, num_points)
        q_vals = model.traffic_profile_24h(t_grid)
        return pd.DataFrame({"hour": t_grid, "volume_veh_per_h": q_vals})

    def evaluate_interpolation_suite(self, model, degrees=(6, 10, 14)):
        t_eval = np.linspace(0.0, 24.0, 481)
        q_true = model.traffic_profile_24h(t_eval)
        am_idx = int(np.argmin(np.abs(t_eval - 8.0)))
        pm_idx = int(np.argmin(np.abs(t_eval - 17.5)))

        rows = []
        curves = {"t_eval": t_eval, "q_true": q_true}

        for deg in degrees:
            for node_type in ("Uniform", "Chebyshev"):
                if node_type == "Uniform":
                    t_nodes = self.uniform_nodes(0.0, 24.0, deg)
                else:
                    t_nodes = self.chebyshev_nodes(0.0, 24.0, deg)
                q_nodes = model.traffic_profile_24h(t_nodes)

                q_lag = self.lagrange_eval(t_nodes, q_nodes, t_eval)
                q_newt = self.newton_eval(t_nodes, q_nodes, t_eval)
                err = np.abs(q_true - q_newt)

                curves[(node_type, deg)] = {
                    "t_nodes": t_nodes,
                    "q_nodes": q_nodes,
                    "q_interp": q_newt,
                }

                rows.append(
                    {
                        "degree": deg,
                        "node_type": node_type,
                        "max_error": float(np.max(err)),
                        "rms_error": float(np.sqrt(np.mean(err ** 2))),
                        "am_peak_error": float(err[am_idx]),
                        "pm_peak_error": float(err[pm_idx]),
                        "min_predicted_volume": float(np.min(q_newt)),
                        "has_negative_prediction": bool(np.min(q_newt) < 0.0),
                        "lagrange_vs_newton_diff": float(np.max(np.abs(q_lag - q_newt))),
                    }
                )

        return pd.DataFrame(rows), curves


if __name__ == "__main__":
    from src.model import TrafficCorridorModel

    model = TrafficCorridorModel()
    interp = InterpolatorSuite()
    summary_df, _ = interp.evaluate_interpolation_suite(model)
    print(summary_df.to_string(index=False))