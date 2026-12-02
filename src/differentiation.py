import numpy as np
import pandas as pd


class DifferentiationAnalyzer:

    @staticmethod
    def forward_diff(f, x, h):
        return (f(x + h) - f(x)) / h

    @staticmethod
    def central_diff(f, x, h):
        return (f(x + h) - f(x - h)) / (2.0 * h)

    def traffic_arrival_rate(self, model, t_grid, h=1e-3):
        dq_fwd = self.forward_diff(model.traffic_profile_24h, t_grid, h)
        dq_cen = self.central_diff(model.traffic_profile_24h, t_grid, h)
        return pd.DataFrame(
            {
                "hour": t_grid,
                "volume_veh_per_h": model.traffic_profile_24h(t_grid),
                "dq_dt_forward": dq_fwd,
                "dq_dt_central": dq_cen,
            }
        )

    def lwr_shockwave_speed(self, model, k_grid, h=1e-4):
        w_fwd = self.forward_diff(model.greenshields_flow, k_grid, h)
        w_cen = self.central_diff(model.greenshields_flow, k_grid, h)
        w_exact = model.greenshields_shockwave_exact(k_grid)
        return pd.DataFrame(
            {
                "density_veh_per_km": k_grid,
                "flow_veh_per_h": model.greenshields_flow(k_grid),
                "w_exact_kmh": w_exact,
                "w_forward_kmh": w_fwd,
                "w_central_kmh": w_cen,
                "err_forward": np.abs(w_fwd - w_exact),
                "err_central": np.abs(w_cen - w_exact),
            }
        )

    def bpr_h_sweep(self, model, v0=None, num_steps=45):
        if v0 is None:
            v0 = model.C1
        h_vals = np.logspace(-11, -1, num_steps)
        exact = model.dbpr1_dv(v0)

        err_fwd = np.abs(self.forward_diff(model.bpr_time_route1, v0, h_vals) - exact)
        err_cen = np.abs(self.central_diff(model.bpr_time_route1, v0, h_vals) - exact)

        return pd.DataFrame(
            {
                "h": h_vals,
                "exact_dt1_dv": exact,
                "err_forward": err_fwd,
                "err_central": err_cen,
            }
        )

    def taylor_bpr_comparison(self, model, v_grid=None):
        if v_grid is None:
            v_grid = np.linspace(1200.0, 3600.0, 241)

        v0 = model.C1
        t0 = model.bpr_time_route1(v0)
        dt0 = model.dbpr1_dv(v0)
        d2t0 = model.d2bpr1_dv2(v0)

        dv = v_grid - v0
        t_exact = model.bpr_time_route1(v_grid)
        t_taylor1 = t0 + dt0 * dv
        t_taylor2 = t_taylor1 + 0.5 * d2t0 * (dv ** 2)

        return pd.DataFrame(
            {
                "volume_veh_per_h": v_grid,
                "t_exact_min": t_exact,
                "t_taylor1_min": t_taylor1,
                "t_taylor2_min": t_taylor2,
                "err_taylor1_min": np.abs(t_exact - t_taylor1),
                "err_taylor2_min": np.abs(t_exact - t_taylor2),
            }
        )


if __name__ == "__main__":
    from src.model import TrafficCorridorModel

    model = TrafficCorridorModel()
    diff = DifferentiationAnalyzer()

    sweep = diff.bpr_h_sweep(model)
    best_fwd = sweep.loc[sweep["err_forward"].idxmin()]
    best_cen = sweep.loc[sweep["err_central"].idxmin()]
    print("=== BPR Marginal-Delay h-Sweep (at v = C1 = 2400 veh/h) ===")
    print(f"Exact dt_1/dv = {best_cen['exact_dt1_dv']:.6e} min/(veh/h)")
    print(f"Best Forward : h*={best_fwd['h']:.2e}, min_err={best_fwd['err_forward']:.2e}")
    print(f"Best Central : h*={best_cen['h']:.2e}, min_err={best_cen['err_central']:.2e}")

    k_test = np.linspace(10.0, 110.0, 6)
    lwr = diff.lwr_shockwave_speed(model, k_test)
    print("\n=== LWR Shockwave Speed Check ===")
    print(lwr[["density_veh_per_km", "w_exact_kmh", "err_forward", "err_central"]].to_string(index=False))  