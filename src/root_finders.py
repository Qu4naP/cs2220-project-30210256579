import numpy as np


class RootFinderSuite:

    def bisection(self, f, a, b, tol=1e-12, max_iter=200):
        fa, fb = f(a), f(b)
        if fa * fb > 0:
            raise ValueError("Function must have opposite signs at bracket endpoints.")

        history = []
        mid = a
        for _ in range(1, max_iter + 1):
            mid = 0.5 * (a + b)
            fm = f(mid)
            history.append(mid)

            if abs(fm) < tol or 0.5 * (b - a) < tol:
                break
            if fa * fm < 0:
                b, fb = mid, fm
            else:
                a, fa = mid, fm

        return {
            "root": mid,
            "residual": abs(f(mid)),
            "iterations": len(history),
            "history": history,
        }

    def secant(self, f, x0, x1, tol=1e-12, max_iter=200, bounds=None):
        history = [x0, x1]
        f0, f1 = f(x0), f(x1)

        for _ in range(1, max_iter + 1):
            denom = f1 - f0
            if abs(denom) < 1e-15:
                break
            x2 = x1 - f1 * (x1 - x0) / denom
            if bounds is not None:
                x2 = float(np.clip(x2, bounds[0], bounds[1]))

            history.append(x2)
            f2 = f(x2)
            if abs(f2) < tol or abs(x2 - x1) < tol:
                x1, f1 = x2, f2
                break
            x0, f0 = x1, f1
            x1, f1 = x2, f2

        return {
            "root": x1,
            "residual": abs(f1),
            "iterations": len(history) - 2,
            "history": history,
        }

    def newton_raphson(self, f, df, x0, tol=1e-12, max_iter=200, bounds=None):
        x = float(x0)
        history = [x]

        for _ in range(1, max_iter + 1):
            fx = f(x)
            dfx = df(x)
            if abs(dfx) < 1e-15:
                break
            x_new = x - fx / dfx
            if bounds is not None:
                x_new = float(np.clip(x_new, bounds[0], bounds[1]))

            history.append(x_new)
            if abs(f(x_new)) < tol or abs(x_new - x) < tol:
                x = x_new
                break
            x = x_new

        return {
            "root": x,
            "residual": abs(f(x)),
            "iterations": len(history) - 1,
            "history": history,
        }

    @staticmethod
    def empirical_convergence_order(history, root):
        errs = [abs(x - root) for x in history if abs(x - root) > 1e-14]
        if len(errs) < 3:
            return np.nan
        e_prev, e_curr, e_next = errs[-3], errs[-2], errs[-1]
        if e_prev <= 0 or e_curr <= 0 or e_next <= 0 or abs(e_curr - e_prev) < 1e-15:
            return np.nan
        return float(np.log(e_next / e_curr) / np.log(e_curr / e_prev))

    def solve_bpr_threshold(self, model, t_budget):
        f = lambda v: model.bpr_time_route1(v) - t_budget
        df = lambda v: model.dbpr1_dv(v)
        return {
            "Bisection": self.bisection(f, 0.0, 6000.0),
            "Secant": self.secant(f, 1800.0, 3200.0, bounds=(0.0, 8000.0)),
            "Newton-Raphson": self.newton_raphson(f, df, 2400.0, bounds=(0.0, 8000.0)),
        }

    def solve_wardrop_equilibrium(self, model, Q_tot):
        g = lambda v1: model.bpr_time_route1(v1) - model.bpr_time_route2(Q_tot - v1)
        dg = lambda v1: (
            model.dbpr1_dv(v1)
            + model.t02
            * model.alpha2
            * model.beta2
            * (((Q_tot - v1) / model.C2) ** (model.beta2 - 1.0))
            / model.C2
        )
        if g(Q_tot) <= 0.0:
            corner = {
                "root": float(Q_tot),
                "residual": abs(g(Q_tot)),
                "iterations": 0,
                "history": [float(Q_tot)],
                "regime": "Single-route (Route 1 only)",
            }
            return {"Bisection": corner, "Secant": corner, "Newton-Raphson": corner}
        x0 = 0.6 * Q_tot
        x1 = 0.65 * Q_tot
        results = {
            "Bisection": self.bisection(g, 0.0, Q_tot),
            "Secant": self.secant(g, x0, x1, bounds=(0.0, Q_tot)),
            "Newton-Raphson": self.newton_raphson(g, dg, x0, bounds=(0.0, Q_tot)),
        }
        for res in results.values():
            res["regime"] = "Two-route interior equilibrium"
        return results

if __name__ == "__main__":
    from src.model import TrafficCorridorModel
    model = TrafficCorridorModel()
    rf = RootFinderSuite()
    print("=== (a) BPR Travel-Time Threshold Volumes (Route 1) ===")
    for tb in model.t_budget_list:
        out = rf.solve_bpr_threshold(model, tb)
        nr = out["Newton-Raphson"]
        print(
            f"t_budget={tb:4.1f} min | v*={nr['root']:8.2f} veh/h "
            f"| Bi={out['Bisection']['iterations']:2d} it, "
            f"Sec={out['Secant']['iterations']:2d} it, "
            f"NR={nr['iterations']:2d} it | res={nr['residual']:.2e}"
        )
    print("\n=== (b) Wardrop Equilibrium Route Split ===")
    for Q in model.Q_tot_list:
        out = rf.solve_wardrop_equilibrium(model, Q)
        nr = out["Newton-Raphson"]
        v1 = nr["root"]
        v2 = Q - v1
        t1 = model.bpr_time_route1(v1)
        t2 = model.bpr_time_route2(v2)
        print(
            f"Q={Q:6.0f} | v1*={v1:7.2f}, v2*={v2:7.2f} | "
            f"t1={t1:5.2f}, t2={t2:5.2f} min | |t1-t2|={abs(t1 - t2):.2e} | {nr['regime']}"
        )