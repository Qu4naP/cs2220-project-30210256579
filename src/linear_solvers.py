import time
import numpy as np


class LinearSolverSuite:
    def gaussian_elimination(self, A, b):
        t0 = time.perf_counter()
        M = np.array(A, dtype=float, copy=True)
        rhs = np.array(b, dtype=float, copy=True)
        n = len(rhs)
        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(M[k:, k]))
            if abs(M[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]
                rhs[[k, pivot_row]] = rhs[[pivot_row, k]]
            for i in range(k + 1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] -= factor * M[k, k:]
                rhs[i] -= factor * rhs[k]
        x = self._back_substitution(M, rhs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = np.linalg.norm(A @ x - b, ord=2)
        return {"x": x, "iterations": 0, "residual": res, "time_ms": elapsed_ms, "history": []}
    def lu_factorization(self, A, b):
        t0 = time.perf_counter()
        n = A.shape[0]
        U = np.array(A, dtype=float, copy=True)
        L = np.eye(n, dtype=float)
        piv = np.arange(n)
        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(U[k:, k]))
            if abs(U[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                piv[[k, pivot_row]] = piv[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]
            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]
        y = self._forward_substitution(L, b[piv])
        x = self._back_substitution(U, y)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = np.linalg.norm(A @ x - b, ord=2)
        return {"x": x, "iterations": 0, "residual": res, "time_ms": elapsed_ms, "history": []}
    def jacobi(self, A, b, tol=1e-12, max_iter=2000):
        t0 = time.perf_counter()
        n = len(b)
        x = np.zeros(n, dtype=float)
        diag = np.diag(A)
        off_diag = A - np.diag(diag)
        history = []
        for it in range(1, max_iter + 1):
            x_new = (b - off_diag @ x) / diag
            res = np.linalg.norm(A @ x_new - b, ord=2)
            history.append(res)
            x = x_new
            if res < tol:
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "x": x,
            "iterations": len(history),
            "residual": history[-1],
            "time_ms": elapsed_ms,
            "history": history,
        }
    def gauss_seidel(self, A, b, tol=1e-12, max_iter=2000):
        return self.sor(A, b, omega=1.0, tol=tol, max_iter=max_iter)
    def sor(self, A, b, omega=1.15, tol=1e-12, max_iter=2000):
        t0 = time.perf_counter()
        n = len(b)
        x = np.zeros(n, dtype=float)
        history = []
        for it in range(1, max_iter + 1):
            for i in range(n):
                sigma = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i + 1:], x[i + 1:])
                x_gs = (b[i] - sigma) / A[i, i]
                x[i] = (1.0 - omega) * x[i] + omega * x_gs

            res = np.linalg.norm(A @ x - b, ord=2)
            history.append(res)
            if res < tol:
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "x": x,
            "iterations": len(history),
            "residual": history[-1],
            "time_ms": elapsed_ms,
            "history": history,
        }
    def network_diagnostics(self, A, P, d, q, exit_fractions):
        eigvals = np.linalg.eigvals(P.T)
        spectral_radius = float(np.max(np.abs(eigvals)))
        cond_2 = float(np.linalg.cond(A, 2))
        total_inflow = float(np.sum(d))
        total_exit = float(np.sum(exit_fractions * q))
        balance_err = abs(total_inflow - total_exit)
        return {
            "spectral_radius": spectral_radius,
            "cond_2": cond_2,
            "total_inflow": total_inflow,
            "total_exit": total_exit,
            "balance_error": balance_err,
        }
    @staticmethod
    def _forward_substitution(L, b):
        n = len(b)
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = b[i] - np.dot(L[i, :i], y[:i])
        return y
    @staticmethod
    def _back_substitution(U, y):
        n = len(y)
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
        return x
if __name__ == "__main__":
    from src.model import TrafficCorridorModel
    model = TrafficCorridorModel()
    solver = LinearSolverSuite()
    for size in [3, 5]:
        A, P, d, exit_frac = model.build_grid_network(grid_size=size)
        q_ref = np.linalg.solve(A, d)
        print(f"\n=== {size*size}-Intersection Network ===")
        methods = [
            ("Gaussian Elim", solver.gaussian_elimination(A, d)),
            ("LU Factor", solver.lu_factorization(A, d)),
            ("Jacobi", solver.jacobi(A, d)),
            ("Gauss-Seidel", solver.gauss_seidel(A, d)),
            ("SOR (w=1.15)", solver.sor(A, d, omega=1.15)),
        ]
        for name, res in methods:
            diff = np.max(np.abs(res["x"] - q_ref))
            print(
                f"{name:14s} | iters={res['iterations']:3d} "
                f"| res={res['residual']:.2e} | max_diff={diff:.2e} "
                f"| time={res['time_ms']:.3f} ms"
            )
        diag = solver.network_diagnostics(A, P, d, methods[0][1]["x"], exit_frac)
        print(
            f"Diagnostics: rho(P^T)={diag['spectral_radius']:.4f}, "
            f"cond_2={diag['cond_2']:.3f}, flow_balance_err={diag['balance_error']:.2e}"
        )