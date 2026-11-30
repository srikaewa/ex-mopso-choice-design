from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

from .core import Array, Scenario, ModelSpec, PriorSpec
from .objectives import probabilities, information_matrices


@dataclass
class FitResult:
    theta_hat: Array
    covariance: Array
    converged: bool
    iterations: int


def fit_mnl_counts(X: Array, counts: Array, n_respondents: int, start: Array,
                   max_iter: int = 40, tol: float = 1e-8) -> FitResult:
    theta = np.asarray(start, dtype=float).copy()
    p = len(theta)
    converged = False
    for it in range(1, max_iter+1):
        P = probabilities(X, theta)
        grad = np.einsum("sj,sjp->p", counts - n_respondents * P, X, optimize=True)
        info = n_respondents * information_matrices(X, theta, ridge=0.0)
        info_reg = info + 1e-8*np.eye(p)
        try:
            step = np.linalg.solve(info_reg, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(info_reg) @ grad
        # damp very large Newton updates
        max_abs = np.max(np.abs(step))
        if max_abs > 2.0:
            step *= 2.0/max_abs
        theta_new = theta + step
        if np.max(np.abs(step)) < tol:
            theta = theta_new; converged = True; break
        theta = theta_new
    P = probabilities(X, theta)
    info = n_respondents * information_matrices(X, theta, ridge=0.0) + 1e-8*np.eye(p)
    cov = np.linalg.pinv(info)
    return FitResult(theta, cov, converged, it)


def true_probabilities(X: Array, condition: str, prior: PriorSpec, seed: int) -> tuple[Array, Array]:
    mean = prior.mean
    if condition == "matched":
        return probabilities(X, mean), mean
    if condition == "shifted":
        direction = np.sin(np.arange(len(mean))+1.0)
        theta = 1.20*mean + 0.10*direction
        return probabilities(X, theta), theta
    if condition == "heterogeneous":
        draws = prior.sobol_draws(128, seed)
        # widen heterogeneity relative to design prior while preserving mean
        draws = mean[None,:] + 1.5*(draws-mean[None,:])
        P = probabilities(X, draws).mean(axis=0)
        return P, mean
    raise ValueError(condition)


def expected_log_loss(P_true: Array, P_hat: Array) -> float:
    return float(-np.mean(np.sum(P_true*np.log(np.clip(P_hat,1e-15,1.0)),axis=1)))


def simulate_fit(design: Array, scenario: Scenario, model: ModelSpec, prior: PriorSpec,
                 n_respondents: int, condition: str, seed: int, validation_X: Array) -> dict[str,float]:
    rng = np.random.default_rng(seed)
    X = model.design_matrix(design, scenario)
    P_true, target = true_probabilities(X, condition, prior, seed+17)
    counts = np.vstack([rng.multinomial(n_respondents, p) for p in P_true])
    fit = fit_mnl_counts(X, counts, n_respondents, start=np.zeros_like(prior.mean))
    error = fit.theta_hat-target
    se = np.sqrt(np.maximum(np.diag(fit.covariance),0))
    coverage = np.mean((target >= fit.theta_hat-1.96*se)&(target <= fit.theta_hat+1.96*se))
    Pval_true,_ = true_probabilities(validation_X, condition, prior, seed+31)
    Pval_hat = probabilities(validation_X, fit.theta_hat)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "mae": float(np.mean(np.abs(error))),
        "coverage": float(coverage),
        "log_loss": expected_log_loss(Pval_true,Pval_hat),
        "converged": float(fit.converged),
        "iterations": float(fit.iterations),
    }


def make_validation_matrix(scenario: Scenario, model: ModelSpec, seed: int, n_sets: int = 80) -> Array:
    rng = np.random.default_rng(seed)
    designs=[]
    # concatenate independent feasible sets into a long validation design
    base = scenario.random_design(rng)
    while sum(d.shape[0] for d in designs)<n_sets:
        designs.append(scenario.random_design(rng))
    D=np.concatenate(designs,axis=0)[:n_sets]
    # ModelSpec does not require exact scenario.n_sets; construct temporary matrix manually
    S,J,K=D.shape; p=model.n_parameters(scenario); X=np.zeros((S,J,p)); col=0
    if model.include_asc:
        for j in range(J):
            if j==model.reference_mode: continue
            X[:,j,col]=1; col+=1
    for k,L in enumerate(scenario.level_counts):
        levels=D[:,:,k]
        for q in range(L-1):
            X[:,:,col]=np.where(levels==q,1,np.where(levels==L-1,-1,0)); col+=1
    return X
