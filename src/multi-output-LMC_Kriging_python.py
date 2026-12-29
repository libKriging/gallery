# %% [markdown]
# # Python · Kriging — linear model of coregionalization (LMC) for two outputs
#
# **Idea.** Two correlated outputs, mixtures of a smooth and of a rough process, modelled
# jointly by a linear model of coregionalization: libKriging has no LMC class, but the model
# with as many latent processes as outputs is exactly one `Kriging` per latent process.
#
# **Reference.** A dense cokriging written in numpy (2n × 2n covariance matrix), the mixing
# matrix used to build the data, and one independent `Kriging` per output.
#
# **Tags.** class: Kriging · kernel: matern5_2 · objective: LL ·
# topic: multi-output, coregionalization, cokriging
#
# ## The model
#
# The $q$ outputs are linear mixtures of $q$ **independent** Gaussian processes, each with its own
# ranges $\theta_k$ and variance $\sigma_k^2$:
#
# $$Y(x) = A\,Z(x), \qquad
# \mathrm{Cov}\big(Y(x), Y(x')\big) = \sum_{k=1}^{q} B_k\, r(x, x'; \theta_k), \qquad
# B_k = \sigma_k^2\, a_k a_k^\top$$
#
# with $a_k$ the $k$-th column of $A$. With a single range for all $k$ this is the *intrinsic*
# model (ICM), whose cokriging mean is the kriging mean of each output alone. Distinct ranges are
# what makes the LMC useful.
#
# **Why `Kriging` is enough.** When every output is observed at the same $n$ points without noise,
# and $A$ is invertible with inverse $W$, the observed $Y$ (n × q) gives the latent
# observations $Z = Y W^\top$, and the likelihood splits:
#
# $$\log L(Y) = \sum_{k=1}^{q} \log L_k(Z_{\cdot k}; \theta_k, \sigma_k^2, \beta_k) + n \log |\det W|$$
#
# Fitting costs $O(q n^3)$ per evaluation instead of $O(q^3 n^3)$. This does **not** cover the general LMC:
# fewer or more latent processes than outputs, noise, or outputs observed at different points
# need the dense matrix (last section).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pylibkriging as lk
from scipy.optimize import minimize

import gallery
from gallery import TESTS, design, metrics, compat

suite = gallery.Suite("multi-output-LMC_Kriging_python")
print("pylibkriging", compat.version())

KERNEL = "matern5_2"

# %% [markdown]
# ## Data: two outputs, two scales
#
# A smooth and a rough function are mixed by a known matrix $A$. Both outputs contain both scales,
# in different proportions, so neither has a single correlation range.

# %%
A_true = np.array([[1.0, 0.5],
                   [0.6, -0.8]])


def latent_true(X):
    x = X[:, 0]
    return np.column_stack([np.sin(2 * np.pi * x), np.sin(16 * x ** 1.3 + 1) * (0.6 + 0.4 * x)])


def outputs(X):
    return latent_true(X) @ A_true.T


n = 14
X = design.lhs(n, 1, seed=3)
Y = outputs(X)
u = np.linspace(0, 1, 401)[:, None]
Yu = outputs(u)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for k, lab in enumerate(["smooth", "rough"]):
    axes[0].plot(u, latent_true(u)[:, k], f"C{k + 2}", label=f"$z_{k + 1}$ ({lab})")
for j in range(2):
    axes[1].plot(u, Yu[:, j], f"C{j}", label=f"$y_{j + 1}$")
    axes[1].plot(X, Y[:, j], f"C{j}o")
axes[0].set_title("latent functions (never observed)")
axes[1].set_title(f"outputs, observed at {n} points")
for ax in axes:
    ax.set_xlabel("x")
    ax.legend()

# %% [markdown]
# ## Fitting the LMC with `Kriging`
#
# The scale of each latent process is carried by $\sigma_k^2$, so a row of $W$ is only a direction:
# $w_k = (\cos\alpha_k, \sin\alpha_k)$ for two outputs (standardized first). Let
# $f(\alpha)$ be the log-likelihood of `Kriging` fitted on the projection $Y w(\alpha)$. The profile
# log-likelihood of the LMC is
#
# $$\ell(\alpha_1, \alpha_2) = f(\alpha_1) + f(\alpha_2) + n \log|\sin(\alpha_2 - \alpha_1)|$$
#
# so a **one-dimensional** scan of $f$ gives the whole surface; its best point starts a local search.
# The class below holds the two latent models and mixes their predictions.

# %%
def direction(alpha):
    return np.array([np.cos(alpha), np.sin(alpha)])


class LMC2:
    """LMC with 2 outputs and 2 latent processes, on a common noise-free design."""

    def __init__(self, Y, X, kernel=KERNEL, n_scan=120):
        self.mean, self.scale = Y.mean(axis=0), Y.std(axis=0)
        self.X, self.Y, self.kernel = X, Y, kernel
        Ys = (Y - self.mean) / self.scale
        n = len(Ys)

        def fit(alpha):
            return lk.Kriging(Ys @ direction(alpha), X, kernel)

        # scan of f on [0, pi): w and -w are the same latent process
        self.grid = np.arange(n_scan) * np.pi / n_scan
        self.f = np.array([fit(a).logLikelihood() for a in self.grid])
        with np.errstate(divide="ignore"):
            logdet = np.log(np.abs(np.sin(self.grid[:, None] - self.grid[None, :])))
        self.surface = self.f[:, None] + self.f[None, :] + n * logdet
        start = self.grid[list(np.unravel_index(np.argmax(self.surface), self.surface.shape))]

        def minus_ll(a):
            det = abs(np.sin(a[1] - a[0]))
            return np.inf if det < 1e-10 else -(sum(fit(ak).logLikelihood() for ak in a) + n * np.log(det))

        step = np.pi / n_scan / 2
        simplex = start + step * np.array([[0, 0], [1, 0], [0, 1]])
        best = minimize(minus_ll, start, method="Nelder-Mead",
                        options={"initial_simplex": simplex, "xatol": 1e-5, "fatol": 1e-5, "maxfev": 200})
        # rough process last: sorts the two (exchangeable) latent processes by decreasing range
        models = sorted(((fit(a), a) for a in best.x), key=lambda m: -np.mean(m[0].theta()))
        self.latent = [m for m, _ in models]
        self.alpha = np.array([a for _, a in models])
        W = np.array([direction(a) for a in self.alpha])
        self.A = self.scale[:, None] * np.linalg.inv(W)              # original units of Y
        # Jacobian of Y -> Z, original units
        self.logdet = n * (np.log(abs(np.linalg.det(W))) - np.log(self.scale).sum())

    def theta(self):
        return np.array([np.ravel(k.theta()) for k in self.latent])

    def sigma2(self):
        return np.array([float(k.sigma2()) for k in self.latent])

    def B(self):
        """Coregionalization matrices (B_1, B_2)."""
        return [s2 * np.outer(a, a) for s2, a in zip(self.sigma2(), self.A.T)]

    def logLikelihood(self):
        return sum(k.logLikelihood() for k in self.latent) + self.logdet

    def predict(self, Xn):
        """Mean (m x 2) and covariance between outputs at each point (m x 2 x 2)."""
        p = [k.predict(Xn, return_stdev=True) for k in self.latent]
        m = np.column_stack([np.ravel(pk[0]) for pk in p])
        v = np.column_stack([np.ravel(pk[1]) for pk in p]) ** 2
        return self.mean + m @ self.A.T, np.einsum("ik,mk,jk->mij", self.A, v, self.A)

    def simulate(self, nsim, seed, Xn):
        """Joint conditional paths, m x 2 x nsim."""
        z = np.stack([np.asarray(k.simulate(nsim, seed + i, Xn)) for i, k in enumerate(self.latent)])
        return self.mean[None, :, None] + np.einsum("jk,kms->mjs", self.A, z)


def stdev(cov):
    return np.sqrt(np.maximum(np.einsum("mjj->mj", cov), 0))


lmc = LMC2(Y, X)


def columns_as_directions(A):
    """Mixing columns, identifiable up to scale and sign only: unit norm, first entry > 0."""
    return A / np.linalg.norm(A, axis=0) * np.sign(A[0])


print("theta      ", lmc.theta().ravel())
print("log-likelihood", lmc.logLikelihood())
for k, B in enumerate(lmc.B()):
    print(f"B_{k + 1} =\n{B.round(3)}")
pd.DataFrame(np.hstack([columns_as_directions(A_true), columns_as_directions(lmc.A)]).round(4),
             index=["y1", "y2"], columns=["a1 true", "a2 true", "a1 fitted", "a2 fitted"])

# %% [markdown]
# The two directions are not equally identifiable. The projection that removes the rough part is a
# sharp peak of $f$: it sets $w_1$, hence $a_2$ (orthogonal to $w_1$), recovered accurately. The other
# projection only has to be rough, and it stays so with some of the smooth part left in it: the
# likelihood is flat in $\alpha_2$, and $a_1$ is only roughly estimated. $A$ and the $B_k$ of
# an LMC must be interpreted with that in mind, even when the predictions are good.
#
# The surface is symmetric (the latent processes can be exchanged) and falls to $-\infty$ on its diagonal,
# where $W$ is singular.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(np.degrees(lmc.grid), lmc.f)
for k, a in enumerate(lmc.alpha):
    axes[0].axvline(np.degrees(a % np.pi), color=f"C{k + 2}", ls="--", label=rf"$\hat\alpha_{k + 1}$")
axes[0].set(xlabel=r"$\alpha$ (degrees)", ylabel=r"$f(\alpha)$", title=r"Kriging log-likelihood of $Y\,w(\alpha)$")
axes[0].legend()
g = np.degrees(lmc.grid)
top = lmc.surface.max()
im = axes[1].pcolormesh(g, g, np.maximum(lmc.surface, top - 40).T, shading="nearest")
a1, a2 = np.degrees(lmc.alpha % np.pi)
axes[1].plot([a1, a2], [a2, a1], "r*", ms=12)
axes[1].set(xlabel=r"$\alpha_1$", ylabel=r"$\alpha_2$", title=r"LMC log-likelihood $\ell(\alpha_1,\alpha_2)$ (cut at max $-$ 40)")
fig.colorbar(im, ax=axes[1])

err = np.abs(columns_as_directions(lmc.A) - columns_as_directions(A_true)).max(axis=0)
suite.metric("1D mixture", "LMC", error_a1=err[0], error_a2=err[1], ll=lmc.logLikelihood(),
             theta_smooth=lmc.theta()[0, 0], theta_rough=lmc.theta()[1, 0])
suite.check_less("1D: error on the direction a2 (rough process)", err[1], 0.02)
suite.check_less("1D: error on the direction a1 (smooth process, weakly identified)", err[0], 0.3, severity="warn")
suite.check_greater("1D: LL(local search) - LL(best of the scan)",
                    lmc.logLikelihood() - (lmc.surface.max() - n * np.log(lmc.scale).sum()), -1e-6)

# %% [markdown]
# ## Prediction, against one `Kriging` per output
#
# Independent models describe a mixture of two scales with one range; the LMC predicts each scale with
# its own. That does not guarantee a better mean: on this design both are accurate, and
# the comparison over several designs comes [below](#Is-it-worth-it?-Several-functions-and-designs).

# %%
def independent(Y, X, Xn):
    p = [lk.Kriging(Y[:, j], X, KERNEL).predict(Xn, return_stdev=True) for j in range(Y.shape[1])]
    return (np.column_stack([np.ravel(pj[0]) for pj in p]), np.column_stack([np.ravel(pj[1]) for pj in p]))


M, C = lmc.predict(u)
S = stdev(C)
Mi, Si = independent(Y, X, u)
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey="row")
for col, (name, m, s) in enumerate([("independent Kriging", Mi, Si), ("LMC", M, S)]):
    for j in range(2):
        ax = axes[j, col]
        ax.plot(u, Yu[:, j], "k--", lw=1, label="truth")
        ax.plot(u, m[:, j], f"C{j}", label="mean")
        ax.fill_between(u[:, 0], m[:, j] - 2 * s[:, j], m[:, j] + 2 * s[:, j], color=f"C{j}", alpha=0.2)
        ax.plot(X, Y[:, j], "k.")
        ax.set_title(f"{name}, $y_{j + 1}$")
        res = metrics.all_metrics(Yu[:, j], m[:, j], s[:, j])
        suite.metric(f"1D mixture, y{j + 1}", name, **res)
axes[0, 0].legend()
fig.tight_layout()
for j in range(2):
    suite.check_greater(f"1D, y{j + 1}: Q2(LMC)", metrics.q2(Yu[:, j], M[:, j]), 0.9)
Mx, Cx = lmc.predict(X)
suite.check_close("LMC interpolates both outputs", Mx, Y, rtol=0, atol=1e-6)

# %% [markdown]
# ## Validation: the dense cokriging
#
# The same model without the decoupling trick, in plain numpy: the $2n \times 2n$ covariance matrix
# $\sum_k B_k \otimes R_{\theta_k}$, one unknown mean per output (universal cokriging). At the same
# hyperparameters, the log-likelihood, the means and the covariances between outputs must be the same.
# The function also accepts outputs observed at different points, used in the last section.

# %%
def corr(X1, X2, theta):
    """matern5_2 correlation, product over the inputs."""
    h = np.sqrt(5) * np.abs(X1[:, None, :] - X2[None, :, :]) / theta
    return np.prod((1 + h + h ** 2 / 3) * np.exp(-h), axis=2)


def cokriging(Xs, ys, Xn, B, theta):
    """Universal cokriging: output j observed at Xs[j] (values ys[j]).

    Returns the mean (m x q), the covariance between outputs at each point (m x q x q), and the
    log-likelihood."""
    q = len(Xs)

    def cov(P1, P2):
        return np.block([[sum(b[i, j] * corr(P1[i], P2[j], t) for b, t in zip(B, theta)) for j in range(q)]
                         for i in range(q)])

    F = np.repeat(np.eye(q), [len(x) for x in Xs], axis=0)
    y = np.concatenate(ys)
    L = np.linalg.cholesky(cov(Xs, Xs))
    Fs, yst = np.linalg.solve(L, F), np.linalg.solve(L, y)
    G = np.linalg.inv(Fs.T @ Fs)
    beta = G @ Fs.T @ yst
    r = yst - Fs @ beta
    ll = -0.5 * (len(y) * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + r @ r)
    mean, C = np.empty((len(Xn), q)), np.empty((len(Xn), q, q))
    ks = np.linalg.solve(L, cov(Xs, [Xn] * q))                       # N x (q m)
    for i in range(len(Xn)):
        c = ks[:, i::len(Xn)]                                        # N x q, all outputs at point i
        e = np.eye(q) - Fs.T @ c
        mean[i] = beta + c.T @ r
        C[i] = sum(B) - c.T @ c + e.T @ G @ e
    return mean, C, ll


Md, Cd, lld = cokriging([X, X], [Y[:, 0], Y[:, 1]], u, lmc.B(), lmc.theta())
with compat.chol_jitter(0):   # exact comparison: refit at the same ranges without the jitter of the fit
    Z = (Y - lmc.mean) / lmc.scale @ np.array([direction(a) for a in lmc.alpha]).T
    ll0 = lmc.logdet + sum(
        lk.Kriging(Z[:, k], X, KERNEL, optim="none",
                   parameters={"theta": t.reshape(1, -1), "is_theta_estim": False}).logLikelihood()
        for k, t in enumerate(lmc.theta()))
suite.check_close("LMC == dense cokriging: log-likelihood", ll0, lld, rtol=1e-6)
suite.check_close("LMC == dense cokriging: mean", M, Md, rtol=0, atol=1e-6)
suite.check_close("LMC == dense cokriging: covariance between outputs", C, Cd, rtol=0, atol=1e-6)

# %% [markdown]
# ## Why distinct ranges matter: autokrigeability
#
# With the *same* range for both latent processes (ICM), the cokriging mean of an output is its
# own kriging mean: on a common design, the other output brings nothing to the mean. The fitted LMC
# departs from it.

# %%
theta0 = lmc.theta().mean(axis=0)
Micm, _, _ = cokriging([X, X], [Y[:, 0], Y[:, 1]], u, lmc.B(), [theta0, theta0])
Mk = np.column_stack([
    np.ravel(lk.Kriging(Y[:, j], X, KERNEL, optim="none",
                        parameters={"theta": theta0.reshape(1, -1), "is_theta_estim": False}).predict(u)[0])
    for j in range(2)])
suite.check_close("same range (ICM): cokriging mean == Kriging mean of each output", Micm, Mk, rtol=0, atol=1e-6)

# %% [markdown]
# ## Joint predictions
#
# The covariance between outputs is what independent models miss even when their means are good. Under the
# LMC the predicted correlation between $y_1$ and $y_2$ changes with $x$, slightly here (under the
# ICM it would be constant). The conditional paths follow it. As the rough latent process dominates the prediction
# error, the errors on the two outputs are strongly anti-correlated here.

# %%
interior = np.min(np.abs(u - X.T), axis=1) > 0.01      # away from the data: variances not ~ 0
rho = C[:, 0, 1] / np.maximum(S[:, 0] * S[:, 1], 1e-300)
i0 = int(np.argmax(S[:, 0] * interior))
nsim = 4000
paths = lmc.simulate(nsim, 7, u[[i0]])[0]              # 2 x nsim
rho_mc = np.corrcoef(paths)[0, 1]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(u, np.where(interior, rho, np.nan))
axes[0].set(xlabel="x", ylabel="correlation", title="predicted correlation between $y_1(x)$ and $y_2(x)$")
axes[1].plot(paths[0, :1000], paths[1, :1000], ".", alpha=0.3, label="LMC conditional paths")
axes[1].plot(*Yu[i0], "k*", ms=12, label="truth")
axes[1].set(xlabel="$y_1$", ylabel="$y_2$", title=f"joint prediction at x = {u[i0, 0]:.3f}")
axes[1].legend()
# Fisher transform: standard error 1/sqrt(nsim - 3)
suite.check_less("simulated vs predicted correlation (z-score)",
                 abs(np.arctanh(rho_mc) - np.arctanh(rho[i0])) * np.sqrt(nsim - 3), 5)

# %% [markdown]
# ## Is it worth it? Several functions and designs
#
# One design proves little. Three pairs of functions, 10 designs each:
#
# * **1D mixture**: the example above, 14 points;
# * **2D mixture**: Branin and a rougher function mixed by $A$, 25 points;
# * **2D no mixture**: Branin and log-Goldstein-Price as they are, unrelated, 25 points: nothing to
#   gain, and the additional parameters may cost accuracy.
#
# Both mixtures are LMCs by construction, the most favourable situation.

# %%
def standardized(name):
    ref = TESTS[name].unit(design.uniform(5000, 2, seed=99))
    return lambda X: (TESTS[name].unit(X) - ref.mean()) / ref.std()


f1, f2 = standardized("branin"), standardized("log_goldstein_price")


def rough(X):
    return np.sqrt(2) * np.sin(7 * X[:, 0] + 2) * np.cos(8 * X[:, 1])


cases = {"1D mixture": (outputs, 1, 14),
         "2D mixture": (lambda X: np.column_stack([f1(X), rough(X)]) @ A_true.T, 2, 25),
         "2D no mixture": (lambda X: np.column_stack([f1(X), f2(X)]), 2, 25)}
rows = []
for case, (f, d, n2) in cases.items():
    Xt = design.uniform(1000, d, seed=123)
    Yt = f(Xt)
    for seed in range(10):
        X2 = design.lhs(n2, d, seed=seed)
        Y2 = f(X2)
        m, c = LMC2(Y2, X2, n_scan=60).predict(Xt)
        for model, (mm, ss) in {"LMC": (m, stdev(c)), "independent": independent(Y2, X2, Xt)}.items():
            rows += [dict(case=case, seed=seed, model=model, output=f"y{j + 1}",
                          rmse=metrics.rmse(Yt[:, j], mm[:, j]) / Yt[:, j].std(),
                          coverage95=metrics.coverage(Yt[:, j], mm[:, j], ss[:, j])) for j in range(2)]
df = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, case in zip(axes, cases):
    for j, out in enumerate(["y1", "y2"]):
        p = df[(df.case == case) & (df.output == out)].pivot(index="seed", columns="model", values="rmse")
        ax.loglog(p["independent"], p["LMC"], "o", label=out)
        ratio = (p["LMC"] / p["independent"]).median()
        suite.metric(f"{case}, {out} (10 designs)", "LMC", median_rmse_ratio=ratio)
        suite.check_less(f"{case}, {out}: median RMSE ratio LMC / independent", ratio, 1.5, severity="warn")
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(title=case, xlabel="RMSE / sd, independent", ylabel="RMSE / sd, LMC (better below the line)")
    ax.legend()
fig.tight_layout()
med = df.groupby(["case", "output", "model"])[["rmse", "coverage95"]].median()
for (case, out, model), r in med.iterrows():
    suite.metric(f"{case}, {out} (10 designs)", model, rmse_over_sd=r.rmse, coverage95=r.coverage95)
med.unstack("model").round(4)

# %% [markdown]
# The gain is on $y_1$, mostly smooth with a minor rough part that the LMC separates with the help of
# $y_2$: clear in 2D (median RMSE about halved), but not systematic in 1D, where the LMC is worse on some
# designs. On $y_2$, dominated by the rough process, it brings nothing clear. Without mixture it
# costs little, and gains nothing.

# %% [markdown]
# ## Outputs observed at different points
#
# Classical cokriging: $y_2$ is cheap and gets 12 more runs than $y_1$. The latent values are
# no longer available where only $y_2$ is known, so the decoupling, hence `Kriging`, no longer
# applies: the hyperparameters come from the LMC fitted above on the common runs, and the
# prediction from the dense cokriging (an approximation: they are not re-estimated with the new runs).

# %%
X_extra = design.lhs(12, 1, seed=21)
Mh, Ch, _ = cokriging([X, np.vstack([X, X_extra])],
                      [Y[:, 0], np.concatenate([Y[:, 1], outputs(X_extra)[:, 1]])], u, lmc.B(), lmc.theta())
Sh = stdev(Ch)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(u, Yu[:, 0], "k--", lw=1, label="truth, $y_1$")
for m, s, color, lab in [(M, S, "C0", "common runs"), (Mh, Sh, "C3", "+ 12 runs of $y_2$ only")]:
    ax.plot(u, m[:, 0], color, label=lab)
    ax.fill_between(u[:, 0], m[:, 0] - 2 * s[:, 0], m[:, 0] + 2 * s[:, 0], color=color, alpha=0.2)
ax.plot(X, Y[:, 0], "ko", label="runs of $y_1$")
ax.plot(X_extra, np.full(len(X_extra), ax.get_ylim()[0]), "C3|", ms=12, label="additional runs of $y_2$")
ax.set(xlabel="x", ylabel="$y_1$")
ax.legend(ncol=2, fontsize=8)
suite.metric("1D mixture, y1", "LMC + 12 runs of y2", **metrics.all_metrics(Yu[:, 0], Mh[:, 0], Sh[:, 0]))
suite.check_less("runs of y2 never increase the variance of y1 (max increase)",
                 np.max(Sh[:, 0] ** 2 - S[:, 0] ** 2), 1e-6)
suite.check_less("runs of y2 improve y1: RMSE ratio", metrics.rmse(Yu[:, 0], Mh[:, 0]) / metrics.rmse(Yu[:, 0], M[:, 0]),
                 1, severity="warn")

# %% [markdown]
# ## Limits
#
# * The scan of $f$ is specific to 2 outputs. The likelihood formula holds for any $q$, with
#   $q(q-1)$ direction parameters to optimize together.
# * More parameters than independent models, and exchangeable latent processes: when the outputs
#   have the same range, the directions are not identifiable.
# * No noise, and as many latent processes as outputs. For many outputs (curves, fields), reduce them
#   first (PCA), then fit one `Kriging` per component.
#
# References: Goulard & Voltz (1992), *Linear coregionalization model*, Mathematical Geology 24(3);
# Wackernagel (2003), *Multivariate Geostatistics*; Álvarez, Rosasco & Lawrence (2012),
# *Kernels for vector-valued functions: a review*.

# %% [markdown]
# ## Summary
#
# The metrics of this notebook, the number of checks per status, and every check that
# did not pass (FAIL: error-level, fails the run; WARN: warn-level; KNOWN: listed in
# `tools/known_issues.csv`, with its issue; SKIP: feature absent from the installed version).
# All of them are also written to `results/multi-output-LMC_Kriging_python.checks.csv` and `.metrics.csv`.

# %%
suite.summary()

# %%
suite.finalize()
