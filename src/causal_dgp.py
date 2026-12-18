import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def generate_confounded_causal_dataset(
    n_samples: int = 4000,
    n_features: int = 20,
    confounding_strength: float = 1.4,
    test_size: float = 0.25,
    seed: int = 42,
) -> dict:
    """
    Generates a nonlinear observational dataset with:
    - Selection bias (propensity depends on confounders X[:, 0..4])
    - Nonlinear baseline outcome mu_0(X)
    - Heterogeneous Treatment Effect tau(X) including positive responders & negative 'sleeping dogs'
    Returns exact ground-truth CATE (tau) for PEHE & Qini/AUUC evaluation.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features))

    # Nonlinear propensity score e(X) = P(T=1 | X) creating strong confounding bias
    logits_t = confounding_strength * (
        0.8 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] - 0.4 * (X[:, 4] ** 2)
    )
    propensity_true = 1.0 / (1.0 + np.exp(-logits_t))
    propensity_true = np.clip(propensity_true, 0.08, 0.92)
    T = rng.binomial(1, propensity_true).astype(np.float32)

    # Nonlinear baseline outcome mu_0(X)
    mu0 = (
        1.2 * np.sin(X[:, 0])
        + 0.9 * (X[:, 1] ** 2)
        - 0.8 * X[:, 2]
        + 0.6 * X[:, 3] * X[:, 4]
        + 0.5 * X[:, 5]
    )

    # Heterogeneous Treatment Effect tau(X): includes both positive uplift and negative 'sleeping dogs'
    tau_true = (
        1.5 * np.tanh(X[:, 0] + X[:, 2])
        - 1.1 * (X[:, 1] > 0.3).astype(float)
        + 0.8 * X[:, 4] * X[:, 5]
        + 0.4
    )

    mu1 = mu0 + tau_true
    noise = rng.normal(0.0, 0.6, size=n_samples)
    Y_obs = (T * mu1 + (1.0 - T) * mu0 + noise).astype(np.float32)

    idx = np.arange(n_samples)
    tr_idx, te_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=T.astype(int))

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[tr_idx]).astype(np.float32)
    X_test = scaler.transform(X[te_idx]).astype(np.float32)

    return {
        "X_train": X_train, "T_train": T[tr_idx], "Y_train": Y_obs[tr_idx], "tau_train": tau_true[tr_idx],
        "X_test": X_test, "T_test": T[te_idx], "Y_test": Y_obs[te_idx], "tau_test": tau_true[te_idx],
        "propensity_test": propensity_true[te_idx],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
