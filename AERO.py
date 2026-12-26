import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

SEED = 8122026
EPS = 1e-12
N_FOLDS = 5
PERMUTATIONS = 39
VERSION = "A2-PA95-RawLW-F6"
MIN_FIT = MIN_CAL = 20
FAMILIES = {
    "F1_local": ["reference_scan_5", "reference_scan_30", "reference_scan_60"],
    "F2_reconstruction": ["reconstruction_scan_10", "reconstruction_scan_60"],
    "F3_multiscale": ["scale_high_max", "scale_low_max", "scale_broad_rms"],
    "F4_functional": ["functional_shape"],
    "F5_residual": ["residual_relative_rms", "residual_scan_5", "residual_scan_60"],
    "F6_MD": ["MD_raw_LW"],
}
SCORE_COLS = list(dict.fromkeys(d for v in FAMILIES.values() for d in v))
RESIDUAL = [
    "residual_relative_rms",
    "residual_scan_5",
    "residual_scan_30",
    "residual_scan_60",
    "residual_peak_absolute",
    "residual_peak_positive",
    "residual_peak_negative",
    "residual_p95_absolute",
    "residual_extent_3mad",
    "residual_excess_rms",
    "residual_relative_l2",
    "residual_peak_wavenumber",
]
AUTO_METHOD = "median_plus_3_scaled_MAD"


def l2(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Expected finite spectra matrix N x P")
    norm = np.linalg.norm(X, axis=1)
    if np.any(norm <= 0):
        raise ValueError("The batch contains a spectrum with zero norm.")
    return X / norm[:, None]


def distances(X):
    return cdist(X, X, "euclidean") / np.sqrt(X.shape[1])


def largest_component(adjacency, indices, density):
    _, components = connected_components(csr_matrix(adjacency), directed=False)
    groups = (indices[components == label] for label in np.unique(components))
    return min(groups, key=lambda group: (-len(group), np.median(density[group]), group[0]))


def reference_indices(spectra):
    n = len(spectra)
    if n < MIN_FIT + 1:
        raise ValueError("Too few spectra to fit the reference folds. Use a larger batch.")
    k = min(n - 1, round(2 * np.sqrt(n)))
    distance = distances(spectra)
    np.fill_diagonal(distance, np.inf)
    neighbours = np.argsort(distance, axis=1, kind="stable")[:, :k]
    density = np.take_along_axis(distance, neighbours, axis=1).mean(axis=1)
    adjacent = np.zeros((n, n), bool)
    adjacent[np.arange(n)[:, None], neighbours] = True
    mutual = adjacent & adjacent.T
    component = largest_component(mutual, np.arange(n), density)
    dense = component[density[component] <= np.median(density[component])]
    subset = largest_component(mutual[np.ix_(dense, dense)], dense, density)
    return np.argsort(density, kind="stable")[: len(subset)], k


def snv(x):
    m = np.median(x, axis=1, keepdims=True)
    return (x - m) / (np.median(abs(x - m), axis=1, keepdims=True) + EPS)


def channel_stats(x, floor=False):
    m = np.median(x, axis=0)
    d = np.median(abs(x - m), axis=0)
    if floor:
        d = np.maximum(d, 0.05 * np.median(d[d > EPS]) if np.any(d > EPS) else EPS)
    return m, d + EPS


def standardise(t, v, floor=False):
    m, d = channel_stats(t, floor)
    return (v - m) / (1.4826 * d)


def rms(x):
    return np.sqrt(np.mean(x * x, axis=1))


def residuals(query, reference, x):
    m = np.median(reference, axis=0)
    r = query - m
    h = float(np.max(np.abs(m)))
    if h <= 0 or not np.isfinite(h):
        raise ValueError("Undefined reference peak scale")
    _, d = channel_stats(reference, True)
    s = 1.4826 * d
    a = np.abs(r)
    dx = float(np.median(np.diff(x)))
    out = {
        "residual_relative_rms": rms(r) / h,
        "residual_relative_l2": np.linalg.norm(r, axis=1) / max(np.linalg.norm(m), EPS),
        "residual_peak_absolute": a.max(1) / h,
        "residual_peak_positive": np.maximum(r.max(1), 0) / h,
        "residual_peak_negative": np.maximum(-r.min(1), 0) / h,
        "residual_p95_absolute": np.quantile(a, 0.95, axis=1) / h,
        "residual_extent_3mad": np.mean(a > 3 * s, axis=1),
        "residual_excess_rms": rms(np.maximum(a - 3 * s, 0)) / h,
        "residual_peak_wavenumber": x[np.argmax(a, axis=1)],
    }
    for width in (5, 30, 60):
        e = np.sqrt(
            np.maximum(
                uniform_filter1d(r * r, max(1, round(width / dx)), axis=1, mode="nearest"), 0
            )
        )
        out[f"residual_scan_{width}"] = e.max(1) / h
    return pd.DataFrame(out)


def scan(a, width, dx):
    return np.sqrt(
        np.maximum(
            uniform_filter1d(a * a, max(1, round(width / dx)), axis=1, mode="nearest"), 0
        )
    ).max(axis=1)


def eigvals(Y):
    Z = Y - Y.mean(0)
    G = Z @ Z.T if len(Z) <= Z.shape[1] else Z.T @ Z
    return np.maximum(np.linalg.eigvalsh(G)[::-1], 0) / (len(Y) - 1)


def fit_pca(reference, seed):
    eigenvalues = eigvals(reference)[: min(len(reference) - 1, reference.shape[1])]
    if not len(eigenvalues) or not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
        raise ValueError("No finite variance in the reference spectra.")
    tolerance = eigenvalues[0] * np.finfo(float).eps * max(reference.shape)
    cap = min(len(reference) - 2, reference.shape[1], int(np.sum(eigenvalues > tolerance)))
    if cap < 1:
        raise ValueError("The reference spectra do not support a principal component.")
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(PERMUTATIONS):
        indices = np.argsort(rng.random(reference.shape), axis=0)
        shuffled = np.take_along_axis(reference, indices, axis=0)
        null.append(eigvals(shuffled)[: len(eigenvalues)])
    threshold = np.quantile(null, 0.95, axis=0)
    stops = np.flatnonzero(eigenvalues <= threshold)
    proposed = int(stops[0]) if len(stops) else len(eigenvalues)
    count = min(max(proposed, 1), cap)
    model = PCA(n_components=count, svd_solver="full").fit(reference)
    details = dict(
        selected=count,
        proposed=proposed,
        rank_cap=cap,
        eigenvalues=eigenvalues,
        parallel95=threshold,
        variance_fraction=float(eigenvalues[:count].sum() / eigenvalues.sum()),
    )
    return model, details


def mahalanobis(model, reference, query):
    scores = model.transform(reference)
    projected = model.transform(query)
    centre = scores.mean(0)
    covariance = LedoitWolf().fit(scores)
    values, rotation = np.linalg.eigh(covariance.covariance_)
    if np.any(values <= 0):
        raise ValueError("The score covariance has a nonpositive eigenvalue.")
    contributions = ((projected - centre) @ rotation) ** 2 / values
    details = dict(
        query_scores=projected,
        reference_score_mean=centre,
        covariance_eigenvalues=values,
        rotation=rotation,
        contributions=contributions,
        loadings=model.components_,
        effective_loadings=rotation.T @ model.components_,
        pca_mean=model.mean_,
        shrinkage=np.array(covariance.shrinkage_),
    )
    return contributions.sum(1), details


def spectral_descriptors(query, reference, x, seed, fold):
    dx = float(np.median(np.diff(x)))
    median, scale = channel_stats(reference, True)
    z = (query - median) / (1.4826 * scale)
    out = {f"reference_scan_{w}": scan(z, w, dx) for w in (5, 30, 60)}
    out["functional_shape"] = z.std(axis=1)

    transformed = snv(reference)
    centre, spread = channel_stats(transformed)
    train = (transformed - centre) / spread
    test = (snv(query) - centre) / spread
    model, reconstruction = fit_pca(train, seed + fold)
    train_error = train - model.inverse_transform(model.transform(train))
    test_error = test - model.inverse_transform(model.transform(test))
    error_z = standardise(train_error, test_error, True)
    for width in (10, 60):
        out[f"reconstruction_scan_{width}"] = scan(error_z, width, dx)

    def scales(residual):
        fine, medium, broad = [
            gaussian_filter1d(residual, max(0.5, width / dx), axis=1) for width in (3, 15, 60)
        ]
        return residual - fine, medium - broad, broad

    for name, observed, expected in zip(
        ("high", "low", "broad"), scales(query - median), scales(reference - median)
    ):
        profile = standardise(expected, observed, True)
        if name == "broad":
            out["scale_broad_rms"] = rms(profile)
        else:
            out[f"scale_{name}_max"] = np.abs(profile).max(axis=1)

    amplitudes = residuals(query, reference, x)
    model, distance = fit_pca(reference, seed + 1000 + fold)
    out["MD_raw_LW"], diagnostics = mahalanobis(model, reference, query)
    return pd.concat([pd.DataFrame(out), amplitudes], axis=1), dict(
        F2=reconstruction, F6=distance, MD=diagnostics
    )


def calibration(v, core):
    v = np.asarray(v, float)
    ids = np.flatnonzero(core & np.isfinite(v))

    def stats(z):
        if len(z) < MIN_CAL:
            return np.nan, np.nan
        med = float(np.median(z))
        scale = float(1.4826 * np.median(abs(z - med)))
        tol = np.finfo(float).eps * max(1.0, float(np.max(abs(z)))) * 16
        if scale <= tol:
            scale = float((np.quantile(z, 0.9) - med) / 1.2815515655)
        return med, scale if np.isfinite(scale) and scale > tol else np.nan

    m, d = stats(v[ids])
    out = (v - m) / d
    for i in ids:
        m, d = stats(v[ids[ids != i]])
        out[i] = (v[i] - m) / d
    return out


def score_reference(X, x, core, fold, pool, seed=SEED):
    if core.sum() < MIN_CAL + 1:
        raise ValueError(
            "Too few reference spectra for calibration. Use a larger, more homogeneous batch."
        )
    raw = pd.DataFrame(
        index=np.arange(len(X)), columns=list(dict.fromkeys(SCORE_COLS + RESIDUAL)), dtype=float
    )
    diagnostics = []
    for f in range(N_FOLDS):
        q = np.flatnonzero(fold == f)
        ids = pool[core[pool] & (fold[pool] != f)]
        if len(ids) < MIN_FIT:
            raise ValueError(
                f"fold {f}: only {len(ids)} reference spectra available, at least {MIN_FIT} required."
            )
        if not len(q):
            continue
        z, details = spectral_descriptors(X[q], X[ids], x, seed, f)
        raw.loc[q, z.columns] = z.to_numpy()
        diagnostics.append(dict(fold=f, query_indices=q, reference_indices=ids, **details))
    std = pd.DataFrame({d: calibration(raw[d], core) for d in SCORE_COLS})
    family = pd.DataFrame(
        {f: std[cols].clip(lower=0).max(axis=1, skipna=False) for f, cols in FAMILIES.items()}
    )
    score = family[list(FAMILIES)].mean(axis=1, skipna=False)
    return dict(
        core=core,
        fold=fold,
        raw=raw,
        std=std,
        family=family,
        score=score,
        pca_diagnostics=diagnostics,
    )


def assess(X, x, seed):
    X = np.asarray(X, float)
    x = np.asarray(x, float)
    if (
        X.ndim != 2
        or x.shape != (X.shape[1],)
        or not np.isfinite(X).all()
        or not np.isfinite(x).all()
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Use finite spectra and a strictly monotonic Raman shift axis.")
    if np.any(np.linalg.norm(X, axis=1) <= 0):
        raise ValueError("The batch contains a spectrum with zero norm.")
    ix, k = reference_indices(X)
    core = np.isin(np.arange(len(X)), ix)
    rng = np.random.default_rng(seed)
    fold = np.full(len(X), -1, int)
    for ids in (ix, np.flatnonzero(~core)):
        for f, part in enumerate(np.array_split(rng.permutation(ids), N_FOLDS)):
            fold[part] = f
    fit = score_reference(X, x, core, fold, ix, seed)
    fit["k"] = k
    fit["pool"] = ix
    fit["grid_rel_deviation"] = float(
        np.max(abs(np.diff(x) - np.median(np.diff(x)))) / np.median(np.diff(x))
    )
    if fit["grid_rel_deviation"] > 0.02:
        warnings.warn(
            "Uneven Raman shift spacing. Window widths use the median spacing.", stacklevel=2
        )
    return fit


def rank_order(v):
    v = np.asarray(v, float)
    if not np.isfinite(v).all():
        raise ValueError(
            "Some descriptors have insufficient reference variation to rank this batch."
        )
    return np.lexsort((np.arange(len(v)), -v))


def manual_mask(v, percentage):
    if not np.isfinite(percentage) or not 0 <= percentage <= 100:
        raise ValueError("percentage must be 0 to 100")
    order = rank_order(v)
    mask = np.zeros(len(v), bool)
    mask[order[: int(round(len(v) * percentage / 100))]] = True
    return mask


def automatic_selection(score):
    v = np.asarray(score, float)
    order = rank_order(v)
    med = float(np.median(v))
    mad = float(1.4826 * np.median(abs(v - med)))
    threshold = med + 3 * mad
    info = dict(method=AUTO_METHOD, threshold=threshold, median=med, scaled_mad=mad)
    if mad <= np.finfo(float).eps * max(1.0, np.max(abs(v))) * 16:
        if np.ptp(v) <= 1e-12:
            return np.zeros(len(v), bool), dict(info, status="no_evidence_constant")
        return None, dict(info, status="abstain_zero_MAD")
    k = int(np.sum(v > threshold))
    mask = v > v[order[k]] if 0 < k < len(v) else np.full(len(v), k == len(v), bool)
    return mask, dict(info, status="ok" if mask.any() else "no_evidence")


def detect(spectra, wavenumbers, *, seed=SEED, normalise=False):
    X = np.asarray(spectra, float)
    x = np.asarray(wavenumbers, float)
    if X.ndim != 2 or x.ndim != 1 or X.shape[1] != len(x) or len(x) < 2:
        raise ValueError("Expected N x P spectra and a matching P-channel Raman axis")
    if np.all(np.diff(x) < 0):
        x = x[::-1].copy()
        X = X[:, ::-1].copy()
    if normalise:
        raise ValueError("Use l2(spectra) before calling detect if normalisation is required.")
    with threadpool_limits(limits=1):
        fit = assess(X, x, seed)
    score = fit["score"].to_numpy()
    order = rank_order(score)
    rank = np.empty(len(X), int)
    rank[order] = np.arange(1, len(X) + 1)
    mask, info = automatic_selection(score)
    info.update(provisional=True, validated_for_A2=False)
    return dict(
        spectra=X,
        wavenumbers=x,
        score=score,
        rank=rank,
        order=order,
        H1=fit["core"],
        fold=fit["fold"],
        family=fit["family"],
        descriptors=fit["raw"],
        standardised_descriptors=fit["std"],
        auto_mask=mask,
        auto_status=info["status"],
        auto_info=info,
        recommended_percent=None if mask is None else 100 * float(mask.mean()),
        grid_rel_deviation=fit["grid_rel_deviation"],
        seed=seed,
        version=VERSION,
        normalisation="none",
        pca_diagnostics=fit["pca_diagnostics"],
    )


def AERO(spectra, wn, remove_percent=None, *, seed=SEED, normalise=False):

    X = np.asarray(spectra, float)
    x = np.asarray(wn, float)
    if X.ndim == 2 and x.ndim == 1 and X.shape[1] != len(x) and X.shape[0] == len(x):
        X = X.T
    info = detect(X, x, seed=seed, normalise=normalise)
    mask = (
        info["auto_mask"]
        if remove_percent is None
        else manual_mask(info["score"], remove_percent)
    )
    info["selection_mode"] = "automatic" if remove_percent is None else "manual"
    info["N_total"] = len(X)
    info["N_outliers"] = None if mask is None else int(mask.sum())
    info["N_kept"] = None if mask is None else int((~mask).sum())
    if mask is None:
        return None, None, None, info
    return np.flatnonzero(mask), mask, ~mask, info


def read_batch(path, *, header=False, rows=False):
    if path.suffix.lower() == ".npz":
        if header or rows:
            raise ValueError("--header and --rows apply only to text files.")
        with np.load(path, allow_pickle=False) as data:
            if not {"x", "spectra"}.issubset(data.files):
                raise ValueError("An NPZ file needs the arrays 'x' and 'spectra'.")
            return data["spectra"], data["x"], None

    if rows and header:
        raise ValueError("For --rows, put the numeric Raman shifts in the first row.")
    sep = "," if path.suffix.lower() == ".csv" else r"\s+"
    frame = pd.read_csv(path, sep=sep, header=0 if header else None, engine="python")
    matrix = frame.to_numpy(dtype=float)
    if rows:
        matrix = matrix.T
    if matrix.shape[1] < 2 or matrix.shape[0] < 2:
        raise ValueError("Supply a Raman shift axis and a matrix of intensities.")
    if matrix[0, 0] > matrix[-1, 0]:
        matrix = matrix[::-1]
    return matrix[:, 1:].T, matrix[:, 0], frame.columns[1:] if header else None


def main():
    parser = argparse.ArgumentParser(
        description="Rank preprocessed Raman spectra from one batch."
    )
    parser.add_argument("input", type=Path, help="NPZ, CSV or whitespace-delimited data")
    parser.add_argument("-o", "--output", type=Path, help="New CSV file for the ranking")
    parser.add_argument(
        "--header", action="store_true", help="Read spectrum names from the first line"
    )
    parser.add_argument(
        "--rows",
        action="store_true",
        help="Read a numeric axis row followed by one row per spectrum",
    )
    parser.add_argument(
        "--l2",
        action="store_true",
        help="Scale each spectrum to unit Euclidean norm before scoring",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="Seed for folds and parallel analysis"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--remove-percent",
        type=float,
        metavar="P",
        help="Flag the first P percent of the ranking",
    )
    selection.add_argument(
        "--auto",
        action="store_true",
        help="Flag scores above the median plus three scaled MADs",
    )
    args = parser.parse_args()
    path = args.input.expanduser()
    target = (
        args.output.expanduser() if args.output else path.with_name(path.stem + "_ranks.csv")
    )
    if args.seed < 0:
        parser.error("Use a nonnegative seed.")
    if args.remove_percent is not None and not 0 <= args.remove_percent <= 100:
        parser.error("The removal percentage must be between 0 and 100.")
    if target.exists():
        parser.error(f"{target} already exists. Choose a new output path.")
    try:
        spectra, x, names = read_batch(path, header=args.header, rows=args.rows)
        result = detect(l2(spectra) if args.l2 else spectra, x, seed=args.seed)
        output = result["family"].copy()
        output.insert(0, "reference", result["H1"].astype(int))
        output.insert(0, "score", result["score"])
        output.insert(0, "rank", result["rank"])
        if names is not None:
            output.insert(0, "name", names)
        output.insert(0, "index0", np.arange(len(output)))
        mask = None
        if args.remove_percent is not None:
            mask = manual_mask(result["score"], args.remove_percent)
        elif args.auto:
            mask = result["auto_mask"]
            if mask is None:
                parser.error("The score MAD is zero. Omit --auto to export the ranking alone.")
        if mask is not None:
            output.insert(3, "remove", mask.astype(int))
            print(f"Flagged {mask.sum()} of {len(mask)} spectra.")
        target.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(target, index=False, mode="x")
        print(f"Saved {len(output)} ranks in input order to {target}")
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
