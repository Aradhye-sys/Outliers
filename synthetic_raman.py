import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile

SEED = 19012027
CORE_RANGES = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))
N_SPECTRA = 480
READ_SD = 5.0
DARK = 3.0
X = np.linspace(500.0, 1800.0, 1015)
U = (X - X[0]) / np.ptp(X)
DX = X[1] - X[0]

ACCEPTANCE_LIMITS = {
    "excess_noise": 0.03,
    "baseline_offset": 0.05,
    "baseline_slope": 0.05,
    "baseline_curvature": 0.03,
    "baseline_drift": 0.03,
    "local_baseline_under": 0.03,
    "local_baseline_over": 0.03,
    "correlated_noise": 0.02,
    "structured_noise": 0.01,
    "band_suppression": 0.1,
    "band_enhancement": 0.1,
    "global_peak_shift": 1.0,
    "peak_shift": 2.0,
    "peak_broadening": 0.1,
    "peak_narrowing": 0.1,
    "peak_asymmetry": 0.05,
    "spike": 0.0,
    "dip": 0.0,
    "extra_band": 0.0,
    "extra_broad_band": 0.0,
    "extra_bands": 0.0,
    "missing_band": 0.0,
    "peak_clipping": 0.0,
    "fingerprint_loss": 0.0,
}
ACCEPTANCE_LIMITS.update(combined_baseline=0.05, combined_noise=0.03)
SCHEDULE = {
    "excess_noise": (0.01, 0.03, 0.06, 0.10, 0.20),
    "baseline_offset": (0.01, 0.05, 0.10, 0.20, 0.40),
    "baseline_slope": (0.01, 0.05, 0.10, 0.20, 0.40),
    "baseline_curvature": (0.01, 0.03, 0.08, 0.15, 0.30),
    "baseline_drift": (0.01, 0.03, 0.08, 0.15, 0.35),
    "local_baseline_under": (0.01, 0.03, 0.08, 0.20, 0.45),
    "local_baseline_over": (0.01, 0.03, 0.08, 0.20, 0.45),
    "correlated_noise": (0.005, 0.02, 0.05, 0.10, 0.20),
    "structured_noise": (0.005, 0.01, 0.03, 0.08, 0.15),
    "band_suppression": (0.05, 0.10, 0.25, 0.50, 0.90),
    "band_enhancement": (0.05, 0.10, 0.25, 0.70, 1.40),
    "global_peak_shift": (0.5, 1.0, 3.0, 6.0, 10.0),
    "peak_shift": (1.0, 2.0, 5.0, 8.0, 12.0),
    "peak_broadening": (0.05, 0.10, 0.25, 0.50, 1.0),
    "peak_narrowing": (0.03, 0.10, 0.25, 0.40, 0.60),
    "peak_asymmetry": (0.02, 0.05, 0.15, 0.30, 0.60),
    "spike": (2.0, 5.0, 10.0, 25.0, 60.0),
    "dip": (2.0, 5.0, 10.0, 25.0, 60.0),
    "extra_band": (0.01, 0.03, 0.10, 0.30, 0.80),
    "extra_broad_band": (0.01, 0.05, 0.10, 0.25, 0.50),
    "extra_bands": (0.01, 0.03, 0.10, 0.25, 0.50),
    "missing_band": (0.02, 0.20, 0.50, 0.75, 1.0),
    "peak_clipping": (0.01, 0.03, 0.10, 0.30, 0.65),
    "fingerprint_loss": (0.02, 0.10, 0.30, 0.60, 0.95),
}
PRIMITIVES = tuple(SCHEDULE)


def as_json(x):
    return json.dumps(
        x,
        separators=(",", ":"),
        default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
    )


def gaussian(c, w):
    return np.exp(-0.5 * ((X - c) / w) ** 2)


def peak(centre, sigma, height, gamma):
    v = voigt_profile(X - centre, sigma, gamma)
    return height * v / max(v.max(), 1e-15)


def components(parameters):
    return np.array([peak(*v) for v in parameters])


def normalise(a):
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Cannot normalise zero or nonfinite row")
    return (a / norm).astype(np.float32)


def profile(rng, n_bands):
    centres = []
    while len(centres) < n_bands:
        c = rng.uniform(550, 1750)
        if all(abs(c - v) >= 12 for v in centres):
            centres.append(c)
    w = rng.uniform(4, 14, n_bands)
    w[rng.choice(n_bands, max(1, n_bands // 5), replace=False)] = rng.uniform(
        14, 25, max(1, n_bands // 5)
    )
    parameters = np.column_stack(
        (
            sorted(centres),
            w,
            rng.uniform(0.15, 1, n_bands),
            w * rng.uniform(0.05, 0.35, n_bands),
        )
    )
    parameters[:, 2] /= components(parameters).sum(0).max()
    return parameters


def smooth(rng):
    a = sum(
        rng.uniform(-1, 1)
        * np.sin(2 * np.pi * rng.uniform(0.3, 2) * U + rng.uniform(0, 2 * np.pi))
        for _ in range(3)
    )
    return a / max(abs(a).max(), 1e-15)


def noise_sd(signal, background, counts):
    return np.sqrt(counts * np.maximum(signal + background, 0) + DARK + READ_SD**2) / counts


def counts_for(signal, background, height_scale, target):
    a = (height_scale * max(target, 1e-6)) ** 2
    mean_signal = np.mean(np.maximum(signal + background, 0))
    c = DARK + READ_SD**2
    return (mean_signal + np.sqrt(mean_signal * mean_signal + 4 * a * c)) / (2 * a)


def signal_of(state):
    return state["bands"].sum(0) + state["extra"]


def initial_state(parameters, bands):
    n_bands = len(parameters)
    return dict(
        p=parameters.copy(),
        bands=bands.copy(),
        extra=np.zeros_like(X),
        baseline={},
        structured={},
        impulses={},
        H=float(bands.sum(0).max()),
        bg=np.zeros_like(X),
        target_noise=0.003,
        global_shift=0.0,
        local_shift=np.zeros(n_bands),
        width=np.ones(n_bands),
        gain=np.ones(n_bands),
        asymmetry=np.zeros(n_bands),
        foreign=[],
        missing=set(),
        clip=None,
        loss=0.0,
        ops=[],
    )


def accumulate(state, group, kind, v):
    state[group][kind] = state[group].get(kind, np.zeros_like(X)) + v


def make_plan(kind, rng, n_bands):
    plan = {
        "type": kind,
        "sign": int(rng.choice([-1, 1])),
        "band": int(rng.integers(n_bands)),
        "seed": int(rng.integers(2**31)),
    }
    if kind in (
        "spike",
        "dip",
        "extra_band",
        "extra_broad_band",
        "extra_bands",
        "local_baseline_under",
        "local_baseline_over",
    ):
        if kind in ("spike", "dip"):
            n = int(rng.integers(1, 5))
            low, high = 0.45, 1.2
        elif kind.startswith("local_"):
            n = int(rng.integers(1, 3))
            low, high = 30, 100
        else:
            n = int(rng.integers(2, 6)) if kind == "extra_bands" else 1
            low, high = (25, 65) if kind == "extra_broad_band" else (4, 18)
        plan["events"] = []
        for _ in range(n):
            centre = float(rng.uniform(530, 1770))
            width = rng.uniform(low, high)
            if kind in ("spike", "dip"):
                width *= DX
            plan["events"].append(
                dict(center=centre, width=float(width), weight=float(rng.uniform(0.6, 1)))
            )
        plan["events"][0]["weight"] = 1.0
    if kind == "missing_band":
        plan["count"] = int(rng.choice([1, 2, 3], p=[0.7, 0.22, 0.08]))
        plan["order"] = rng.permutation(n_bands).tolist()
    if kind == "fingerprint_loss":
        plan["order"] = rng.permutation(n_bands).tolist()
        plan["foreign"] = [
            dict(
                center=float(rng.uniform(550, 1750)),
                width=float(rng.uniform(6, 25)),
                height=float(rng.uniform(0.15, 0.5)),
            )
            for _ in range(3)
        ]
    return plan


def apply_perturbation(state, plan, a, origin):
    kind = plan["type"]
    height_scale = state["H"]
    rng = np.random.default_rng(plan["seed"])
    parameters = state["p"]
    bands = state["bands"]
    i = plan["band"]
    sign = plan["sign"]
    info = dict(plan, magnitude=float(a), origin=origin)
    if a <= 0:
        return
    if kind == "excess_noise":
        state["target_noise"] = max(state["target_noise"], a)
        info["target_total_noise_rms_relative"] = state["target_noise"]
    elif kind.startswith("baseline_") or kind.startswith("local_baseline_"):
        if kind.startswith("local_"):
            z = sum(e["weight"] * gaussian(e["center"], e["width"]) for e in plan["events"])
            z /= max(z.max(), 1e-15)
            z *= 1 if kind.endswith("under") else -1
        else:
            z = {
                "baseline_offset": lambda: np.ones_like(X),
                "baseline_slope": lambda: U - 0.5,
                "baseline_curvature": lambda: (2 * U - 1) ** 2,
                "baseline_drift": lambda: smooth(rng),
            }[kind]() * sign
        accumulate(state, "baseline", kind, a * height_scale * z)
    elif kind in ("structured_noise", "correlated_noise"):
        if kind == "structured_noise":
            period = rng.uniform(12, 100)
            phase = rng.uniform(0, 2 * np.pi)
            z = np.sin(2 * np.pi * X / period + phase)
            info.update(period_cm1=period, phase=phase)
            z /= max(abs(z).max(), 1e-15)
        else:
            width = rng.uniform(0.7, 3)
            z = gaussian_filter1d(rng.normal(size=len(X)), width)
            z -= z.mean()
            z /= max(np.sqrt(np.mean(z * z)), 1e-15)
            info["correlation_sigma_channels"] = width
        accumulate(state, "structured", kind, a * height_scale * z)
    elif kind in ("spike", "dip"):
        for e in plan["events"]:
            accumulate(
                state, "impulses", kind, a * e["weight"] * gaussian(e["center"], e["width"])
            )
    elif kind in ("extra_band", "extra_broad_band", "extra_bands"):
        for e in plan["events"]:
            height = a * e["weight"]
            state["extra"] += peak(
                e["center"], e["width"], height_scale * height, 0.2 * e["width"]
            )
            state["foreign"].append((kind, height))
    elif kind in (
        "band_suppression",
        "band_enhancement",
        "peak_shift",
        "global_peak_shift",
        "peak_broadening",
        "peak_narrowing",
        "peak_asymmetry",
    ):
        if kind == "global_peak_shift":
            ids = np.flatnonzero(bands.max(1) > 1e-12)
        else:
            ids = [i] if bands[i].max() > 1e-12 else []
        info["affected_bands"] = list(ids)
        for j in ids:
            if kind in ("band_suppression", "band_enhancement"):
                f = max(0.0, 1 + (-a if kind == "band_suppression" else a))
                bands[j] *= f
                parameters[j, 2] *= f
                state["gain"][j] *= f
            elif kind in ("peak_shift", "global_peak_shift"):
                shift = sign * a
                bands[j] = np.interp(X - shift, X, bands[j], left=0, right=0)
                parameters[j, 0] += shift
                if kind == "peak_shift":
                    state["local_shift"][j] += shift
            elif kind in ("peak_broadening", "peak_narrowing"):
                f = 1 + (a if kind == "peak_broadening" else -a)
                f = max(0.05, f)
                c = parameters[j, 0]
                v = np.interp(c + (X - c) / f, X, bands[j], left=0, right=0)
                bands[j] = v * bands[j].sum() / max(v.sum(), 1e-15)
                parameters[j, 1] *= f
                parameters[j, 3] *= f
                parameters[j, 2] = bands[j].max()
                state["width"][j] *= f
            else:
                c, w, h, lor = parameters[j]
                v = peak(c + sign * w * 1.6, w * 1.25, h, lor * 1.25)
                fraction = min(a, 1.0)
                bands[j] = (1 - fraction) * bands[j] + fraction * v * bands[j].sum() / max(
                    v.sum(), 1e-15
                )
                state["asymmetry"][j] = 1 - (1 - state["asymmetry"][j]) * (1 - fraction)
        if kind == "global_peak_shift" and len(ids):
            state["global_shift"] += sign * a
    elif kind == "missing_band":
        active = sorted(
            np.flatnonzero(bands.max(1) > 1e-12), key=lambda j: np.linalg.norm(bands[j])
        )
        n = min(len(active), plan["count"])
        start = int(round(np.clip(a, 0, 1) * max(0, len(active) - n)))
        ids = active[start : start + n]
        info["affected_bands"] = ids
        for j in ids:
            bands[j] = 0.0
            parameters[j, 2] = 0.0
            state["missing"].add(int(j))
    elif kind == "peak_clipping":
        cap = (signal_of(state) + state["bg"]).max() - a * height_scale
        state["clip"] = cap if state["clip"] is None else min(cap, state["clip"])
        info["clipping_threshold"] = state["clip"]
    elif kind == "fingerprint_loss":
        ids = plan["order"][: max(1, int(np.ceil(len(parameters) * a)))]
        fraction = min(a, 1.0)
        bands[ids] *= 1 - fraction
        parameters[ids, 2] *= 1 - fraction
        state["gain"][ids] *= 1 - fraction
        state["loss"] = 1 - (1 - state["loss"]) * (1 - fraction)
        info["affected_bands"] = ids
        for e in plan["foreign"]:
            state["extra"] += peak(
                e["center"], e["width"], height_scale * fraction * e["height"], 0.2 * e["width"]
            )
    else:
        raise ValueError(kind)
    state["ops"].append(info)


def core_state(parameters, bands, rng, core):
    n_bands = len(parameters)
    intensity_scale = float(rng.uniform(0.8, 1.2))
    parameters = parameters.copy()
    parameters[:, 2] *= intensity_scale
    state = initial_state(parameters, bands * intensity_scale)
    height_scale = state["H"]
    lo, hi = CORE_RANGES[core - 1]
    state["intensity_scale"] = intensity_scale
    state["bg"] = height_scale * (
        rng.uniform(0.07, 0.20) + rng.uniform(0.03, 0.15) * (U - rng.uniform(-0.2, 1.2)) ** 2
    )
    state["target_noise"] = 0.003 + (0.03 - 0.003) * rng.uniform(lo, hi)
    state["ops"].append(
        dict(type="excess_noise", origin="core", magnitude=state["target_noise"])
    )
    for i in range(n_bands):
        for kind in (
            "peak_shift",
            "band_suppression" if rng.random() < 0.5 else "band_enhancement",
            "peak_broadening" if rng.random() < 0.5 else "peak_narrowing",
        ):
            if rng.random() < 0.6:
                plan = make_plan(kind, rng, n_bands)
                plan["band"] = i
                apply_perturbation(
                    state, plan, ACCEPTANCE_LIMITS[kind] * rng.uniform(0, hi), "core"
                )
    if rng.random() < 0.6:
        apply_perturbation(
            state, make_plan("global_peak_shift", rng, n_bands), rng.uniform(0, hi), "core"
        )
    if rng.random() < 0.3:
        apply_perturbation(
            state, make_plan("peak_asymmetry", rng, n_bands), 0.05 * rng.uniform(0, hi), "core"
        )
    baseline_types = (
        "baseline_offset",
        "baseline_slope",
        "baseline_curvature",
        "baseline_drift",
        "local_baseline_under",
        "local_baseline_over",
    )
    for kind in rng.choice(baseline_types, size=int(rng.integers(1, 3)), replace=False):
        apply_perturbation(
            state,
            make_plan(str(kind), rng, n_bands),
            ACCEPTANCE_LIMITS[kind] * rng.uniform(0, hi) / 2,
            "core",
        )
    if rng.random() < 0.5:
        apply_perturbation(
            state,
            make_plan("correlated_noise", rng, n_bands),
            0.02 * rng.uniform(0, hi) * 0.5,
            "core",
        )
    if rng.random() < 0.25:
        apply_perturbation(
            state,
            make_plan("structured_noise", rng, n_bands),
            0.01 * rng.uniform(0, hi) * 0.5,
            "core",
        )
    z = total(state["structured"])
    rms = float(np.sqrt(np.mean(z * z)) / height_scale)
    state["target_noise"] = min(state["target_noise"], np.sqrt(max(0.003**2, 0.03**2 - rms**2)))
    state["ops"][0]["magnitude"] = state["target_noise"]
    return state


def magnitude(kind, e, rng):
    a = np.asarray(SCHEDULE[kind])
    lower = a[0] * 0.5 if e == 1 else (a[e - 2] + a[e - 1]) / 2
    upper = a[-1] if e == 5 else (a[e - 1] + a[e]) / 2
    return float(rng.uniform(lower, upper))


def total(group):
    return sum(group.values(), np.zeros_like(X))


def observe(state, rng):
    s = signal_of(state)
    height_scale = state["H"]
    background = state["bg"]
    c = counts_for(s, background, height_scale, state["target_noise"])
    sd = noise_sd(s, background, c)
    detector = (
        rng.poisson(c * np.maximum(s + background, 0) + DARK)
        + rng.normal(0, READ_SD, len(X))
        - DARK
    ) / c
    realised_noise = float(np.sqrt(np.mean((detector - s - background) ** 2)) / height_scale)
    detector += (state["impulses"].get("spike", 0) - state["impulses"].get("dip", 0)) * sd
    clipped = 0
    if state["clip"] is not None:
        clipped = int(np.count_nonzero(detector > state["clip"]))
        detector = np.minimum(detector, state["clip"])
    y = detector - background + total(state["baseline"]) + total(state["structured"])
    return y, dict(
        counts=float(c),
        expected_noise_rms_relative=float(np.sqrt(np.mean(sd**2)) / height_scale),
        realised_detector_noise_rms_relative=realised_noise,
        clipped_channels=clipped,
    )


def measure(state, observation):
    height_scale = state["H"]
    measured = {kind: 0.0 for kind in ACCEPTANCE_LIMITS}
    measured["excess_noise"] = observation["expected_noise_rms_relative"]
    for kind, z in state["baseline"].items():
        measured[kind] = float(
            np.ptp(z) / height_scale
            if kind == "baseline_slope"
            else abs(z).max() / height_scale
        )
    for kind, z in state["structured"].items():
        measured[kind] = float(
            np.sqrt(np.mean(z * z)) / height_scale
            if kind == "correlated_noise"
            else abs(z).max() / height_scale
        )
    measured["band_suppression"] = float(np.maximum(1 - state["gain"], 0).max())
    measured["band_enhancement"] = float(np.maximum(state["gain"] - 1, 0).max())
    measured["global_peak_shift"] = abs(state["global_shift"])
    measured["peak_shift"] = float(abs(state["local_shift"]).max())
    measured["peak_broadening"] = float(np.maximum(state["width"] - 1, 0).max())
    measured["peak_narrowing"] = float(np.maximum(1 - state["width"], 0).max())
    measured["peak_asymmetry"] = float(state["asymmetry"].max())
    impulse = state["impulses"].get("spike", np.zeros_like(X)) - state["impulses"].get(
        "dip", np.zeros_like(X)
    )
    measured["spike"] = float(max(0, impulse.max()))
    measured["dip"] = float(max(0, -impulse.min()))
    for kind, h in state["foreign"]:
        measured[kind] = max(measured[kind], h)
    if state["foreign"]:
        key = (
            "extra_broad_band"
            if all(kind == "extra_broad_band" for kind, h in state["foreign"])
            else "extra_bands"
            if len(state["foreign"]) > 1
            else state["foreign"][0][0]
        )
        measured[key] = max(measured[key], float(state["extra"].max() / height_scale))
    measured["missing_band"] = float(len(state["missing"]))
    measured["peak_clipping"] = float(observation["clipped_channels"])
    measured["fingerprint_loss"] = state["loss"]
    measured["combined_baseline"] = float(abs(total(state["baseline"])).max() / height_scale)
    measured["combined_noise"] = float(
        np.sqrt(
            observation["expected_noise_rms_relative"] ** 2
            + np.mean(total(state["structured"]) ** 2) / height_scale**2
        )
    )
    return measured


def classify(measured):
    exceeded = [kind for kind, v in measured.items() if v > ACCEPTANCE_LIMITS[kind] + 1e-10]
    return int(bool(exceeded)), exceeded


def make_row(
    state,
    base,
    observation,
    base_observation,
    spectrum_id,
    exposed,
    core,
    fraction,
    batch,
    fingerprint_id,
    split,
):
    measured = measure(state, observation)
    core_measures = measure(base, base_observation)
    label, exceeded = classify(measured)
    core_label, _ = classify(core_measures)
    extra = [o for o in state["ops"] if o["origin"] != "core"]
    kinds = [o["type"] for o in extra]
    return dict(
        spectrum_id=spectrum_id,
        parent_id=spectrum_id,
        batch_id=batch,
        fingerprint_id=fingerprint_id,
        split=split,
        core_level=core,
        requested_challenge_fraction=fraction,
        is_additional_injected=int(exposed),
        shared_challenge=0,
        coherent_group_id="",
        core_policy_label=core_label,
        acceptability=label,
        additional_error_types=";".join(kinds),
        n_additional_operations=len(extra),
        n_additional_types=len(set(kinds)),
        n_additional_events=sum(len(o.get("events", [])) or 1 for o in extra),
        unacceptable_types=";".join(exceeded),
        expected_noise_rms_relative=observation["expected_noise_rms_relative"],
        counts_scale=observation["counts"],
        clipped_channels=observation["clipped_channels"],
        parent_peak_height=state["H"],
        global_intensity_scale=state["intensity_scale"],
        realised_detector_noise_rms_relative=observation[
            "realised_detector_noise_rms_relative"
        ],
        combined_baseline_peak_relative=measured["combined_baseline"],
        combined_noise_expected_rms_relative=measured["combined_noise"],
        core_parameters=as_json(base["ops"]),
        additional_parameters=as_json(extra),
        **{f"magnitude_{kind}": v for kind, v in measured.items()},
        **{f"has_{kind}": int(kind in kinds) for kind in PRIMITIVES},
    )


@dataclass(frozen=True)
class Population:
    fingerprint: int = 1
    level: int = 3
    exposure: int = 25
    size: int = N_SPECTRA
    bands: int | None = None
    seed: int = SEED
    split: str = "example"

    def __post_init__(self):
        if self.fingerprint < 1 or self.seed < 0 or self.size < 1:
            raise ValueError("Use a positive fingerprint ID and size, and a nonnegative seed.")
        if self.level not in range(1, 6) or self.exposure not in range(101):
            raise ValueError("Choose level 1 to 5 and a whole percentage from 0 to 100.")
        if self.bands is not None and not 3 <= self.bands <= 40:
            raise ValueError("Choose between 3 and 40 bands.")

    @property
    def n_bands(self):
        return (
            self.bands if self.bands is not None else (13, 20, 28)[(self.fingerprint - 1) % 3]
        )

    @property
    def batch_id(self):
        key = f"{self.seed}-{self.fingerprint}-{self.level}-{self.exposure}"
        if self.bands is not None or self.size != N_SPECTRA:
            key += f"-{self.n_bands}-{self.size}"
        return "B" + hashlib.sha256(key.encode()).hexdigest()[:16]

    def rng(self, stream, *indices):
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, stream, self.fingerprint, *indices])
        )


def perturbations(population):
    count = population.size * population.exposure // 100
    schedule = []
    for block in range((count + 119) // 120):
        rng = population.rng(2, block)
        kinds = rng.permutation(PRIMITIVES)
        shift = int(rng.integers(5))
        for j in range(5):
            schedule.extend(
                (str(kind), 1 + (i + j + shift) % 5) for i, kind in enumerate(kinds)
            )
    schedule = schedule[:count] + [("none", 0)] * (population.size - count)
    population.rng(6).shuffle(schedule)
    return schedule


def generate(population):
    params = profile(population.rng(1), population.n_bands)
    bands = components(params)
    batch = population.batch_id
    fingerprint = f"BF{population.fingerprint:03d}"
    count = population.size * population.exposure // 100
    records = []
    spectra = []
    references = []
    for i, (kind, severity) in enumerate(perturbations(population)):
        base = core_state(params, bands, population.rng(3, i), population.level)
        reference, measurement = observe(base, population.rng(4, i))
        state = base
        spectrum = reference
        observed = measurement
        amplitude = 0.0
        if severity:
            state = copy.deepcopy(base)
            rng = population.rng(5, i)
            plan = make_plan(kind, rng, population.n_bands)
            plan["severity_level"] = severity
            amplitude = magnitude(kind, severity, rng)
            apply_perturbation(state, plan, amplitude, "individual_additional")
            spectrum, observed = observe(state, population.rng(4, i))
        row = make_row(
            state,
            base,
            observed,
            measurement,
            f"{batch}_{i:04d}",
            bool(severity),
            population.level,
            count / population.size,
            batch,
            fingerprint,
            population.split,
        )
        if row["core_policy_label"]:
            raise ValueError(
                "Reference spectrum outside the acceptance limits: " + row["spectrum_id"]
            )
        row.update(
            error_type=kind,
            severity_level=severity,
            injected_magnitude=amplitude,
            matched_core_id=f"{fingerprint}_{i:04d}",
            core_noise_target=base["target_noise"],
        )
        records.append(row)
        spectra.append(spectrum)
        references.append(reference)
    observed = normalise(np.asarray(spectra))
    paired = normalise(np.asarray(references))
    metadata = pd.DataFrame(records)
    exposed = metadata.is_additional_injected.to_numpy(bool)
    labels = metadata.acceptability.to_numpy(np.int8)
    metadata["l2_distance_to_pair"] = np.linalg.norm(observed.astype(float) - paired, axis=1)
    metadata["unchanged_after_l2"] = np.all(observed == paired, axis=1).astype(int)
    metadata["legitimate_minority"] = 0
    metadata["challenge_percent"] = population.exposure
    if (
        exposed.sum() != count
        or labels[~exposed].any()
        or not np.array_equal(observed[~exposed], paired[~exposed])
    ):
        raise ValueError(f"Inconsistent paired spectra in {batch}.")
    if (
        count == 120
        and metadata.loc[exposed].duplicated(["error_type", "severity_level"]).any()
    ):
        raise ValueError(f"Repeated perturbation and severity in {batch}.")
    return dict(
        x=X.copy(),
        spectra=observed,
        reference=paired,
        labels=labels,
        metadata=metadata,
        parameters=params,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_population(job):
    root, population, as_csv = job
    data = generate(population)
    spectra = data["spectra"]
    labels = data["labels"]
    meta = data["metadata"]
    exposed = meta.is_additional_injected.to_numpy(bool)
    batch = population.batch_id
    if population.split == "example":
        folder = root
        blind = root
        truth = root / "truth"
    else:
        folder = root / population.split
        blind = folder / "blind" / batch
        truth = folder / "truth" / batch
        blind.mkdir(parents=True)
    truth.mkdir(parents=True)
    inputs = blind / "inputs_l2.npz"
    np.savez_compressed(inputs, x=X, spectra=spectra)
    if as_csv:
        np.savetxt(blind / "spectra.csv", np.column_stack((X, spectra.T)), delimiter=",")
    np.save(truth / "nominal_peak_parameters.npy", data["parameters"])
    np.savez_compressed(
        truth / "spectra.npz",
        x=X,
        spectra=spectra,
        reference=data["reference"],
        labels=labels,
        legitimate_minority=np.zeros(len(labels), bool),
        is_additional_injected=exposed,
        parent_id=meta.parent_id.to_numpy(str),
        severity_level=meta.severity_level.to_numpy(int),
        error_type=meta.error_type.to_numpy(str),
    )
    meta.to_csv(truth / "metadata.csv", index=False)
    simple = meta[["error_type", "severity_level", "unacceptable_types"]].copy()
    simple.insert(0, "outlier", labels)
    simple.to_csv(truth / "labels.csv", index_label="index0")
    return dict(
        batch_id=batch,
        split=population.split,
        fingerprint_id=f"BF{population.fingerprint:03d}",
        n_peaks=population.n_bands,
        core_level=population.level,
        challenge_percent=population.exposure,
        n_spectra=population.size,
        n_exposed=int(exposed.sum()),
        n_unacceptable=int(labels.sum()),
        n_acceptable=int((labels == 0).sum()),
        path=truth.relative_to(folder).as_posix(),
        input_path=inputs.relative_to(folder).as_posix(),
        input_sha256=digest(inputs),
        truth_sha256=digest(truth / "spectra.npz"),
        metadata_sha256=digest(truth / "metadata.csv"),
    )


def study_populations(seed=SEED):
    conditions = [(c, 25) for c in range(1, 6)] + [(3, p) for p in (10, 40, 60)]
    for fingerprint in range(1, 19):
        split = "development" if fingerprint <= 12 else "validation"
        for level, exposure in conditions:
            yield Population(fingerprint, level, exposure, seed=seed, split=split)


def write_manifest(folder, records):
    manifest = pd.DataFrame(records)
    manifest.to_csv(folder / "manifest.csv", index=False)
    if (folder / "blind").is_dir():
        index = (
            manifest[["batch_id", "input_sha256", "n_spectra"]].sort_values("batch_id").copy()
        )
        index["file"] = index.batch_id + "/inputs_l2.npz"
        index.to_csv(folder / "blind" / "index.csv", index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Simulate Raman spectra and save their reference labels separately."
    )
    parser.add_argument("-o", "--output", type=Path, help="New directory for the output")
    parser.add_argument(
        "--seed", type=int, default=SEED, help=f"Generator seed (default {SEED})"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also export a CSV with Raman shifts in the first column",
    )
    single = parser.add_argument_group("one population")
    single.add_argument("--size", type=int, help="Number of spectra (default 480)")
    single.add_argument(
        "--level", type=int, choices=range(1, 6), help="Within-batch variability (default 3)"
    )
    single.add_argument(
        "--exposure",
        type=int,
        help="Whole percentage receiving an additional perturbation (default 25)",
    )
    single.add_argument("--fingerprint", type=int, help="Positive fingerprint ID (default 1)")
    single.add_argument(
        "--bands",
        type=int,
        help="Number of Voigt bands (3 to 40, otherwise determined by fingerprint ID)",
    )
    study = parser.add_argument_group("study populations")
    study.add_argument(
        "--study",
        action="store_true",
        help="Generate the 96 benchmark and 48 validation populations",
    )
    study.add_argument(
        "--jobs", type=int, default=1, help="Worker processes for --study (default 1)"
    )
    args = parser.parse_args()
    options = {
        k: v
        for k, v in vars(args).items()
        if k in ("size", "level", "exposure", "fingerprint", "bands") and v is not None
    }
    if args.study and options:
        parser.error("Use --study on its own or choose the parameters for one population.")
    if args.jobs < 1 or (not args.study and args.jobs != 1):
        parser.error("Use a positive worker count, with --jobs only for --study.")
    root = (args.output or Path("raman_study" if args.study else "raman_example")).expanduser()
    if root.exists():
        parser.error(f"{root} already exists. Choose a new directory with --output.")
    try:
        populations = (
            list(study_populations(args.seed))
            if args.study
            else [Population(seed=args.seed, **options)]
        )
        root.mkdir(parents=True)
        jobs = [(root, pop, args.csv) for pop in populations]
        config = dict(
            seed=args.seed,
            study=args.study,
            parameters=options,
            labels={"0": "inlier", "1": "outlier"},
            acceptance_limits=ACCEPTANCE_LIMITS,
            schedules=SCHEDULE,
            versions={k: version(k) for k in ("numpy", "scipy", "pandas")},
        )
        (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        results = []

        def collect(entries):
            for i, entry in enumerate(entries, 1):
                results.append(entry)
                print(
                    f"{i}/{len(jobs)}  {entry['batch_id']}  {entry['n_unacceptable']} outliers in {entry['n_spectra']} spectra",
                    flush=True,
                )

        if args.jobs == 1:
            collect(map(save_population, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                collect(pool.map(save_population, jobs))
        if args.study:
            for split in ("development", "validation"):
                write_manifest(root / split, [e for e in results if e["split"] == split])
        else:
            write_manifest(root, results)
        print(f"Saved in {root}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
