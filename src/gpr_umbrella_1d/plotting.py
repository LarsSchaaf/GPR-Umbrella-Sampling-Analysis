from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.signal import find_peaks

EV_TO_KCAL = 23.060541945

# Single line width used for every data curve so all panels look uniform.
LINEWIDTH = 1.8


def apply_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": LINEWIDTH,
    })


def gaussian_flags(all_positions, alpha: float = 0.01, max_n: int = 500,
                   seed: int = 0) -> list[bool]:
    """Per-window flag: ``True`` where the CV samples are *unlikely* to be Gaussian.

    Uses the Shapiro-Wilk test, which tests only the *shape* of the distribution
    (it is invariant under shifting and rescaling), so the question asked is
    exactly "could these samples come from a Gaussian of *any* mean and sigma?".
    A multi-modal window (e.g. the restraint straddling two basins -> two peaks)
    fails this and is flagged. Samples are subsampled to ``max_n`` with a fixed
    seed before testing: Shapiro-Wilk becomes hypersensitive at large n (flagging
    trivial deviations), and the cap keeps the flag tracking genuine departures
    from normality (such as bimodality) rather than sample size. Windows with too
    few points or no spread are treated as Gaussian (not flagged). Returns a list
    aligned 1:1 with ``all_positions``.
    """
    from scipy.stats import shapiro

    rng = np.random.default_rng(seed)
    flags: list[bool] = []
    for p in all_positions:
        p = np.asarray(p, dtype=float)
        if len(p) < 8 or np.std(p) < 1e-9:
            flags.append(False)
            continue
        s = p if len(p) <= max_n else rng.choice(p, size=max_n, replace=False)
        try:
            flags.append(bool(shapiro(s).pvalue < alpha))
        except Exception:
            flags.append(False)
    return flags


def _add_kcal_axis(ax, energy_unit: str = "eV", label: str = "ΔF (kcal/mol)"):
    """Mirror an eV energy y-axis with a secondary right axis in kcal/mol.

    No-op (returns None) when the energy unit is not eV. Call after the primary
    axis y-limits are settled (i.e. after plotting).
    """
    if energy_unit.lower() != "ev":
        return None
    ax2 = ax.twinx()
    ax2.set_ylim(*(np.array(ax.get_ylim()) * EV_TO_KCAL))
    ax2.set_ylabel(label)
    ax2.grid(False)
    return ax2


def compute_barrier(x_star, pmf, energy_unit: str = "eV") -> dict:
    """Forward/reverse barrier + reaction free energy from a 1D PMF.

    Reactant = left end (min x), product = right end (max x); transition state =
    global PMF maximum between them. The forward barrier is measured from the
    *preceding minimum* -- the lowest point of the PMF to the left of the TS
    (``min(pmf[:i_ts+1])``) -- rather than from the first sampled point, since the
    profile dips into a reactant well before climbing. Returns values in the native
    energy unit and, when that unit is eV, also in kcal/mol.
    """
    pmf = np.asarray(pmf)
    i_ts = int(np.argmax(pmf))
    i_min_pre = int(np.argmin(pmf[: i_ts + 1]))  # well bottom left of the TS
    f_prod, f_ts, f_min_pre = float(pmf[-1]), float(pmf[i_ts]), float(pmf[i_min_pre])
    out = {
        "x_ts": float(x_star[i_ts]),
        "x_min_pre": float(x_star[i_min_pre]),
        "i_min_pre": i_min_pre,
        "dF_fwd": f_ts - f_min_pre,
        "dF_rev": f_ts - f_prod,
        "dG_rxn": f_prod - float(pmf[0]),
        "i_ts": i_ts,
        "energy_unit": energy_unit,
    }
    if energy_unit.lower() == "ev":
        k = 23.060541945  # eV -> kcal/mol
        out["kcal"] = {"dF_fwd": out["dF_fwd"] * k, "dF_rev": out["dF_rev"] * k,
                       "dG_rxn": out["dG_rxn"] * k}
    return out


def find_extrema(x_star, pmf, n_max: int = 2) -> list[dict]:
    """Up to ``n_max`` local maxima of a 1D PMF, ranked by prominence.

    Each maximum's ``height`` is the barrier ``ΔF`` measured from the lowest point
    of the PMF to its left (``min(pmf[:i+1])``), i.e. the preceding well, not the
    first sampled point. Interior peaks are found with
    :func:`scipy.signal.find_peaks`; if none are found (a monotonic profile) the
    global maximum is returned as a single extremum. Returned list is sorted
    left-to-right by reaction coordinate.
    """
    x_star = np.asarray(x_star, dtype=float)
    pmf = np.asarray(pmf, dtype=float)

    def _entry(i: int) -> dict:
        return {"i": i, "x": float(x_star[i]),
                "height": float(pmf[i] - pmf[: i + 1].min())}

    peaks, props = find_peaks(pmf, prominence=0.0)
    if len(peaks) == 0:
        return [_entry(int(np.argmax(pmf)))]

    # keep the n_max most prominent, then order them by position
    order = np.argsort(props["prominences"])[::-1][:n_max]
    return [_entry(i) for i in sorted(int(peaks[o]) for o in order)]


def _track_extrema(records: list[dict], n_max: int = 2) -> list[dict]:
    """Group per-record extrema into time-continuous tracks by nearest position.

    Each record is ``{time, x_star, pmf, pmf_std}``. Returns a list of tracks,
    each ``{"time", "height", "std", "x"}`` arrays, sorted by mean position so the
    left maximum is track 0. A peak joins the existing track whose last position is
    closest (within ``tol``); otherwise it seeds a new track (capped at ``n_max``).
    """
    tracks: list[dict] = []
    for rec in records:
        x_star = np.asarray(rec["x_star"], dtype=float)
        std = np.asarray(rec["pmf_std"], dtype=float)
        tol = 0.15 * (x_star.max() - x_star.min())
        for ex in find_extrema(x_star, rec["pmf"], n_max=n_max):
            cand = [
                (abs(ex["x"] - t["x"][-1]), t)
                for t in tracks
                if t["time"][-1] != rec["time"]  # one peak per track per record
            ]
            cand = [c for c in cand if c[0] <= tol]
            if cand:
                t = min(cand, key=lambda c: c[0])[1]
            elif len(tracks) < n_max:
                t = {"time": [], "height": [], "std": [], "x": []}
                tracks.append(t)
            else:
                continue
            t["time"].append(rec["time"])
            t["height"].append(ex["height"])
            t["std"].append(float(std[ex["i"]]))
            t["x"].append(ex["x"])
    for t in tracks:
        for k in t:
            t[k] = np.asarray(t[k], dtype=float)
    tracks.sort(key=lambda t: float(np.mean(t["x"])))
    return tracks


def plot_barrier_convergence(
    records: list[dict],
    energy_unit: str = "eV",
    cv_unit: str = "nm",
    n_max: int = 2,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Barrier height vs. simulation time, tracking up to ``n_max`` PMF maxima.

    ``records`` is a time-ordered list of ``{time, x_star, pmf, pmf_std}`` (one per
    truncation). Each tracked maximum is drawn as a line with a ±2σ PMF band; if
    the profile has a single maximum only one line is shown. Pass ``ax`` to draw
    into an existing subplot (e.g. the summary figure) instead of a new figure.
    """
    apply_plot_style()
    tracks = _track_extrema(records, n_max=n_max)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    else:
        fig = ax.figure
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    for k, t in enumerate(tracks):
        col = colors[k % len(colors)]
        label = f"Maximum {k + 1} (x≈{np.mean(t['x']):.2f} {cv_unit})"
        if len(tracks) == 1:
            label = "Barrier ΔF‡"
        ax.fill_between(t["time"], t["height"] - 2 * t["std"], t["height"] + 2 * t["std"],
                        color=col, alpha=0.18)
        ax.plot(t["time"], t["height"], "-o", color=col, markersize=4, linewidth=LINEWIDTH,
                label=f"{label}: {t['height'][-1]:.3f} {energy_unit}")
    ax.set_xlabel("Simulation time (ps)")
    ax.set_ylabel(f"Barrier ΔF‡ ({energy_unit})")
    ax.set_title("Barrier convergence")
    ax.legend(loc="best")
    _add_kcal_axis(ax, energy_unit, label="ΔF‡ (kcal/mol)")
    return fig


def plot_profile_overlay(
    records: list[dict],
    n_overlay: int = 5,
    energy_unit: str = "eV",
    cv_unit: str = "nm",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Overlay the last ``n_overlay`` PMF profiles, coloured by simulation time.

    Oldest profile is drawn first at α=0.7, ramping to α=1.0 for the newest (drawn
    on top). A ±2σ band is shown only on the newest profile. Colour encodes the
    simulation time (``viridis_r``), so the latest time is the darkest. Pass ``ax``
    to draw into an existing subplot instead of a new figure.
    """
    apply_plot_style()
    shown = records[-n_overlay:]
    times = np.array([r["time"] for r in shown], dtype=float)
    cmap = plt.get_cmap("viridis_r")
    norm = Normalize(vmin=times.min(), vmax=times.max() if times.max() > times.min()
                     else times.min() + 1.0)
    alphas = np.linspace(0.7, 1.0, len(shown))

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    else:
        fig = ax.figure
    for j, rec in enumerate(shown):  # oldest -> newest, newest on top
        col = cmap(norm(rec["time"]))
        is_last = j == len(shown) - 1
        if is_last:
            std = np.asarray(rec["pmf_std"], dtype=float)
            ax.fill_between(rec["x_star"], np.asarray(rec["pmf"]) - 2 * std,
                            np.asarray(rec["pmf"]) + 2 * std, color=col, alpha=0.15)
        ax.plot(rec["x_star"], rec["pmf"], color=col, alpha=alphas[j],
                linewidth=LINEWIDTH, zorder=2 + j)
    ax.set_xlabel(f"Reaction Coordinate ({cv_unit})")
    ax.set_ylabel(f"ΔF ({energy_unit})")
    ax.set_title(f"Free-energy profiles (last {len(shown)})")
    ax2 = _add_kcal_axis(ax, energy_unit)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    # steal colorbar space from both axes so the kcal labels don't collide with it
    cbar = fig.colorbar(sm, ax=[a for a in (ax, ax2) if a is not None])
    cbar.set_label("Simulation time (ps)")
    return fig


def _panel_pmf(ax, results) -> dict:
    """PMF + ±2σ band with barrier annotation. Returns the barrier dict."""
    cv_unit = results.get("cv_unit", "nm")
    energy_unit = results.get("energy_unit", "eV")
    x_star = results["x_star"]
    f_mean_diff = results["pmf_mean"]
    std_diff = results["pmf_std"]
    barrier = compute_barrier(x_star, f_mean_diff, energy_unit)
    ax.plot(x_star, f_mean_diff, color="#1f77b4", linewidth=LINEWIDTH, label="GP mean: ΔF(x)")
    ax.fill_between(x_star, f_mean_diff - 2 * std_diff, f_mean_diff + 2 * std_diff,
                    alpha=0.25, color="#1f77b4", label="±2σ")
    x_ts, i_ts = barrier["x_ts"], barrier["i_ts"]
    i_min = barrier["i_min_pre"]
    ax.axvline(x_ts, color="#d62728", linestyle=":", alpha=0.7)
    ax.plot([x_ts], [f_mean_diff[i_ts]], "o", color="#d62728", markersize=7, zorder=5)
    # preceding-min reference the forward barrier is measured from
    ax.plot([barrier["x_min_pre"]], [f_mean_diff[i_min]], "v", color="#2ca02c",
            markersize=8, zorder=5, label="preceding min")
    ax.annotate("", xy=(x_ts, f_mean_diff[i_ts]), xytext=(x_ts, f_mean_diff[i_min]),
                arrowprops=dict(arrowstyle="<->", color="#d62728", alpha=0.65, lw=1.3))
    ax.annotate(
        f"ΔF‡ = {barrier['dF_fwd']:.3f} {energy_unit}"
        + (f"\n  = {barrier['kcal']['dF_fwd']:.1f} kcal/mol" if "kcal" in barrier else ""),
        xy=(x_ts, f_mean_diff[i_ts]), xytext=(0.5, 0.92), textcoords="axes fraction",
        fontsize=9, color="#d62728", ha="center", va="top",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#d62728", alpha=0.85),
    )
    ax.set_xlabel(f"Reaction Coordinate ({cv_unit})")
    ax.set_ylabel(f"ΔF ({energy_unit})")
    ax.set_title("PMF + Barrier")
    ax.legend(loc="lower right")
    _add_kcal_axis(ax, energy_unit)
    return barrier


def _panel_mean_force(ax, results, zero_line: bool = False) -> None:
    """Mean force dF/dx with ±2σ and UI estimates; optional y=0 reference line."""
    cv_unit = results.get("cv_unit", "nm")
    energy_unit = results.get("energy_unit", "eV")
    deriv_unit = results.get("deriv_unit", f"{energy_unit}/{cv_unit}")
    x_star = results["x_star"]
    deriv_mean_star = results["deriv_mean"]
    deriv_std = results["deriv_std"]
    x_train = results["x_centers"]
    y = results["derivatives"]
    derivative_errors = results["derivative_errors"]
    ax.plot(x_star, deriv_mean_star, color="#ff7f0e", linewidth=LINEWIDTH, label="GP mean: dF/dx")
    ax.fill_between(x_star, deriv_mean_star - 2 * deriv_std, deriv_mean_star + 2 * deriv_std,
                    alpha=0.25, color="#ff7f0e", label="±2σ")
    ax.errorbar(x_train, y, yerr=2 * derivative_errors, fmt="o", color="black", markersize=4,
                alpha=0.6, label="UI estimates ±2σ")
    if zero_line:
        ax.axhline(0, color="black", linewidth=1, alpha=0.6)
    ax.set_xlabel(f"Reaction Coordinate ({cv_unit})")
    ax.set_ylabel(f"dF/dx ({deriv_unit})")
    ax.set_title("Mean Force")
    ax.legend(loc="best")


def _panel_sampling_kde(ax, results) -> None:
    """Per-window CV sampling as smooth KDEs (overlap check), coloured by window."""
    from scipy.stats import gaussian_kde

    cv_unit = results.get("cv_unit", "nm")
    x_train = results["x_centers"]
    all_positions = results.get("all_positions")
    if not all_positions:
        ax.set_title("Window Sampling (no data)")
        return
    cmap = plt.get_cmap("viridis")
    nwin = len(all_positions)
    flags = gaussian_flags(all_positions)
    lo = min(float(np.min(p)) for p in all_positions if len(p))
    hi = max(float(np.max(p)) for p in all_positions if len(p))
    grid = np.linspace(lo, hi, 200)
    for i, p in enumerate(all_positions):
        if len(p) < 5 or np.std(p) < 1e-9:
            continue
        col = cmap(i / max(nwin - 1, 1))
        try:
            dens = gaussian_kde(p)(grid)
        except np.linalg.LinAlgError:
            continue
        ax.plot(grid, dens, color=col, lw=LINEWIDTH)
        # windows whose sampling is unlikely to be Gaussian (e.g. two peaks) get a
        # faint red wash instead of the per-window tint -> visible, not alarming.
        if flags[i]:
            ax.fill_between(grid, dens, color="#d62728", alpha=0.15)
        else:
            ax.fill_between(grid, dens, color=col, alpha=0.06)
    for c in x_train:
        ax.axvline(c, color="grey", lw=0.4, alpha=0.3)
    ax.set_xlabel(f"Reaction Coordinate ({cv_unit})")
    ax.set_ylabel("Density")
    _eq = results.get("equil_time", 0.0) or 0.0
    _eqtxt = f", {_eq:g} ps equil. discarded" if _eq > 0 else ""
    n_flag = sum(flags)
    _gtxt = f", {n_flag} non-Gaussian" if n_flag else ""
    ax.set_title(f"Window Sampling KDE ({nwin} windows{_eqtxt}{_gtxt})")


def _panel_summary_text(ax, results, barrier: dict | None = None) -> None:
    """Off-axis text block summarising barrier heights and GP diagnostics."""
    ax.axis("off")
    cv_unit = results.get("cv_unit", "nm")
    energy_unit = results.get("energy_unit", "eV")
    kappa_unit_label = f"{energy_unit}/{cv_unit}²"
    if barrier is None:
        barrier = compute_barrier(results["x_star"], results["pmf_mean"], energy_unit)
    std_diff = results["pmf_std"]
    x_train = results["x_centers"]
    std_residuals = results["training_std_residuals"]
    loo_z = results["loo_z"]

    def _bar(val):
        s = f"{val:+.3f} {energy_unit}"
        if "kcal" in barrier:
            s += f"  ({val * EV_TO_KCAL:+.1f} kcal/mol)"
        return s

    barrier_block = (
        "BARRIER HEIGHT\n"
        "============================\n"
        f"  Forward  dF*: {_bar(barrier['dF_fwd'])}\n"
        f"  Reverse  dF*: {_bar(barrier['dF_rev'])}\n"
        f"  Reaction dG : {_bar(barrier['dG_rxn'])}\n"
        f"  TS at RC = {barrier['x_ts']:.3f} {cv_unit}\n"
        f"  (+/- {2 * std_diff[barrier['i_ts']]:.3f} {energy_unit} PMF 2-sigma at TS)\n\n"
    )
    # optional simulation-duration line (set by the caller via results["duration_text"])
    duration_text = results.get("duration_text")
    duration_block = f"Sim duration: {duration_text}\n" if duration_text else ""
    summary_text = (
        barrier_block
        + "ANALYSIS SUMMARY\n"
        "----------------------------\n"
        + duration_block
        + f"Windows: {len(x_train)}   "
        f"RC: {x_train.min():.2f}..{x_train.max():.2f} {cv_unit}\n"
        f"Mean kappa: {results['kappa'].mean():.3f} {kappa_unit_label}\n"
        f"sigma_f: {results['sigma_f']:.4f} {energy_unit}   "
        f"ell: {results['lengthscale']:.3f} {cv_unit}\n"
        f"Mean PMF unc.: {std_diff.mean():.4f} {energy_unit}\n"
        f"Train resid std: {std_residuals.std():.2f}   "
        f"LOO z std: {loo_z.std():.2f}\n"
        f"LOO outside ±2σ: {100 * np.mean(np.abs(loo_z) > 2):.1f}%\n"
    )
    ax.text(0.02, 0.98, summary_text, transform=ax.transAxes, fontsize=8.5,
            verticalalignment="top", family="monospace",
            bbox=dict(boxstyle="round", facecolor="#fdf3d8", alpha=0.95))


def plot_summary(
    results: dict,
    records: list[dict],
    n_overlay: int = 5,
    output_prefix: str | None = None,
) -> plt.Figure:
    """2x3 summary figure combining the full-data run with the convergence records.

    Boxes: (1) PMF + barrier with uncertainty, (2) mean force/gradient with a y=0
    line, (3) barrier-vs-time convergence, (4) free-energy-profile overlay coloured
    by time, (5) per-window sampling KDE, (6) summary text. ``results`` is a full
    ``gpr_umbrella_integration`` result dict; ``records`` are the per-truncation
    ``{time, x_star, pmf, pmf_std}`` entries used by boxes 3 and 4.
    """
    apply_plot_style()
    cv_unit = results.get("cv_unit", "nm")
    energy_unit = results.get("energy_unit", "eV")

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    barrier = _panel_pmf(fig.add_subplot(gs[0, 0]), results)
    _panel_mean_force(fig.add_subplot(gs[0, 1]), results, zero_line=True)
    plot_barrier_convergence(records, energy_unit=energy_unit, cv_unit=cv_unit,
                             ax=fig.add_subplot(gs[0, 2]))
    plot_profile_overlay(records, n_overlay=n_overlay, energy_unit=energy_unit,
                         cv_unit=cv_unit, ax=fig.add_subplot(gs[1, 0]))
    _panel_sampling_kde(fig.add_subplot(gs[1, 1]), results)
    _panel_summary_text(fig.add_subplot(gs[1, 2]), results, barrier)

    title = "GPR Umbrella Summary"
    if output_prefix:
        title = f"{title}: {output_prefix}"
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def plot_diagnostics(results: dict, output_prefix: str | None = None) -> plt.Figure:
    """Create a 3x3 diagnostic figure for GPR umbrella integration results.

    Panel 1 annotates the barrier height; panel 3 overlays the per-window CV
    sampling histograms (overlap check); panel 9 summarises the barrier.
    """
    apply_plot_style()

    cv_unit = results.get("cv_unit", "nm")
    energy_unit = results.get("energy_unit", "eV")
    deriv_unit = results.get("deriv_unit", f"{energy_unit}/{cv_unit}")

    x_train = results["x_centers"]
    derivative_errors = results["derivative_errors"]
    x_means = results["x_means"]
    x_vars = results["x_vars"]
    n_samples = results["n_samples"]
    std_residuals = results["training_std_residuals"]
    loo_z = results["loo_z"]
    tau_ints = results["tau_ints"]

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)

    # -- Panel 1: PMF (with barrier annotation) --  /  Panel 2: Mean Force --
    barrier = _panel_pmf(fig.add_subplot(gs[0, 0]), results)
    _panel_mean_force(fig.add_subplot(gs[0, 1]), results)

    # -- Panel 3: Per-window CV sampling histograms (overlap check) --
    ax3 = fig.add_subplot(gs[0, 2])
    all_positions = results.get("all_positions")
    if all_positions:
        cmap = plt.get_cmap("viridis")
        nwin = len(all_positions)
        flags = gaussian_flags(all_positions)
        lo = min(float(np.min(p)) for p in all_positions if len(p))
        hi = max(float(np.max(p)) for p in all_positions if len(p))
        bins = np.linspace(lo, hi, 60)
        for i, p in enumerate(all_positions):
            if len(p) < 2:
                continue
            col = cmap(i / max(nwin - 1, 1))
            # non-Gaussian windows (e.g. bimodal sampling) get a faint red wash so
            # they stand out against the per-window tint without looking alarming.
            fill_col, fill_a = ("#d62728", 0.15) if flags[i] else (col, 0.07)
            ax3.hist(p, bins=bins, density=True, histtype="stepfilled", alpha=fill_a, color=fill_col)
            ax3.hist(p, bins=bins, density=True, histtype="step", lw=LINEWIDTH, color=col)
        for c in x_train:
            ax3.axvline(c, color="grey", lw=0.4, alpha=0.3)
        ax3.set_xlabel(f"Reaction Coordinate ({cv_unit})")
        ax3.set_ylabel("Density")
        _eq = results.get("equil_time", 0.0) or 0.0
        _eqtxt = f", {_eq:g} ps equil. discarded" if _eq > 0 else ""
        n_flag = sum(flags)
        _gtxt = f", {n_flag} non-Gaussian" if n_flag else ""
        ax3.set_title(f"Window Sampling Overlap ({nwin} windows{_eqtxt}{_gtxt})")
    else:
        ax3.errorbar(x_train, x_means, yerr=2 * np.sqrt(x_vars / n_samples), fmt="o",
                     alpha=0.6, markersize=4, label="Mean position \u00b12\u03c3")
        ax3.plot(x_train, x_train, linestyle="--", color="black", alpha=0.5, label="centres")
        ax3.set_xlabel(f"Window Centre ({cv_unit})")
        ax3.set_ylabel(f"Mean Position ({cv_unit})")
        ax3.set_title("Position Sampling")
        ax3.legend(loc="best")

    # -- Panel 4: Derivative Error per Window --
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.bar(np.arange(len(x_train)), derivative_errors, alpha=0.7, color="#2ca02c")
    ax4.axhline(derivative_errors.mean(), color="red", linestyle="--",
                label=f"Mean: {derivative_errors.mean():.4f}")
    ax4.set_xlabel("Window Index")
    ax4.set_ylabel(f"Derivative Error ({deriv_unit})")
    ax4.set_title("Derivative Error per Window")
    ax4.legend(loc="best")

    # -- Panel 5: Training Residuals --
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.bar(np.arange(len(std_residuals)), std_residuals, alpha=0.7, color="#d62728")
    ax5.axhline(0, color="black", linewidth=1)
    ax5.axhline(2, color="red", linestyle="--", alpha=0.5)
    ax5.axhline(-2, color="red", linestyle="--", alpha=0.5)
    ax5.set_xlabel("Window Index")
    ax5.set_ylabel("Standardised Residual")
    ax5.set_title(f"Training Residuals (std={std_residuals.std():.2f})")

    # -- Panel 6: LOO Cross-Validation --
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.bar(np.arange(len(loo_z)), loo_z, alpha=0.7, color="#9467bd")
    ax6.axhline(0, color="black", linewidth=1)
    ax6.axhline(2, color="red", linestyle="--", alpha=0.5)
    ax6.axhline(-2, color="red", linestyle="--", alpha=0.5)
    ax6.set_xlabel("Window Index")
    ax6.set_ylabel("LOO Z-score")
    ax6.set_title(f"LOO Cross-Validation (std={loo_z.std():.2f})")

    # -- Panel 7: LOO Z-score Histogram --
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.hist(loo_z, bins=15, density=True, alpha=0.6, color="#9467bd", label="LOO z-scores")
    x_norm = np.linspace(-4, 4, 100)
    ax7.plot(x_norm, 1 / np.sqrt(2 * np.pi) * np.exp(-x_norm**2 / 2), "k--", linewidth=LINEWIDTH,
             label="N(0,1)")
    ax7.set_xlabel("Z-score")
    ax7.set_ylabel("Density")
    ax7.set_title("LOO Z-score Distribution")
    ax7.legend(loc="best")

    # -- Panel 8: Autocorrelation Time --
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.bar(np.arange(len(tau_ints)), tau_ints, alpha=0.7, color="#8c564b")
    ax8.axhline(tau_ints.mean(), color="red", linestyle="--",
                label=f"Mean: {tau_ints.mean():.1f}")
    ax8.set_xlabel("Window Index")
    ax8.set_ylabel("\u03c4_int")
    ax8.set_title("Autocorrelation Time per Window")
    ax8.legend(loc="best")

    # -- Panel 9: Summary Text --
    _panel_summary_text(fig.add_subplot(gs[2, 2]), results, barrier)

    title = "GPR Umbrella Integration"
    if output_prefix:
        title = f"{title}: {output_prefix}"
    fig.suptitle(title, fontsize=13, fontweight="bold")

    return fig
