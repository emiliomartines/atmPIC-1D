#!/usr/bin/env python3
"""Figures for paper 1 (code paper, Plasma/MDPI), Section 3.1 Verification.

Usage:
    python3 analysis/paper1_figs.py [OUTDIR]     (default: papers/paper1_code/manuscript/figures)

Writes, as PDF (for LaTeX) and PNG (for viewing):
  fig_turner  Turner et al. 2013 benchmark, cases 1-4, `collision_scheme = null` runs:
              time-averaged n_i and n_e against the benchmark means (top), and
              z = (n_i - nbar_i)/sigma_pop,i (bottom), with Turner's X^2 per case.
  fig_swarm   He, 1 atm, 300 K, swarm tests 1-300 Td: (a) PIC dt -> 0 extrapolation q0 minus
              the exact Monte Carlo (MC), (b) BOLSIG+ (two-term) minus the MC; relative, in %.
  fig_scaling Section 3.2 Performance: (a) thread scaling of the 1 atm deck (1601 points, recombination on,
              cycle-117 state, ~7e5 particles), speed-up over 1 thread, medians and min-max of 3 runs;
              (b) time per step with recombination off/on, 128 threads on 64 cores (alternating pairs).
              Sources: runs/scaling_sweep.log and runs/sweep_recoff_then_recomb.log (2026-11-08; per-run logs
              in runs/2026-11-08_scaling_1601, _recon, _recoff; time per step over steps 2000-27000 from
              analysis/scaling_sweep.py --one).
And a LaTeX table body, tab_dterror.tex: dt error a*dt/q0 [%] at nu_max*dt = 0.05.

Sources (run directories of the development machine; paths are examples):
  Turner runs: runs/2026-10-18_turner_case1_null_s1001, _case2_null, _case3_null, _case4_null;
               reference data/turner_benchmark_results.dat (Turner 2013 supplement).
  Swarm:       runs/2026-10-24_swarm_grid_compare_pooled/swarm_compare_results.txt
               (analysis/swarm_compare.py with --mc and --bolsig, pooled SEs; MC runs
               runs/2026-10-22_mc_swarm_*Td, BOLSIG+ runs/2026-10-22_bolsig_he_1atm_grid).
Units: SI inside; axes state the scaled units. Colours: reference categorical palette slots 1-5
(same order as analysis/swarm_compare.py), markers as a second encoding (print, CVD).
"""
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "papers/paper1_code/manuscript/figures"
REF = ROOT / "data/turner_benchmark_results.dat"
TURNER_RUNS = {1: "2026-10-18_turner_case1_null_s1001", 2: "2026-10-18_turner_case2_null",
               3: "2026-10-18_turner_case3_null", 4: "2026-10-18_turner_case4_null"}
SWARM = ROOT / "runs/2026-10-24_swarm_grid_compare_pooled/swarm_compare_results.txt"

SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # palette slots 1-5
INK, MUTED, GRID, BAND = "#0b0b0b", "#555555", "#e3e3e3", "#d9d9d9"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def read_ref(case):
    rows, cur = [], None
    for line in REF.read_text().splitlines():
        m = re.match(r"#\s*Case\s+(\d+)", line)
        if m:
            cur = int(m.group(1))
            continue
        if cur == case and line.strip() and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def fig_turner():
    fig, axs = plt.subplots(2, 4, figsize=(5.3, 3.1), sharex="col",
                            gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.08, wspace=0.42))
    for k, case in enumerate((1, 2, 3, 4)):
        ref = read_ref(case)
        d = np.loadtxt(ROOT / "runs" / TURNER_RUNS[case] / "density.dat")
        x = d[:, 0] * 100.0                       # cm
        ne, ni = d[:, 1], d[:, 2]
        ne_r, ni_r, ni_sd = ref[:, 1], ref[:, 4], ref[:, 6]
        z = (ni - ni_r) / ni_sd
        x2 = float(np.sum(z ** 2))
        scale = 1e14 if ni_r.max() < 1e15 else 1e15
        ax = axs[0, k]
        step = max(1, len(x) // 32)
        ax.plot(x[::step], ni_r[::step] / scale, "o", ms=2.6, mfc="none", mec=INK, mew=0.6,
                label="benchmark" if k == 0 else None, zorder=3)
        ax.plot(x[::step], ne_r[::step] / scale, "o", ms=2.6, mfc="none", mec=INK, mew=0.6, zorder=3)
        ax.plot(x, ni / scale, color=SLOT[1], label=r"$n_\mathrm{i}$, this code" if k == 0 else None)
        ax.plot(x, ne / scale, color=SLOT[0], label=r"$n_\mathrm{e}$, this code" if k == 0 else None)
        ax.set_title(rf"case {case}" + "\n" + rf"[$10^{{{int(np.log10(scale))}}}$ m$^{{-3}}$]", color=INK, pad=3, fontsize=7.5)
        if k == 0:
            ax.set_ylabel("density")
        ax.set_ylim(0, None)
        style(ax)
        ax2 = axs[1, k]
        ax2.axhspan(-2, 2, color=BAND, lw=0, zorder=0)
        ax2.plot(x, z, color=SLOT[1], lw=0.7)
        ax2.set_ylim(-4.5, 4.5)
        ax2.set_yticks([-4, -2, 0, 2, 4])
        ax2.text(0.97, 0.06, rf"$X^2$ = {x2:.0f}", transform=ax2.transAxes, ha="right",
                 va="bottom", fontsize=6.5, color=INK)
        ax2.set_xlabel(r"$x$ [cm]")
        if k == 0:
            ax2.set_ylabel(r"$z_\mathrm{i}$")
        style(ax2)
        print(f"Turner case {case}: X2 = {x2:.1f} over {len(x)} points")
    axs[0, 0].legend(loc="upper center", bbox_to_anchor=(2.4, 1.42), ncol=3)
    save(fig, "fig_turner")


QUANT = [("mean energy [eV]", r"$\langle\varepsilon\rangle$", "o"),
         ("W_disp [m/s]", r"$W$", "s"),
         ("k elastic, expected [m^3/s]", r"$k_\mathrm{el}$", "^"),
         ("k exc 19.82 eV, expected [m^3/s]", r"$k_\mathrm{ex}$ (triplet)", "D"),
         ("k ionization, expected [m^3/s]", r"$k_\mathrm{iz}$", "v")]


def read_swarm():
    """{(EN, scheme): {quantity: dict(q0, se, mc, rel, z, bol, err05)}} from the convergence blocks."""
    out, key = {}, None
    for line in SWARM.read_text().splitlines():
        m = re.match(r"== Convergence in dt, E/N = (\S+) Td, (\S+):", line)
        if m:
            key = (float(m.group(1)), m.group(2))
            out[key] = {}
            continue
        if line.startswith("=="):
            key = None
            continue
        if key is None:
            continue
        for name, _, _ in QUANT + [("k elastic, counted [m^3/s]", 0, 0), ("k exc 20.61 eV, expected [m^3/s]", 0, 0),
                                   ("k exc 19.82 eV, counted [m^3/s]", 0, 0), ("k exc 20.61 eV, counted [m^3/s]", 0, 0),
                                   ("k ionization, counted [m^3/s]", 0, 0)]:
            if line.strip().startswith(name):
                f = line[len(line) - len(line.lstrip()) + len(name):].split()
                num = lambda t: float("nan") if t == "n/a" else float(t)  # noqa: E731
                v = dict(q0=num(f[0]), se=num(f[1]), mc=num(f[2]), rel=num(f[3]), z=num(f[4]),
                         bol=num(f[5]), err05=num(f[-2]))
                out[key][name] = v
    return out


def fig_swarm(data):
    fig, axs = plt.subplots(1, 2, figsize=(5.3, 2.5), gridspec_kw=dict(wspace=0.3))
    ens = sorted({k[0] for k in data})
    for j, (name, label, mk) in enumerate(QUANT):
        en, d, e, enb, b = [], [], [], [], []
        for E in ens:
            v = data.get((E, "null"), {}).get(name)
            if v is None or not np.isfinite(v["mc"]) or v["mc"] == 0:
                continue
            # (b): BOLSIG+ - MC; SE of the difference <= 0.05 % except 5 Td excitation (+-4-8 %, omitted)
            # and 10 Td ionization (+-0.9 %, kept): [P1]
            if not (E == 5 and "exc" in name):
                enb.append(E)
                b.append(100.0 * (v["bol"] - v["mc"]) / v["mc"])
            if v["z"] == 0 or abs(v["rel"] / v["z"]) > 1.0:   # SE of the difference > 1 %: omitted
                print(f"omitted from fig_swarm: {E:g} Td {name}: {v['rel']:+.2f} % +- {abs(v['rel'] / v['z']) if v['z'] else float('nan'):.2f} %")
                continue
            en.append(E)
            d.append(v["rel"])
            e.append(abs(v["rel"] / v["z"]) if v["z"] != 0 else np.nan)
        off = 1.0 + 0.035 * (j - 2)                        # small horizontal offset per quantity
        en = np.array(en) * off
        enb = np.array(enb) * off
        axs[0].errorbar(en, d, yerr=e, fmt=mk, ms=4, color=SLOT[j], mfc=SLOT[j], mec="white", mew=0.5,
                        elinewidth=0.8, capsize=0, lw=0, label=label)
        axs[1].plot(enb, b, marker=mk, ms=4, color=SLOT[j], mec="white", mew=0.5, lw=1.0, label=label)
    axs[0].axhspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    axs[0].set_ylim(-0.6, 1.0)
    axs[0].set_ylabel(r"$(q_0 - q_\mathrm{MC})/q_\mathrm{MC}$ [%]")
    axs[0].set_title("(a) PIC/MCC ($\\Delta t \\to 0$) vs exact MC", color=INK, loc="left", pad=3)
    axs[1].axhline(0, color=MUTED, lw=0.6)
    axs[1].set_ylabel(r"$(q_\mathrm{BOLSIG+} - q_\mathrm{MC})/q_\mathrm{MC}$ [%]")
    axs[1].set_title("(b) BOLSIG+ (two-term) vs exact MC", color=INK, loc="left", pad=3)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel(r"$E/N$ [Td]")
        ax.set_xticks([1, 3, 10, 30, 100, 300])
        ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
        style(ax)
    axs[1].legend(loc="lower left", ncol=2)
    save(fig, "fig_swarm")
    # off-scale points in (a), for the caption
    for (E, s), q in sorted(data.items()):
        if s != "null":
            continue
        for name, label, _ in QUANT:
            v = q.get(name)
            if v and abs(v["rel"]) > 1.0:
                print(f"off-scale in (a): {E:g} Td {name}: {v['rel']:+.2f} % (z {v['z']:+.2f})")


def tab_dterror(data):
    cols = [("mean energy [eV]", r"$\langle\varepsilon\rangle$"), ("W_disp [m/s]", r"$W$"),
            ("k elastic, counted [m^3/s]", r"$k_\mathrm{el}$"),
            ("k exc 19.82 eV, counted [m^3/s]", r"$k_\mathrm{ex}^\mathrm{t}$"),
            ("k exc 20.61 eV, counted [m^3/s]", r"$k_\mathrm{ex}^\mathrm{s}$"),
            ("k ionization, counted [m^3/s]", r"$k_\mathrm{iz}$")]
    lines = []
    for (E, s) in sorted(data):
        q = data[(E, s)]
        cells = []
        for name, _ in cols:
            v = q.get(name)
            ok = v is not None and np.isfinite(v["mc"]) and v["mc"] != 0 and abs(v["rel"] / v["z"] if v["z"] else 1e9) < 2.0
            cells.append(f"${v['err05']:+.2f}$" if ok else "--")
        tag = "" if s == "null" else r"$^{\dagger}$"
        lines.append(f"{E:g}{tag} & " + " & ".join(cells) + r" \\")
    head = "$E/N$ [Td] & " + " & ".join(c for _, c in cols) + r" \\"
    (OUT / "tab_dterror.tex").write_text("% generated by analysis/paper1_figs.py; columns: " + head + "\n"
                                         + "\n".join(lines) + "\n")
    print("\n".join(lines))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


AR_RUN = ROOT / "runs/2026-10-15_edupic_ar_ref"
FIG12 = ROOT / "analysis/data/donko2021_fig12_eepf.csv"     # digitized, log10 f in column 2
FIG13 = ROOT / "analysis/data/donko2021_fig13_ifedf.csv"    # digitized, F in column 2


def fig_s_ar():
    """Supplementary Figure S1: Ar reference (eduPIC paper, Donko 2021, Figs 12-13), run 2026-10-15_edupic_ar_ref."""
    fig, axs = plt.subplots(1, 2, figsize=(5.3, 2.3), gridspec_kw=dict(wspace=0.32))
    e = np.loadtxt(AR_RUN / "eepf.dat")
    dg = np.loadtxt(FIG12, delimiter=",")
    axs[0].semilogy(e[:, 0], np.where(e[:, 1] > 0, e[:, 1], np.nan), color=SLOT[0], label="this code")
    axs[0].semilogy(dg[:, 0], 10 ** dg[:, 1], color=INK, lw=0.9, ls="--", label="Donk\u00f3 et al., Fig. 12")
    axs[0].set(xlim=(0, 50), ylim=(1e-9, 3), xlabel=r"$\varepsilon$ [eV]", ylabel=r"EEPF [eV$^{-3/2}$]")
    axs[0].set_title("(a) EEPF, discharge centre", loc="left", color=INK, pad=3)
    f = np.loadtxt(AR_RUN / "ifed.dat")
    d13 = np.loadtxt(FIG13, delimiter=",")
    axs[1].plot(f[:, 0], f[:, 1], color=SLOT[0], label="this code")
    axs[1].plot(d13[:, 0], d13[:, 1], color=INK, lw=0.9, ls="--", label="Donk\u00f3 et al., Fig. 13")
    axs[1].set(xlim=(0, 130), ylim=(0, None), xlabel=r"$\varepsilon$ [eV]", ylabel=r"IFEDF [eV$^{-1}$]")
    axs[1].set_title("(b) Ar$^+$ IFEDF, powered electrode", loc="left", color=INK, pad=3)
    for ax in axs:
        style(ax)
    axs[1].legend(loc="upper right")
    save(fig, "figS_ar")


SWEEP_LOGS = [ROOT / "runs/scaling_sweep.log", ROOT / "runs/sweep_recoff_then_recomb.log"]


def read_sweep():
    """Time per step [us] per (label, deck, threads) from the 2026-11-08 sweep driver logs."""
    pat = re.compile(r"run (\S+) (?:(rec\w+) )?r(\d) \((\d+) threads.*?\): ([\d.]+) us/step")
    t = {}
    for f in SWEEP_LOGS:
        for line in open(f):
            if not line.startswith("2026-11-08"):
                continue
            m = pat.search(line)
            if m:
                t.setdefault((m[1], m[2] or "recon", int(m[4])), []).append(float(m[5]))
    return t


def fig_scaling():
    t = read_sweep()
    med = lambda v: float(np.median(v))  # noqa: E731
    t1 = med(t[("1", "recon", 1)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 2.5), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.38))

    def series(keys):
        x, y, lo, hi = [], [], [], []
        for lab, n in keys:
            v = t[(lab, "recon", n)]
            s = t1 / np.array(v)
            x.append(n); y.append(t1 / med(v)); lo.append(t1 / med(v) - s.min()); hi.append(s.max() - t1 / med(v))
        return x, y, [lo, hi]

    a.plot([1, 256], [1, 256], color=MUTED, lw=0.8, ls="--")
    a.text(160, 215, "ideal", color=MUTED, fontsize=6.5, rotation=36)
    x, y, e = series([("1", 1), ("2", 2), ("4", 4), ("8", 8), ("16", 16), ("32", 32), ("64", 64), ("128pc", 128)])
    a.errorbar(x, y, yerr=e, color=SLOT[0], marker="o", ms=3.5, capsize=2, label="1 thread per core, 1 socket")
    x, y, e = series([("256pc", 256)])
    a.errorbar(x, y, yerr=e, color=SLOT[2], marker="s", ms=4, lw=0, elinewidth=1.2, capsize=2,
               label="1 thread per core, 2 sockets")
    x, y, e = series([("128ht", 128), ("256ht", 256)])
    a.errorbar(x, y, yerr=e, color=SLOT[1], marker="^", ms=4, lw=0, elinewidth=1.2, capsize=2,
               label="2 threads per core, 1 socket")
    a.set_xscale("log", base=2); a.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    a.set_xticks(ticks); a.set_xticklabels(ticks); a.set_yticks(ticks[:8]); a.set_yticklabels(ticks[:8])
    a.set(xlim=(0.8, 330), ylim=(0.8, 300), xlabel="threads", ylabel="speed-up")
    a.set_title(f"(a) 1 thread: {t1 / 1e3:.1f} ms per step", loc="left", color=INK, pad=3)
    a.legend(loc="upper left", handlelength=1.5)
    on, off = t[("128ht", "recon", 128)][-3:], t[("128ht", "recoff", 128)]
    for i, (v, lab, c) in enumerate([(off, "recombination off", SLOT[3]), (on, "recombination on", SLOT[0])]):
        for r, q in enumerate(v):
            b.bar(r * 2.6 + i, q, width=0.9, color=c, label=lab if r == 0 else None)
    b.set_xticks([0.5, 3.1, 5.7]); b.set_xticklabels(["pair 1", "pair 2", "pair 3"])
    b.set(ylim=(0, 800), ylabel=r"time per step [$\mu$s]")
    b.set_title("(b) 128 threads, 64 cores", loc="left", color=INK, pad=3)
    b.legend(loc="upper right")
    for ax in (a, b):
        style(ax)
    save(fig, "fig_scaling")


if __name__ == "__main__":
    fig_turner()
    d = read_swarm()
    fig_swarm(d)
    tab_dterror(d)
    fig_s_ar()
    fig_scaling()
