#!/usr/bin/env python3
"""Upper bound of the photoelectron flux omitted by the model ([P1] Section 4).
Usage (repository root): python3 analysis/photoemission_bound.py MEAS_RUN_DIR
Reads exc_xt_1/2.dat (triplet/singlet excitation rate [m^-3 s^-1], N_G x N_XT), ioniz_xt.dat, info.txt, input.txt.
Assumptions (Donko2018 PSST 27 054001 §2.1-2.3, references in [P1]): 50 % of the singlet excitations go to
2^1P (58.4 nm photons); illustrative yield gamma_ph = 0.1. Bound (ours): every photon reaches a grid, half to each,
a photon striking a wire (fraction 1 - transparency) releases gamma_ph electrons; holes let photons through.
Compared with the ion- and metastable-induced secondary fluxes of info.txt [m^-2 s^-1, period means].
"""
import numpy as np, re, sys
run = sys.argv[1]
info = open(f"{run}/info.txt").read()
num = lambda l: float(re.search(re.escape(l) + r"\s*=\s*([-+0-9.eE]+)", info).group(1))
L, NG, f, W = num("Gap distance"), int(num("# of grid divisions")), num("Frequency"), num("Superparticle weight")
A = [float(l.split("#")[0].split("=")[1]) for l in open(f"{run}/input.txt") if l.split("#")[0].split("=")[0].strip()=="electrode_area_m2"][0]
dx = L/(NG-1); w = np.full(NG, dx); w[0]=w[-1]=dx/2
S = {k: float((np.loadtxt(f"{run}/exc_xt_{k}.dat").mean(axis=1)*w).sum()) for k in (1,2)}
ion = float((np.loadtxt(f"{run}/ioniz_xt.dat").mean(axis=1)*w).sum())
tp, tg = num("Grid electrodes: transparency pow / gnd"), float(re.search(r"transparency pow / gnd\s*=\s*[-+0-9.eE]+\s*/\s*([-+0-9.eE]+)", info).group(1))
ph = 0.5*S[2]                     # 2^1P per m^2 s
pe = 0.1*ph*(0.5*(1-tp)+0.5*(1-tg))
see_i = sum(num(f"SEE flux by {s} at {e}") for s in ("He+","He2+") for e in ("powered","grounded"))
m = re.search(r"Metastable SEE, powered / grounded\s*=\s*([-+0-9.eE]+)\s*/\s*([-+0-9.eE]+)", info)
see_m = (float(m.group(1))+float(m.group(2)))*W/A*f
m = re.search(r"Pooling pairs He\+ / He2\+\s*=\s*([-+0-9.eE]+)\s*/\s*([-+0-9.eE]+)", info)
pool = (float(m.group(1))+float(m.group(2)))*W/A*f
print(f"triplet exc {S[1]:.3e}, singlet exc {S[2]:.3e}, ground ioniz {ion:.3e}, pooling ions {pool:.3e} m^-2 s^-1")
print(f"2^1P {ph:.3e}; photoelectrons (gamma_ph 0.1, all photons to a grid, wires) {pe:.3e}")
print(f"ion SEE {see_i:.3e}, meta SEE {see_m:.3e}, total {see_i+see_m:.3e}")
print(f"photo/ion SEE {pe/see_i:.3f}, photo/all SEE {pe/(see_i+see_m):.3f}, gamma_ph for parity with ion SEE {0.1*see_i/pe:.2f}")
