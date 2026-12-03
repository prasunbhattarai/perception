"""nd_math_mechanics (3 Dec 2026) -- friction slaving, force budget, bending length (MATHEMATICAL_ANALYSIS.md s.7).

All inputs are PUBLISHED values recorded in physics_mechanics.md / physics_simulators_round2.md, or ASSUMED (marked):
  cotton fabric-on-fabric mus 0.57-1.14, muk 0.12-0.72 (Sular et al. 2013, wovens, 118 Pa)
  areal density rho_A 0.14-0.23 kg/m^2 (Ijaz et al. 2023: jersey 137-229 g/m^2)
  KES bending rigidity B: single jersey 0.0066 gf cm^2/cm (fibre2fashion table), patent range 0.002-0.05
  VR-Garment Obi: mus 1.0, muk 0.6 (repo asset); gravity -3 during loading, -9.81 after (verification note)
  ASSUMED: flap 10 x 10 cm, pinch normal force 1 N, minimum-jerk hand move D = 0.4 m in T = 1 s or 0.5 s,
  dataset 10 fps (VR-Folding supplement A.2), particle spacing 4.1 cm.
Usage: .venv/Scripts/python.exe -I studies/nd_math_mechanics.py      Writes no files.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GF_CM2_PER_CM = 9.81e-3 * 1e-4 / 1e-2      # 1 gf cm^2/cm in N m


def main():
    # 1. inertial slaving: a flap on a layer accelerated horizontally at a sticks if a < mus (g + a_z)
    print("1. horizontal-acceleration limit a_max = mus * g (a_z = 0):")
    for g in (9.81, 3.0):
        for mus in (0.57, 0.6, 1.0, 1.14):
            print(f"   g={g:5.2f} mus={mus:.2f}: a_max = {mus*g:5.2f} m/s^2")
    # minimum-jerk peak acceleration: x(t) = D (10 s^3 - 15 s^4 + 6 s^5), s = t/T; peak |x''| = (10/sqrt(3)) D/T^2
    s = np.linspace(0, 1, 100001); acc = (60 * s - 180 * s ** 2 + 120 * s ** 3)
    k = np.abs(acc).max()
    for D, T in ((0.4, 1.0), (0.4, 0.5), (0.3, 1.5)):
        print(f"   minimum-jerk move {D} m in {T} s: peak acceleration {k*D/T**2:.2f} m/s^2 (coefficient {k:.3f})")
    # 2. tilt
    print("2. tilt limit theta_max = arctan(mus):", {m: round(float(np.degrees(np.arctan(m))), 1) for m in (0.57, 0.6, 1.0, 1.14)})
    # 3. force budget for a buried 10 x 10 cm flap with one layer above (normal load = weight of flap + cover)
    A = 0.01
    for rhoA in (0.14, 0.18, 0.23):
        for g in (9.81, 3.0):
            N = 2 * rhoA * g * A
            print(f"3. rho_A={rhoA} g={g}: normal load on the flap's lower face {N*1e3:.1f} mN; static friction "
                  f"(mus 0.6 / 1.0) {0.6*N*1e3:.1f} / {1.0*N*1e3:.1f} mN = {0.6*N/9.81e-3:.2f} / {1.0*N/9.81e-3:.2f} gram-force")
    print("   gripper pinch 1 N (ASSUMED), mus 0.6: shear capacity per interface 600 mN")
    # 4. bending length c = (B / (rho_A g))^(1/3)
    print("4. bending length c = (B/(rho_A g))^(1/3):")
    for Bg in (0.002, 0.0066, 0.0162, 0.05):
        B = Bg * GF_CM2_PER_CM
        for rhoA in (0.14, 0.18, 0.23):
            c = (B / (rhoA * 9.81)) ** (1 / 3)
            print(f"   B={Bg:.4f} gf cm^2/cm = {B:.2e} N m, rho_A={rhoA}: c = {100*c:.2f} cm = {c/0.041:.2f} spacings")
    # 5. Euler buckling load per unit width of a strip of length L vs friction per width under one layer
    L = 0.041
    for Bg in (0.0066, 0.05):
        B = Bg * GF_CM2_PER_CM
        Pcr = np.pi ** 2 * B / L ** 2
        F = 0.6 * 0.18 * 9.81 * L
        print(f"5. B={Bg}: buckling load per width pi^2 B/L^2 = {Pcr*1e3:.2f} mN/m vs friction per width mus rho_A g L = "
              f"{F*1e3:.1f} mN/m  -> friction/buckling = {F/Pcr:.1f}")
    # 6. N6 bins vs the slaving predictions
    sl = json.load(open(os.path.join(ROOT, "studies", "results", "nd_slip_acc.json")))
    print("6. N6 measured slip ratio by hand-acceleration bin (assumed 10 fps):")
    for b in sl["bins"]:
        print(f"   {b['acc_lo']:5.2f}-{b['acc_hi']:5.2f} m/s^2 (n {b['n']:6d}): median {b['slip_ratio_median']:.3f} "
              f"(p25 {b['slip_ratio_p25']:.2f}, p75 {b['slip_ratio_p75']:.2f})")
    meds = [b["slip_ratio_median"] for b in sl["bins"]]
    print(f"   change from lowest to highest bin: {meds[-1]-meds[0]:+.3f} (friction-limited prediction: rise from <0.4 to >0.8)")
    # share of samples above the Obi slip threshold for g = 3 and g = 9.81 (mus 1.0)
    tot = sl["n"]   # the first two quantile bins share the zero-acceleration samples, so bin counts overlap
    above3 = sum(b["n"] for b in sl["bins"] if b["acc_lo"] >= 3.29)
    print(f"   samples in bins above ~3.3 m/s^2 (would slip if g = 3, mus = 1): {above3/tot:.2f}; above 9.81: <= {sl['bins'][-1]['n']/tot:.2f} (top bin spans 4.4-14.6)")
    # 7. what an 8-particle pin is in tracked particles
    print(f"7. Obi blueprint 1700 particles / 225 tracked = {1700/225:.2f} mesh particles per tracked particle; 8 pinned = {8/(1700/225):.2f} tracked")


if __name__ == "__main__":
    main()
