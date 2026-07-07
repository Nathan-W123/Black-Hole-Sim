# 3D Schwarzschild Black Hole Simulator

A physically validated general-relativistic simulator: 3D timelike and null
geodesics around a Schwarzschild black hole, backward ray tracing from an
arbitrary camera, a Novikov–Thorne accretion disk with combined
gravitational + Doppler shifts, and a fully lensed composite render
(disk + shadow + secondary images + warped starfield).

Built on `numpy`, `scipy` (DOP853 via `solve_ivp`), `matplotlib`, `pandas`.

![composite](figures/composite.png)

*The flagship render: the disk's near side crosses in front of the shadow;
the far side appears twice — arched above the shadow and mirrored below it
(light bent over and under the hole); the thin photon ring hugs the shadow
edge; the starfield is lensed into circular arcs. The approaching (left)
limb is Doppler-boosted blue-white; the receding limb is dimmed and
reddened.*

More gallery figures (all reproducible, see below) live in `figures/`;
freshly generated outputs land in `output/` (gitignored).

| | |
|---|---|
| ![shadow](figures/shadow.png) | ![orbits](figures/orbits_3d.png) |
| ![montage](figures/inclination_montage.png) | ![deflection](figures/deflection.png) |

## Units and conventions

- Geometrized units **G = c = 1** with black hole mass **M = 1**, so the
  Schwarzschild radius is `Rs = 2M = 2`. All lengths are in units of M
  (1 Rs = 2 M-units), affine parameter in the same units (proper time for
  massive particles).
- Coordinates `(t, r, theta, phi)`, signature `(-, +, +, +)`:

  ```
  ds² = -f dt² + f⁻¹ dr² + r² dθ² + r² sin²θ dφ²,   f(r) = 1 - 2M/r
  ```

- Characteristic radii: horizon `2M`, photon sphere `3M`, ISCO `6M`,
  critical impact parameter `b_crit = 3√3 M ≈ 5.196M`.

## Physics formulation

Geodesics are integrated in **Hamiltonian first-order form** with state
`y = (t, r, θ, φ, p_r, p_θ)`. The exactly conserved momenta `E = -p_t` and
`L_z = p_φ` are parameters of the ODE system (they cannot drift), while the
genuinely dynamical invariants are monitored as accuracy diagnostics:

- total angular momentum `L² = p_θ² + L_z²/sin²θ` — the Schwarzschild
  equivalent of the Carter constant;
- the full angular-momentum vector `(L_x, L_y, L_z)` (orbital-plane normal);
- the Hamiltonian constraint `g^{μν} p_μ p_ν = -μ²` (μ = 1 timelike, 0 null).

This avoids the sign ambiguities of the `±√(effective potential)` form at
radial/polar turning points and makes θ a true dynamical degree of freedom —
nothing assumes planar motion. **Horizon handling:** integration stops via
a terminal `solve_ivp` event at `r = 2M(1 + 1e-4)`, safely outside the
coordinate singularity of the Schwarzschild chart, and the trajectory is
flagged `captured`; escape is a second terminal event. (This is the
"explicit event function" alternative to switching to Eddington–Finkelstein
coordinates; since captured rays render identically either way, the chart
interior is deliberately out of scope.)

**Backward ray tracing** exploits the static metric: the photon arriving at
the camera from a pixel direction traverses the same spatial curve as a
photon launched from the camera in that direction, so rays are integrated
forward from the camera through the static-observer tetrad. Time reversal
maps the traced photon's momentum `q` to the physical photon's momentum via
`p_t = q_t`, `p_i = -q_i` — so `E` is unchanged but **the physical `L_z` is
`-L_z(traced)`**, giving the disk redshift

```
g = ν_obs/ν_em = (E / √f(r_cam)) / (u^t (E + Ω L_z))
```

for disk matter on prograde circular geodesics with `Ω = √(M/r³)`,
`u^t = 1/√(1-3M/r)`. Face-on this reduces to the classic `√(1-3M/r)`.
Observed bolometric intensity scales as `g⁴`, observed color temperature as
`g·T` (Novikov–Thorne profile `T ∝ [(r_in/r)³(1-√(r_in/r))]^{1/4}`, peaking
at `49 r_in/36`).

The disk is opaque: a ray's *first* equatorial crossing inside
`[r_in, r_out]` claims the pixel; crossings outside the annulus are stepped
over and integration continues — this is what produces the **secondary
images** (the far side of the disk arched over/under the shadow, and the
wrapped photon-ring image of the entire annulus).

## Layout

```
blackhole/
  metric.py     metric components, effective potentials, r_h/r_ph/r_isco/b_crit,
                circular-orbit family (E, L, Ω)
  geodesic.py   Hamiltonian geodesic ODEs, tetrad initial conditions,
                solve_ivp integration with capture/escape events, Trajectory
                with conservation diagnostics
  raytrace.py   Camera (arbitrary r, θ, φ), per-pixel tracing and
                classification, b_crit bisection, deflection angle
  disk.py       Novikov–Thorne disk, circular-orbit kinematics, covariant
                redshift, pandas radial sweep, blackbody→RGB
  render.py     potentials/3D-orbit figures, shadow figure, starfield,
                tone-mapped composite
  analysis.py   pandas sweeps: deflection vs b, shadow metrics,
                inclination sweep
tests/          physics regression tests (pytest)
examples/       one runnable script per deliverable (01–06)
```

## Reproducing everything

```
pip install -r requirements.txt
python -m pytest tests/ -q          # all physics regression tests (~4 min)

python examples/01_potentials_and_orbits.py   # V_eff + 3D precessing orbits
python examples/02_validation.py              # analytic checks, printed table
python examples/03_shadow.py                  # shadow from an inclined camera (~7 min)
python examples/04_disk_profile.py            # NT disk pandas sweep + figure
python examples/05_composite.py               # flagship render (~15 min; --draft for fast)
python examples/06_inclination_sweep.py       # inclination + deflection sweeps (~25 min)
```

Outputs land in `output/`.

## Validation (all enforced by `tests/`)

| Check | Result |
|---|---|
| E, L_z conservation | exact by construction (ODE parameters); reconstructed from the trajectory to ~1e-5 |
| L², L-vector, Hamiltonian constraint drift | < 1e-8 over 5000M of proper time (typ. ~1e-10) |
| Orbital-plane conservation | tilted orbits match rigidly rotated equatorial orbits to 1e-7; plane normal constant to 1e-9 |
| ISCO | plunge boundary → 6M as the perturbing kick → 0 (kick^(2/3) scaling verified) |
| Photon sphere | tangential photon at 3M holds \|r-3\|<1e-3 for >2 windings (planar *and* tilted 60°), unstable both ways |
| Critical impact parameter | capture bisection → 5.196152423 (3√3 to 2e-12) |
| Weak-field bending | δ → 4M/b with residual bounded by the 15πM²/4b² second-order term (b = 20…1000) |
| Horizon | inward rays terminate at 2M(1+1e-4) flagged `captured`, never re-emerge; starting inside is rejected |
| Camera geometry | measured shadow edge = arcsin(b_crit √f/r) to 1e-6 at inclinations 5°–90°, circular in both image axes |
| Disk redshift | ray-traced face-on g = √(1-3M/r) to 1e-6; correct blueshift/redshift limb asymmetry near edge-on |
| NT profile | T = 0 at r_in, peak at 49 r_in/36 |

Notes on interpreting the sweeps: the *bare* shadow is inclination-independent
and circular (Schwarzschild has no spin to squash it) — what changes with
inclination is disk appearance: the foreground disk occludes part of the
shadow near edge-on, the far side appears as an arch over the shadow, and the
Doppler range (max/min g) widens dramatically.

## Numerical parameters worth knowing

- `geodesic.integrate(..., rtol, atol)`: physics tests run at 1e-10/1e-12;
  image rendering at 1e-7/1e-9 (per-pixel classification is insensitive).
- `geodesic.HORIZON_EPS = 1e-4`: fractional capture margin above 2M.
- Deflection angles from finite start radius `r0 = 1e6 M` include the
  flat-space asymptote correction `arcsin(b/r0)` on both legs.
- Renders are embarrassingly parallel per pixel but run single-threaded
  (~5–8 ms/ray); resolution is the knob, correctness was the priority.
