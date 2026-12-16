//-------------------------------------------------------------------//
//         eduPIC : educational 1d3v PIC/MCC simulation code         //
//           version 1.0, release date: March 16, 2021               //
//                       :) Share & enjoy :)                         //
//-------------------------------------------------------------------//
// When you use this code, you are required to acknowledge the       //
// authors by citing the paper:                                      //
// Z. Donko, A. Derzsi, M. Vass, B. Horvath, S. Wilczek              //
// B. Hartmann, P. Hartmann:                                         //
// "eduPIC: an introductory particle based  code for radio-frequency //
// plasma simulation"                                                //
// Plasma Sources Science and Technology, vol 30, pp. 095017 (2021)  //
//-------------------------------------------------------------------//
// Disclaimer: The eduPIC (educational Particle-in-Cell/Monte Carlo  //
// Collisions simulation code), Copyright (C) 2021                   //
// Zoltan Donko et al. is free software: you can redistribute it     //
// and/or modify it under the terms of the GNU General Public License//
// as published by the Free Software Foundation, version 3.          //
// This program is distributed in the hope that it will be useful,   //
// but WITHOUT ANY WARRANTY; without even the implied warranty of    //
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU  //
// General Public License for more details at                        //
// https://www.gnu.org/licenses/gpl-3.0.html.                        //
//-------------------------------------------------------------------//
// [P1] in the comments: E. Martines, A Parallel 1D PIC/MCC Code    //
// for Radio-Frequency Helium Discharges at Atmospheric Pressure,   //
// Plasma (MDPI), submitted; with the section numbers of that paper //
// MODIFIED VERSION (GPL v3 section 5a). Changes with respect to     //
// upstream eduPIC 1.0 (commit 3205072, kept unmodified in           //
// src/upstream/eduPIC.cpp), from 2026-10-18 (last update            //
// 2026-12-16), E. Martines, with Claude Code (Anthropic):          //
//  - run parameters read at run time from 'input.txt'               //
//  - gas selected at run time ('gas' key); gas = list of electron   //
//    processes + list of ion species (each with its own mass, cross //
//    sections and subcycling); Ar built in (upstream formulas)      //
//  - optional fixed random seed ('seed' key)                        //
//  - new restart-file format with a header (gas, species, gap)      //
//  - gas = He: e-He cross sections from an LXCat file, He+ - He     //
//    isotropic/backward cross sections from a table file;           //
//    ionization energy sharing 'opal' (upstream) or                 //
//    'equal_isotropic' (Turner et al. 2013 benchmark)               //
//  - optional Maxwellian initial velocities (init_Te_K, init_Ti_K)  //
//  - diagnostics saved even if a stability condition is violated    //
//  - bug fix: dangling reference to the electron velocity in        //
//    collision_electron when an ionization reallocates vx_e etc.    //
//  - optional null-collision scheme (collision_scheme = null)       //
//  - optional per_particle_screened scheme (2026-10-24): electrons  //
//    as per_particle, energy computed only below the null bound     //
//  - optional thermal targets in electron collisions (2026-10-24,   //
//    electron_targets = thermal; null and screened schemes only)    //
//  - swarm mode (mode = swarm, './atmPIC1D swarm', 2026-10-19):     //
//    uniform field, no walls, electron collisions through the same  //
//    collide_electrons as the discharge mode                        //
//  - optional counter-based generator (rng = philox, 2026-10-24)    //
//    with OpenMP threads; output independent of the thread count;   //
//    rng = mt19937 (default) keeps the serial code path             //
//  - optional grid electrodes (stage D, 2026-10-25, rng = philox    //
//    only): transparency, ion-induced secondary electrons, elastic  //
//    electron reflection; defaults: absorbing electrodes (upstream) //
//  - optional current drive (2026-10-26, rng = philox only): ideal  //
//    RF current source, electrode surface charge as the boundary    //
//    condition, optional DC choke to ground, optional power control //
//    of the current amplitude; per-cycle power/current log          //
//  - fixed-point charge deposition with rng = philox (2026-10-25):  //
//    cell fractions in units of 2^-32, int64 sums, exact and        //
//    independent of the thread count; one OpenMP region per cycle   //
//  - optional keys xt_time_bins, ion_collision_check (2026-10-25)   //
//  - optional excitation-rate diagnostic (excitation_xt, 2026-10-28)//
//  - optional He2+ species and He+ + 2He -> He2+ + He conversion    //
//    (stage C, 2026-10-31, rng = philox only): constant-frequency   //
//    He2+ - He collisions scaled to the measured mobility           //
//    (he2_mobility_K0_cm2_Vs), ion swarm mode for tests             //
//  - optional metastables He* and He2* (stage E, 2026-10-31,        //
//    metastables = on): 1D diffusion-reaction fluids sourced by the //
//    MCC excitations, pooling ionization, superelastic and stepwise //
//    electron collisions, metastable-induced secondary electrons,   //
//    accelerated spin-up (meta_accel), metastable outputs/restart   //
//  - optional gas-flow advection of the metastables                 //
//    (meta_gas_velocity_m_s, 2026-11-02), XT metastable densities   //
//    and metastable fluxes in info.txt; test mode metamarch         //
//  - optional He2+ volume recombination (recombination = on,       //
//    2026-11-08) with an XT map of the recombination rate          //
//  - name of the extended code: atmPIC-1D (2026-11-01); file and   //
//    binary renamed atmPIC1D for the public release v1.0           //
// With gas = Ar and the upstream parameters the arithmetic is       //
// unchanged: same seed -> identical results to upstream with its    //
// particle vectors pre-allocated (tests/regression_ar.sh --reserve) //
// Full history: git log of this repository.                         //
//-------------------------------------------------------------------//



#include <random>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <iterator>
#include <array>
#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include <numeric>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#else
#pragma GCC diagnostic ignored "-Wunknown-pragmas"       // built without -fopenmp: the omp pragmas are ignored (serial)
#endif

using namespace std;

// constants

const double     PI             = 3.141592653589793;      // mathematical constant Pi
const double     TWO_PI         = 2.0 * PI;               // two times Pi
const double     E_CHARGE       = 1.60217662e-19;         // electron charge [C]
const double     EV_TO_J        = E_CHARGE;               // eV <-> Joule conversion factor
const double     E_MASS         = 9.10938356e-31;         // mass of electron [kg]
const double     AR_MASS        = 6.63352090e-26;         // mass of argon atom [kg]
const double     AMU            = 1.66053906660e-27;      // atomic mass unit [kg] (CODATA 2018)
const double     HE_MASS        = 4.002602 * AMU;         // mass of helium atom [kg] (default; 'atom_mass_kg' overrides)
const double     K_BOLTZMANN    = 1.38064852e-23;         // Boltzmann's constant [J/K]
const double     EPSILON0       = 8.85418781e-12;         // permittivity of free space [F/m]

// simulation parameters: read from 'input.txt' at run time (see read_input)

string     GAS_NAME;                                      // background gas (key 'gas')
int        N_G;                                           // number of grid points, including both electrodes
int        N_T;                                           // time steps within an RF period
double     FREQUENCY;                                     // driving frequency [Hz]
double     VOLTAGE;                                       // voltage amplitude [V]
double     L;                                             // electrode gap [m]
double     PRESSURE;                                      // gas pressure [Pa]
double     TEMPERATURE;                                   // background gas temperature [K]
double     WEIGHT;                                        // weight of superparticles
double     ELECTRODE_AREA;                                // (fictive) electrode area [m^2]
int        N_INIT;                                        // number of initial electrons and ions
double     INIT_TE = 0.0;                                 // initial electron temperature [K] (optional key init_Te_K; 0: at rest, as upstream)
double     INIT_TI = 0.0;                                 // initial ion temperature [K] (optional key init_Ti_K; 0: at rest, as upstream)

// swarm mode (key mode = swarm, run with './atmPIC1D swarm'): electrons in a uniform constant field, no walls,
// no space charge, ions discarded; see run_swarm and [P1] Section 3.1

bool       SWARM_MODE = false;
double     SWARM_EN_TD;                                   // reduced field E/N [Td] (1 Td = 1e-21 V m^2)
long long  SWARM_N_E;                                     // initial and target number of electrons
long long  SWARM_RELAX_STEPS;                             // time steps before the measurement
long long  SWARM_MEASURE_STEPS;                           // time steps of the measurement
int        SWARM_BLOCKS;                                  // measurement blocks (for the standard errors)
string     SWARM_IONS;                                    // ion swarm (stage C tests): starting species (key swarm_ions);
                                                          // empty: electron swarm. swarm_n_ions replaces swarm_n_e

// additional (derived) constants, set by read_input

double     PERIOD;                                        // RF period length [s]
double     DT_E;                                          // electron time step [s]
double     DX;                                            // spatial grid division [m]
double     INV_DX;                                        // inverse of spatial grid size [1/m]
double     GAS_DENSITY;                                   // background gas density [1/m^3]
double     OMEGA;                                         // angular frequency [rad/s]

// random seed: 'seed' key (optional); the generator is seeded with SEED + cycles_done at every start

bool       SEED_GIVEN = false;
uint32_t   SEED       = 0;

// random number generator (optional key rng, 2026-10-24):
//  mt19937 (default): one global Mersenne Twister, serial code path (upstream draw order)
//  philox: counter-based Philox4x64-10; each draw is a function of (key, particle index, step, purpose, draw
//  number), so particles are independent and the per-step loops run on OpenMP threads. Discharge mode
//  (do_one_cycle_philox, 2026-10-25): one parallel region per RF cycle, one contiguous particle range per
//  thread, fixed-point (exact, order-independent) deposition; swarm mode: loops in fixed chunks of CHUNK
//  particles with partial sums combined in chunk order (as the measurement sums of discharge mode). Either
//  way the output does not depend on the number of threads. The key is the seed (not seed + cycles_done):
//  the step number already differs between cycles, so a run continued in pieces equals one long run.
//  All particle loops use schedule(static) or fixed ranges, so a thread handles the same particles in every
//  loop and step and finds them in its own cache ([P1] Section 3.2).

bool       USE_PHILOX = false;
uint64_t   PHILOX_KEY[2] = {0, 0};                       // {seed, PHILOX_KEY1}
const uint64_t PHILOX_KEY1 = 0x6564755049432d31ULL;       // fixed second key word ("eduPIC-1")
uint64_t   STEP_ID = 0;                                   // electron time steps from the start of the simulation (swarm: step)
const size_t CHUNK = 1024;                                // particles per chunk (fixes the summation order; do not change lightly)
enum PhiloxPurpose : uint64_t { PH_E_COLL = 1, PH_SWARM_POP = 2, PH_E_BOUND = 3, PH_ION_COLL = 16, PH_ION_BOUND = 32,
                                 PH_ION_CONV = 48 };
                                                          // ion species j: PH_ION_COLL + j, PH_ION_BOUND + j (j < 16);
                                                          // PH_ION_CONV: He+ -> He2+ conversion (stage C, 2026-10-31)

// stage C (2026-10-31, [P1] Section 2.4): He+ + 2He -> He2+ + He, He2+ with Langevin collisions

bool       HE2_CONV   = false;                            // key he2_conversion = on (gas He, rng = philox)
double     K_CONV     = 1.1e-43;                          // conversion rate coefficient [m^6/s] (key k_conv_m6_s; default
                                                          // Donko 2018 / Golubovskii 2003)
int        CONV_EVERY = 0;                                // conversion tested at the end of steps t with (t+1) % CONV_EVERY == 0,
                                                          // CONV_EVERY = ion_subcycles.He2+ (both species deposited at t+1)
double     P_CONV     = 0;                                // conversion probability per test, 1 - exp(-K_CONV N^2 CONV_EVERY DT_E)
unsigned long long N_CONV = 0;                            // conversions in this run
unsigned long long N_CONV_TESTED = 0;                     // He+ tested for conversion in this run (diagnostic)

// electron and ion cross sections

const int        CS_RANGES      = 1000000;                // number of entries in cross section arrays
const double     DE_CS          = 0.001;                  // energy division in cross section arrays [eV]
using cross_section = vector<float>;                      // cross section array (CS_RANGES entries) [m^2]

enum class EProcType { ELASTIC, EXCITATION, IONIZATION };
enum class IonizModel { OPAL, EQUAL_ISOTROPIC };          // OPAL: upstream eduPIC (Opal-type energy sharing, angles from energies)
                                                          // EQUAL_ISOTROPIC: residual energy split equally, both electrons scattered
                                                          // isotropically (Turner et al., Phys. Plasmas 20, 013507 (2013))
enum class IProcType { ISOTROPIC, BACKWARD };
enum class CollScheme { PER_PARTICLE, NULL_COLLISION, PER_PARTICLE_SCREENED };
                                                          // PER_PARTICLE: P = 1 - exp(-nu(energy) dt) for every particle (upstream eduPIC)
                                                          // NULL_COLLISION: constant P = 1 - exp(-nu_max dt), real collision with
                                                          // probability nu/nu_max (Turner et al., Phys. Plasmas 20, 013507 (2013), Eq. 4)
                                                          // PER_PARTICLE_SCREENED: electrons as PER_PARTICLE, but R >= P_null is rejected
                                                          // before the energy is computed (same result, bit for bit; ions as PER_PARTICLE)
CollScheme COLL_SCHEME = CollScheme::PER_PARTICLE;        // optional key collision_scheme: per_particle (default, upstream), null
                                                          // or per_particle_screened
double     NU_MAX_E = 0;                                  // null and screened schemes: upper bound of the electron nu(energy) [1/s]
double     P_NULL_E = 0;                                  // null and screened schemes: 1 - exp(-NU_MAX_E DT_E)
bool       THERMAL_E = false;                             // optional key electron_targets: cold (default, upstream: atoms at rest)
                                                          // or thermal (target atom drawn from the Maxwellian at T_gas_K, 2026-10-24)

struct ElectronProcess {
    string        name;
    EProcType     type;
    double        threshold;                              // energy loss [eV] (0 for elastic)
    double        w_ej;                                   // ionization only: energy partition parameter w [eV] of
                                                          // E_ej = w tan(R atan((E - E_th) / (2 w)))
    int           product;                                // ionization only: index of the ion species created
    cross_section sigma;                                  // indexed by electron energy i*DE_CS [eV]
    IonizModel    model = IonizModel::OPAL;               // ionization only
};

struct IonProcess {
    string        name;
    IProcType     type;
    cross_section sigma;                                  // indexed by centre-of-mass energy i*DE_CS [eV]
};

using xvector = vector<double>;                           // quantities defined at grid points (N_G entries)

using Ullong = unsigned long long int;                    // compact name for 64 bit unsigned integer

const int    N_IFED  = 200;                               // number of energy bins in Ion Flux-Energy Distributions (IFEDs)
const double DE_IFED = 1.0;                               // resolution of IFEDs [eV]
using ifed_vector = array<int, N_IFED>;                   // array for IFEDs

struct IonSpecies {
    string        name;
    double        mass;                                   // ion mass [kg]
    double        mu;                                     // reduced mass ion - gas atom [kg]
    int           n_sub;                                  // ions move only in every n_sub-th electron step (subcycling)
    double        dt;                                     // ion time step = n_sub * DT_E [s]
    vector<IonProcess> proc;                              // collisions with the background gas
    cross_section sigma_tot;                              // total macroscopic cross section [1/m]
    double        nu_max = 0;                             // null-collision scheme only: upper bound of nu(g) [1/s]
    double        nu_const = 0;                           // > 0: constant collision frequency [1/s] (Langevin, stage C), the
                                                          // tables are not used; 0: nu = sigma_tot(energy) g (upstream)
    double        p_null = 0;                             // null-collision scheme only: 1 - exp(-nu_max dt)
    size_t        N = 0;                                  // number of ions
    vector<double> x, vx, vy, vz;                         // coordinates (one spatial, three velocity components)
    xvector       density;                                // density at grid points [m^-3]
    Ullong        N_abs_pow = 0;                          // ions absorbed at the powered electrode
    Ullong        N_abs_gnd = 0;                          // ions absorbed at the grounded electrode
    double        see_gamma = 0;                          // grid electrodes: secondary electron yield of a wire hit (see_gamma.<name>)
    Ullong        N_thru_pow = 0, N_thru_gnd = 0;         // grid electrodes: ions lost through a hole (included in N_abs_*)
    Ullong        N_see_pow  = 0, N_see_gnd  = 0;         // grid electrodes: secondary electrons emitted by this species
    Ullong        N_coll    = 0;                          // ion collisions
    double        e_cm_max  = 0;                          // highest CM energy of a collision test in this run [eV]
    ifed_vector   ifed_pow {0};                           // IFED at the powered electrode
    ifed_vector   ifed_gnd {0};                           // IFED at the grounded electrode
};

struct Gas {
    string                  name;
    double                  mass;                         // mass of the gas atom [kg]
    vector<ElectronProcess> eproc;                        // electron - gas atom processes
    vector<IonSpecies>      ions;                         // ion species; ions[0] receives the N_INIT seed ions
};

Gas              gas;
cross_section    sigma_tot_e;                             // total macroscopic cross section of electrons [1/m]
cross_section    sigma_ion_e;                             // sum of electron ionization cross sections [m^2] (diagnostics)

// particle coordinates

size_t     N_e = 0;                                       // number of electrons

vector<double>  x_e, vx_e, vy_e, vz_e;                    // coordinates of electrons (one spatial, three velocity components)

xvector  efield, pot;                                     // electric field and potential
xvector  e_density, i_density;                            // electron and (total) ion densities
xvector  cumul_e_density, cumul_i_density;                // cumulative densities

Ullong   N_e_abs_pow  = 0;                                // counter for electrons absorbed at the powered electrode
Ullong   N_e_abs_gnd  = 0;                                // counter for electrons absorbed at the grounded electrode

// grid electrodes (stage D, 2026-10-25; rng = philox, discharge mode only; [P1] Section 2.7): a particle
// crossing x = 0 or x = L passes through a hole with probability TAU_POW / TAU_GND and is lost; otherwise it
// hits a wire, where an ion is absorbed and emits an electron with probability IonSpecies::see_gamma, and an
// electron is reflected (specularly, elastically) with probability E_REFLECTION, otherwise absorbed. Secondary
// electrons: energy SEE_ENERGY, cosine law into the gap. All coefficients 0 (default): absorbing electrodes,
// no random numbers drawn (upstream behaviour)

bool     STAGE_D      = false;                            // any transparency, yield or reflection > 0
bool     SEE_ON       = false;                            // any see_gamma > 0
double   TAU_POW      = 0;                                // transparency of the powered grid (x = 0) [-]
double   TAU_GND      = 0;                                // transparency of the grounded grid (x = L) [-]
double   E_REFLECTION = 0;                                // electron reflection probability of a wire hit [-]
double   SEE_ENERGY   = 0;                                // energy of the secondary electrons [eV]
double   SEE_SPEED    = 0;                                // their speed [m/s]
double   X_MAX_IN     = 0;                                // largest position < L whose cell index is N_G - 2 [m]
Ullong   N_e_thru_pow = 0, N_e_thru_gnd = 0;              // electrons lost through a hole (included in N_e_abs_*)
Ullong   N_e_refl_pow = 0, N_e_refl_gnd = 0;              // electrons reflected (not included in N_e_abs_*)

// drive (2026-10-26, [P1] Section 2.7; rng = philox, discharge mode only). drive = voltage (default,
// upstream): V(0,t) = VOLTAGE cos(omega t). drive = current: ideal RF current source J_rf(t) = -J0_AMP sin(omega t)
// [A/m^2] into the powered grid; its surface charge SIGMA [C/m^2] is the boundary condition of the Poisson equation,
// E(0) = SIGMA / eps0 (Verboncoeur et al., J. Comput. Phys. 104, 321 (1993), sec. 3.4), and V(0,t) is an output.
// Every step SIGMA += J_ext DT_E + (charge reaching the powered grid plane) / area: wire hits and particles passing
// through holes alike, since behind the grid (near ground) a particle that passed the grid while the grid potential
// was retarding for it returns to the grid (choice of 2026-10-26, replacing 'holes not counted', which made the
// hole current a power source with no physical origin; [P1] Section 2.7). The flux crossing in the escaping phase
// (electrons at V(0) < 0, ions at V(0) > 0) is logged. Optional DC path to ground: an inductor DC_CHOKE [H m^2]
// from the grid to ground carrying J_SH, dJ_SH/dt = V(0)/DC_CHOKE; J_ext = J_rf - J_SH. SIGMA starts from the
// field of a voltage-driven solve with V(0) = VOLTAGE cos(omega t) (restart at phase 0: continuous).
// Diagnostics (drive = current or power_log = on): per cycle in drive_log.dat, the absorbed power (field work on the
// particles, fixed-point sums, thread-count independent), the source power, the Fourier amplitudes of V(0,t) and of
// the electrode current, their means. Power control (drive = current): J0_AMP adjusted every P_UPDATE_CYCLES cycles,
// J0 *= 1 + clamp(P_GAIN (P_TARGET / P_abs - 1), -P_MAX_STEP, P_MAX_STEP). State for restarts in drive_state.dat

bool     DRIVE_CURRENT   = false;                         // drive = current
bool     POWER_LOG_KEY   = false;                         // power_log = on
bool     DRIVE_LOG       = false;                         // diagnostics on (drive = current or power_log = on)
bool     POWER_CONTROL   = false;                         // power_control = on
double   J0_AMP          = 0;                             // current density amplitude [A/m^2]
double   DC_CHOKE        = 0;                             // DC choke [H m^2]; 0: none (pure RF source)
double   P_TARGET        = 0;                             // target absorbed power [W/m^2]
double   P_GAIN          = 0;                             // gain of the power control [-]
double   P_MAX_STEP      = 0;                             // largest relative change of J0 per update [-]
int      P_UPDATE_CYCLES = 1;                             // cycles averaged per update
const double FIX_WORK    = 4294967296.0;                  // fixed-point unit of the field work: 2^-32 eV

double   SIGMA     = 0;                                   // surface charge of the powered grid [C/m^2] (state)
bool     SIGMA_SET = false;                               // SIGMA initialized (state)
double   J_SH      = 0;                                   // current in the DC choke, grid to ground [A/m^2] (state)
double   P_ACCUM   = 0;                                   // power summed since the last control update [W/m^2] (state)
int      N_ACCUM   = 0;                                   // cycles summed (state)
bool     HAVE_PREV = false;                               // previous-step values below are valid (state)
double   V_PREV    = 0, SIG_PREV = 0, QC_PREV = 0;        // V(0) [V], surface charge [C/m^2] of the previous step,
                                                          // charge collected by the wires in it [C/m^2] (state)

struct DriveCycleSums {                                   // per-cycle diagnostic sums (reset every cycle)
    __int128 work_e = 0, work_i = 0;                      // field work on electrons / ions [2^-32 eV]
    double   v = 0, vc = 0, vs = 0;                       // sum of V(0), V(0) cos(wt), V(0) sin(wt) [V]
    double   j = 0, jc = 0, js = 0;                       // the same for the electrode current [A/m^2]
    double   vj = 0;                                      // sum of V(0) J dt [J/m^2]
    double   vq = 0;                                      // sum of V(0) x charge through the holes at x = 0 [J/m^2]
    long long nv = 0, nj = 0;                             // samples
    long long q_wire = 0, q_thru = 0;                     // elementary charges collected by the wires / through holes at x = 0
    long long esc_e = 0, esc_i = 0;                       // electrons / ions through the holes in the escaping phase
} drive_sums;

// electron energy probability function

const int    N_EEPF  = 2000;                              // number of energy bins in Electron Energy Probability Function (EEPF)
const double DE_EEPF = 0.05;                              // resolution of EEPF [eV]
using eepf_vector = array<double,N_EEPF>;                 // array for EEPF
eepf_vector  eepf   {0.0};                                // time integrated EEPF in the center of the plasma

// ion flux-energy distributions (all species together)

double       mean_i_energy_pow;                           // mean ion energy at the powered electrode
double       mean_i_energy_gnd;                           // mean ion energy at the grounded electrode

// spatio-temporal (XT) distributions

int       N_BIN                      = 20;                // number of time steps binned for the XT distributions (upstream: 20)
int       N_XT;                                           // number of time bins for the XT distributions = N_T / N_BIN
                                                          // (optional key xt_time_bins, 2026-10-25; default N_T / 20)
bool      ION_CHECK_REACHED          = false;             // optional key ion_collision_check: table (default, upstream) or
                                                          // reached (nu_max * DT_I over the CM energies reached, 2026-10-25)
using xt_distr = vector<double>;                          // XT distributions (N_G*N_XT entries)

xt_distr pot_xt;                                          // XT distribution of the potential
xt_distr efield_xt;                                       // XT distribution of the electric field
xt_distr ne_xt;                                           // XT distribution of the electron density
xt_distr ni_xt;                                           // XT distribution of the ion density (all species)
xt_distr ue_xt;                                           // XT distribution of the mean electron velocity
xt_distr ui_xt;                                           // XT distribution of the mean ion velocity
xt_distr je_xt;                                           // XT distribution of the electron current density
xt_distr ji_xt;                                           // XT distribution of the ion current density
xt_distr powere_xt;                                       // XT distribution of the electron powering (power absorption) rate
xt_distr poweri_xt;                                       // XT distribution of the ion powering (power absorption) rate
xt_distr meanee_xt;                                       // XT distribution of the mean electron energy
xt_distr meanei_xt;                                       // XT distribution of the mean ion energy
xt_distr counter_e_xt;                                    // XT counter for electron properties
xt_distr counter_i_xt;                                    // XT counter for ion properties
xt_distr ioniz_rate_xt;                                   // XT distribution of the ionisation rate
xt_distr recomb_xt;                                       // XT distribution of the He2+ recombination rate (recombination = on)
bool             EXC_XT = false;                          // optional key excitation_xt = on: XT excitation rates (2026-10-28)
vector<size_t>   exc_proc;                                // EXC_XT: indices in gas.eproc of the excitation processes
vector<xt_distr> exc_rate_xt;                             // EXC_XT: XT distribution of the rate of each excitation process

double    mean_energy_accu_center    = 0;                 // mean electron energy accumulator in the center of the gap
Ullong    mean_energy_counter_center = 0;                 // mean electron energy counter in the center of the gap
Ullong    N_e_coll                   = 0;                 // counter for electron collisions

double    Time;                                           // total simulated time (from the beginning of the simulation)
int       cycle,no_of_cycles,cycles_done;                 // current cycle and total cycles in the run, cycles completed (from the beginning of the simulation)

int       arg1;                                           // used for reading command line arguments
bool      measurement_mode;                               // flag that controls measurements and data saving

ofstream  datafile;                                       // stream to external file for saving convergence data (conv.dat)

//------------------------------------------------------------------------//
// C++ Mersenne Twister 19937 generator                                   //
// R01(MTgen) will genarate uniform distribution over [0,1) interval      //
// RMB(MTgen) will generate Maxwell-Boltzmann distribution (of gas atoms) //
// MTgen is seeded and RMB is set up in main, after the input is read     //
//------------------------------------------------------------------------//

std::random_device rd{};
std::mt19937 MTgen;
std::uniform_real_distribution<> R01(0.0, 1.0);
std::normal_distribution<> RMB;
double RMB_SIGMA = 0;                                     // standard deviation of RMB [m/s] (philox draws)

//------------------------------------------------------------------------//
// Philox4x64-10 (Salmon et al., SC'11; the variant of numpy.random.Philox)//
// checked 2026-10-24 against numpy 2.2.4 on 200 random counter/key pairs //
//------------------------------------------------------------------------//

inline void philox4x64_10(const uint64_t ctr[4], const uint64_t key[2], uint64_t out[4]){
    typedef unsigned __int128 u128;
    const uint64_t M0 = 0xD2E7470EE14C6C93ULL, M1 = 0xCA5A826395121157ULL;
    const uint64_t W0 = 0x9E3779B97F4A7C15ULL, W1 = 0xBB67AE8584CAA73BULL;
    uint64_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3], k0 = key[0], k1 = key[1];
    for (int r = 0; r < 10; ++r){
        if (r > 0) { k0 += W0;  k1 += W1; }
        const u128 p0 = (u128)M0 * c0, p1 = (u128)M1 * c2;
        const uint64_t hi0 = (uint64_t)(p0 >> 64), lo0 = (uint64_t)p0, hi1 = (uint64_t)(p1 >> 64), lo1 = (uint64_t)p1;
        c0 = hi1 ^ c1 ^ k0;  c1 = lo1;  c2 = hi0 ^ c3 ^ k1;  c3 = lo0;
    }
    out[0] = c0;  out[1] = c1;  out[2] = c2;  out[3] = c3;
}

// stream of one particle in one step for one purpose: counter = (index, step, purpose, block)
struct PhiloxRng {
    uint64_t ctr[4], buf[4];
    int      pos = 4;
    bool     has_n = false;
    double   n_cached = 0;
    PhiloxRng(uint64_t index, uint64_t step, uint64_t purpose) : ctr{index, step, purpose, 0}, buf{0, 0, 0, 0} {}
    uint64_t next64(){
        if (pos == 4) { philox4x64_10(ctr, PHILOX_KEY, buf);  ctr[3]++;  pos = 0; }
        return buf[pos++];
    }
    double u01(){ return static_cast<double>(next64() >> 11) * 0x1.0p-53; }        // [0,1), 53 bits
    double normal(){                                                                // N(0,1), Box-Muller
        if (has_n) { has_n = false;  return n_cached; }
        const double r = sqrt(-2.0 * log(1.0 - u01())), a = TWO_PI * u01();       // 1 - u01() in (0,1]
        n_cached = r * sin(a);  has_n = true;
        return r * cos(a);
    }
    double rmb(){ return RMB_SIGMA * normal(); }                                    // as RMB(MTgen)
};

// the global Mersenne Twister with the same interface (mt19937 path: identical draws to upstream)
struct MtRng {
    double u01(){ return R01(MTgen); }
    double rmb(){ return RMB(MTgen); }
};

// destination of particles created in a collision: the global arrays (mt19937 path) or a chunk buffer
struct PSet {
    vector<double> *x, *vx, *vy, *vz;
    size_t         *n;
    void add(double a, double b, double c, double d){ (*n)++;  x->push_back(a);  vx->push_back(b);  vy->push_back(c);  vz->push_back(d); }
};
struct Spawn {
    PSet         e;
    vector<PSet> ion;                                     // one per ion species
};

size_t total_ions(void){
    size_t n = 0;
    for (const auto &s : gas.ions) n += s.N;
    return n;
}

[[noreturn]] void fatal(const string &msg){
    cout<<">> eduPIC: ERROR: "<<msg<<endl;
    exit(1);
}

//----------------------------------------------------------------------------//
//  input file: 'key = value' lines, '#' starts a comment                     //
//  every key must be used, every required key must be present                //
//----------------------------------------------------------------------------//

map<string,string> input_keys;
set<string>        used_keys;
vector<string>     input_order;                           // keys in the order read, for the input log

void load_input(const string &fname){
    ifstream f(fname);
    if (f.fail()) fatal("input file '" + fname + "' not found in the working directory");
    string line;
    int lineno = 0;
    while (getline(f, line)){
        lineno++;
        auto hash = line.find('#');
        if (hash != string::npos) line.erase(hash);
        auto trim = [](string s){
            auto b = s.find_first_not_of(" \t\r");
            if (b == string::npos) return string();
            auto e = s.find_last_not_of(" \t\r");
            return s.substr(b, e - b + 1);
        };
        line = trim(line);
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == string::npos) fatal(fname + " line " + to_string(lineno) + ": expected 'key = value'");
        string key = trim(line.substr(0, eq));
        string val = trim(line.substr(eq + 1));
        if (key.empty() || val.empty()) fatal(fname + " line " + to_string(lineno) + ": empty key or value");
        if (input_keys.count(key)) fatal(fname + ": key '" + key + "' given twice");
        input_keys[key] = val;
        input_order.push_back(key);
    }
}

bool has_key(const string &key){ return input_keys.count(key) > 0; }

string get_string(const string &key){
    if (!has_key(key)) fatal("required key '" + key + "' missing in input.txt");
    used_keys.insert(key);
    return input_keys[key];
}

double get_double(const string &key){
    string s = get_string(key);
    size_t pos;
    double v;
    try { v = stod(s, &pos); } catch (...) { fatal("key '" + key + "': '" + s + "' is not a number"); }
    if (pos != s.size()) fatal("key '" + key + "': '" + s + "' is not a number");
    return v;
}

long long get_int(const string &key){
    string s = get_string(key);
    size_t pos;
    long long v;
    try { v = stoll(s, &pos); } catch (...) { fatal("key '" + key + "': '" + s + "' is not an integer"); }
    if (pos != s.size()) fatal("key '" + key + "': '" + s + "' is not an integer");
    return v;
}

void check_all_keys_used(void){
    for (const auto &k : input_order){
        if (!used_keys.count(k)) fatal("unknown key '" + k + "' in input.txt (misspelled, or not valid for gas = " + GAS_NAME + ")");
    }
}

//----------------------------------------------------------------------------//
//  electron cross sections: A V Phelps & Z Lj Petrovic, PSST 8 R21 (1999)    //
//----------------------------------------------------------------------------//

const double     E_EXC_TH_AR    = 11.5;                   // e- / Ar excitation threshold [eV]
const double     E_ION_TH_AR    = 15.8;                   // e- / Ar ionization threshold [eV]

void set_electron_cross_sections_ar(void){
    cout<<">> eduPIC: Setting e- / Ar cross sections"<<endl;

    auto qmel = [](auto en){ return 1e-20*(fabs(6.0 / pow(1.0 + (en/0.1) + pow(en/0.6,2.0), 3.3)
        - 1.1 * pow(en, 1.4) / (1.0 + pow(en/15.0, 1.2)) / sqrt(1.0 + pow(en/5.5, 2.5) + pow(en/60.0, 4.1)))
        + 0.05 / pow(1.0 + en/10.0, 2.0) + 0.01 * pow(en, 3.0) / (1.0 + pow(en/12.0, 6.0))); };

    auto qexc= [](const auto &en){ if(en>E_EXC_TH_AR){ return 1e-20*(0.034 * pow(en-11.5, 1.1) * (1.0 + pow(en/15.0, 2.8)) / (1.0 + pow(en/23.0, 5.5))
            + 0.023 * (en-11.5) / pow(1.0 + en/80.0, 1.9)); } else { return 0.0;} };

    auto qion = [](const auto &en){ if(en>E_ION_TH_AR){ return 1e-20*(970.0 * (en-15.8) / pow(70.0 + en, 2.0) +
                0.06 * pow(en-15.8, 2.0) * exp(-en/9)); } else {return 0.0;} };

    vector<float> e(CS_RANGES);
    e[0]=DE_CS;
    generate(e.begin()+1,e.end(),[i=1]()mutable{return DE_CS*(i++); });   // electron energy

    ElectronProcess ela {"e/Ar elastic",    EProcType::ELASTIC,    0.0,         0.0,  -1, cross_section(CS_RANGES)};
    ElectronProcess exc {"e/Ar excitation", EProcType::EXCITATION, E_EXC_TH_AR, 0.0,  -1, cross_section(CS_RANGES)};
    ElectronProcess ion {"e/Ar ionization", EProcType::IONIZATION, E_ION_TH_AR, 10.0,  0, cross_section(CS_RANGES)};
    transform(e.begin(),e.end(),ela.sigma.begin(),qmel);    // cross section for e- / Ar elastic collision
    transform(e.begin(),e.end(),exc.sigma.begin(),qexc);    // cross section for e- / Ar excitation
    transform(e.begin(),e.end(),ion.sigma.begin(),qion);    // cross section for e- / Ar ionization
    gas.eproc.push_back(move(ela));
    gas.eproc.push_back(move(exc));
    gas.eproc.push_back(move(ion));
}

//-------------------------------------------------------------------//
//  ion cross sections: A. V. Phelps, J. Appl. Phys. 76, 747 (1994)  //
//-------------------------------------------------------------------//

void set_ion_cross_sections_ar(IonSpecies &s){
    cout<<">> eduPIC: Setting Ar+ / Ar cross sections"<<endl;
    auto qiso = [](const auto &e_lab){ return 2e-19 * pow(e_lab,-0.5) / (1.0 + e_lab) +
                                    3e-19 * e_lab / pow(1.0 + e_lab / 3.0, 2.0); };

    auto qmom= [](const auto &e_lab){ return 1.15e-18 * pow(e_lab,-0.1) * pow(1.0 + 0.015 / e_lab, 0.6); };

    auto qback = [&](const auto &x){ return (qmom(x)-qiso(x))/2.0; };

    vector<float> e(CS_RANGES);
    e[0]=2.0*DE_CS;
    generate(e.begin()+1,e.end(),[i=1]()mutable{return 2.0*DE_CS*(i++); });   // ion energy in the laboratory frame of reference (= 2 x CM energy, equal masses)

    IonProcess iso  {"Ar+/Ar isotropic", IProcType::ISOTROPIC, cross_section(CS_RANGES)};
    IonProcess back {"Ar+/Ar backward",  IProcType::BACKWARD,  cross_section(CS_RANGES)};
    transform(e.begin(),e.end(),iso.sigma.begin(),qiso);     // cross section for Ar+ / Ar isotropic part of elastic scattering
    transform(e.begin(),e.end(),back.sigma.begin(),qback);   // cross section for Ar+ / Ar backward elastic scattering
    s.proc.push_back(move(iso));
    s.proc.push_back(move(back));
}

//----------------------------------------------------------------------//
//  cross sections from files                                           //
//  tabulate(): linear interpolation onto the 1 meV grid (entry i at    //
//  energy i*DE_CS, entry 0 at DE_CS as for the Ar formulas); below the //
//  first point the first value, beyond the last point the last value   //
//  (rules of Turner et al. 2013)                                       //
//----------------------------------------------------------------------//

string trim_ws(const string &s){
    auto b = s.find_first_not_of(" \t\r");
    if (b == string::npos) return string();
    auto e = s.find_last_not_of(" \t\r");
    return s.substr(b, e - b + 1);
}

cross_section tabulate(const vector<double> &E, const vector<double> &S, double unit, const string &what){
    if (E.size() < 2) fatal(what + ": fewer than 2 table points");
    for (size_t k{1}; k<E.size(); ++k) if (E[k] < E[k-1]) fatal(what + ": energies not in increasing order");
    cross_section sigma(CS_RANGES);
    size_t j = 0;
    for (size_t i{0}; i<CS_RANGES; ++i){
        double e = (i == 0) ? DE_CS : i * DE_CS;
        double v;
        if (e <= E.front())      v = S.front();
        else if (e >= E.back())  v = S.back();
        else {
            while (E[j+1] < e) j++;                          // now E[j] < e <= E[j+1]
            v = (E[j+1] == E[j]) ? S[j+1] : S[j] + (S[j+1] - S[j]) * (e - E[j]) / (E[j+1] - E[j]);
        }
        sigma[i] = static_cast<float>(v * unit);
    }
    return sigma;
}

// LXCat / BOLSIG+ format: blocks 'ELASTIC' | 'EXCITATION' | 'IONIZATION', species line, parameter line
// (m/M or threshold [eV]), comment lines, table between lines of dashes: energy [eV], cross section [m^2]

void read_lxcat_electron(const string &fname, int product, IonizModel model, double w_ej){
    ifstream f(fname);
    if (f.fail()) fatal("electron cross section file '" + fname + "' not found");
    vector<string> lines;
    string line;
    while (getline(f, line)) lines.push_back(line);
    auto is_dashes = [](const string &s){ return trim_ws(s).rfind("-----", 0) == 0; };
    size_t i = 0;
    while (i < lines.size()){
        string kw = trim_ws(lines[i]);
        if (kw != "ELASTIC" && kw != "EXCITATION" && kw != "IONIZATION" && kw != "EFFECTIVE" && kw != "ATTACHMENT") { i++; continue; }
        if (kw == "EFFECTIVE" || kw == "ATTACHMENT") fatal(fname + ": " + kw + " cross sections are not supported");
        if (i + 2 >= lines.size()) fatal(fname + ": truncated block " + kw);
        string species = trim_ws(lines[i+1]);
        double param;
        try { param = stod(trim_ws(lines[i+2])); } catch (...) { fatal(fname + ": bad parameter line after " + kw); }
        i += 3;
        while (i < lines.size() && !is_dashes(lines[i])) i++;
        i++;
        vector<double> E, S;
        while (i < lines.size() && !is_dashes(lines[i])){
            istringstream ss(lines[i]);
            double e, sg;
            if (!(ss >> e >> sg)) fatal(fname + ": bad table line '" + lines[i] + "'");
            E.push_back(e); S.push_back(sg);
            i++;
        }
        if (i >= lines.size()) fatal(fname + ": table of " + species + " not terminated by dashes");
        i++;
        ElectronProcess p;
        p.name    = "e/" + species;
        p.product = -1;
        p.w_ej    = 0.0;
        if (kw == "ELASTIC") {
            p.type = EProcType::ELASTIC;  p.threshold = 0.0;
            cout<<">> eduPIC:   (file m/M = "<<param<<", code m_e/M = "<<E_MASS / gas.mass<<")"<<endl;
        } else if (kw == "EXCITATION") {
            p.type = EProcType::EXCITATION;  p.threshold = param;
        } else {
            p.type = EProcType::IONIZATION;  p.threshold = param;
            p.product = product;  p.model = model;  p.w_ej = w_ej;
        }
        p.sigma = tabulate(E, S, 1.0, fname + " (" + species + ")");
        cout<<">> eduPIC:   "<<p.name<<": threshold "<<p.threshold<<" eV, "<<E.size()<<" points, "
            <<E.front()<<" - "<<E.back()<<" eV"<<endl;
        gas.eproc.push_back(move(p));
    }
    if (gas.eproc.empty()) fatal(fname + ": no ELASTIC / EXCITATION / IONIZATION blocks found");
    int n_ion = 0, n_ela = 0;
    for (const auto &p : gas.eproc) { n_ion += (p.type == EProcType::IONIZATION); n_ela += (p.type == EProcType::ELASTIC); }
    if (n_ela != 1 || n_ion < 1) fatal(fname + ": need exactly one ELASTIC and at least one IONIZATION block");
}

// ion table (format of the Turner et al. 2013 supplement): '#' comments, then rows of
// centre-of-mass energy [eV], isotropic cross section, backward cross section [unit_m2]

void read_ion_table(const string &fname, double unit_m2, IonSpecies &s){
    ifstream f(fname);
    if (f.fail()) fatal("ion cross section file '" + fname + "' not found");
    vector<double> E, Siso, Sback;
    string line;
    while (getline(f, line)){
        auto hash = line.find('#');
        if (hash != string::npos) line.erase(hash);
        if (trim_ws(line).empty()) continue;
        istringstream ss(line);
        double e, a, b;
        if (!(ss >> e >> a >> b)) fatal(fname + ": bad line '" + line + "'");
        E.push_back(e); Siso.push_back(a); Sback.push_back(b);
    }
    s.proc.push_back({s.name + "/" + gas.name + " isotropic", IProcType::ISOTROPIC, tabulate(E, Siso,  unit_m2, fname)});
    s.proc.push_back({s.name + "/" + gas.name + " backward",  IProcType::BACKWARD,  tabulate(E, Sback, unit_m2, fname)});
    cout<<">> eduPIC:   "<<s.name<<"/"<<gas.name<<": isotropic + backward, "<<E.size()<<" points, "
        <<E.front()<<" - "<<E.back()<<" eV (centre of mass)"<<endl;
}

//----------------------------------------------------------------------//
//  gas set-up                                                          //
//----------------------------------------------------------------------//

IonSpecies make_ion_species(const string &name, double mass){
    IonSpecies s;
    s.name  = name;
    s.mass  = mass;
    s.mu    = mass / (1.0 + mass / gas.mass);             // = m_i m_g / (m_i + m_g); exactly m/2 for equal masses
    s.n_sub = static_cast<int>(get_int("ion_subcycles." + name));
    if (s.n_sub < 1) fatal("ion_subcycles." + name + " must be >= 1");
    if (N_T % s.n_sub != 0) fatal("steps_per_cycle must be a multiple of ion_subcycles." + name);
    s.dt    = s.n_sub * DT_E;
    s.density.assign(N_G, 0.0);
    return s;
}

void set_gas(void){
    gas.name = GAS_NAME;
    if (GAS_NAME == "Ar") {
        gas.mass = AR_MASS;
        gas.ions.push_back(make_ion_species("Ar+", AR_MASS));   // ion mass = atom mass, as in upstream eduPIC
        set_electron_cross_sections_ar();
        set_ion_cross_sections_ar(gas.ions[0]);
    } else if (GAS_NAME == "He") {
        gas.mass = has_key("atom_mass_kg") ? get_double("atom_mass_kg") : HE_MASS;
        double m_ion = has_key("ion_mass_kg.He+") ? get_double("ion_mass_kg.He+") : gas.mass;   // default: ion mass = atom mass, as for Ar
        gas.ions.push_back(make_ion_species("He+", m_ion));
        string model = get_string("ionization_model");
        IonizModel im;
        double w = 0.0;
        if (model == "opal") { im = IonizModel::OPAL; w = get_double("ionization_w_eV"); if (w <= 0) fatal("ionization_w_eV must be > 0"); }
        else if (model == "equal_isotropic") { im = IonizModel::EQUAL_ISOTROPIC; }
        else fatal("ionization_model must be 'opal' or 'equal_isotropic'");
        cout<<">> eduPIC: Setting e- / He cross sections"<<endl;
        read_lxcat_electron(get_string("e_cross_sections_file"), 0, im, w);
        cout<<">> eduPIC: Setting He+ / He cross sections"<<endl;
        read_ion_table(get_string("ion_cross_sections_file.He+"), get_double("ion_cross_sections_unit_m2.He+"), gas.ions[0]);
        if (has_key("he2_conversion")) {                  // stage C (2026-10-31): He2+ and the He+ -> He2+ conversion
            const string v = get_string("he2_conversion");
            if (v == "on") HE2_CONV = true;
            else if (v != "off") fatal("he2_conversion must be 'on' or 'off' (default)");
        }
        if (HE2_CONV) {
            if (!USE_PHILOX) fatal("he2_conversion = on needs rng = philox");
            IonSpecies s2 = make_ion_species("He2+", 2.0 * gas.mass);          // mass 2 m_He (choice of 2026-10-31)
            if (s2.n_sub % gas.ions[0].n_sub != 0) fatal("ion_subcycles.He2+ must be a multiple of ion_subcycles.He+");
            const double alpha = get_double("polarizability_A3") * 1.0e-30;   // volume polarizability of He [m^3]
            if (alpha <= 0) fatal("polarizability_A3 must be > 0");
            // Langevin: sigma_L = (pi alpha e^2 / (eps0 mu))^(1/2) / g, so nu = k_L N does not depend on g;
            // isotropic scattering in the centre-of-mass frame (Donko 2018, Bischoff 2018)
            const double k_L = sqrt(PI * alpha * E_CHARGE * E_CHARGE / (EPSILON0 * s2.mu));   // [m^3/s]
            // scaled so that the low-field mobility matches the measured reduced mobility K0 (choice
            // 2026-10-31: plain Langevin gives K0 = 20.7 cm^2/(V s), 24 % above the measurement): K = e / (mu nu),
            // K0 = K N / N_L. Key he2_mobility_K0_cm2_Vs, default 16.70 (Beaty & Patterson 1965, zero-field, ~300 K);
            // 0: plain Langevin (sensitivity)
            const double N_LOSCHMIDT = 2.6867811e25;                           // 273.15 K, 101325 Pa [m^-3]
            const double K0 = has_key("he2_mobility_K0_cm2_Vs") ? get_double("he2_mobility_K0_cm2_Vs") : 16.70;
            if (K0 < 0) fatal("he2_mobility_K0_cm2_Vs must be >= 0 (0: plain Langevin)");
            const double nu_L = k_L * GAS_DENSITY;
            s2.nu_const = (K0 > 0) ? E_CHARGE * GAS_DENSITY / (s2.mu * K0 * 1.0e-4 * N_LOSCHMIDT) : nu_L;
            cout<<">> eduPIC: He2+: Langevin nu_L = "<<nu_L<<" 1/s (K0 = "<<E_CHARGE * GAS_DENSITY / (s2.mu * nu_L * N_LOSCHMIDT) * 1.0e4
                <<" cm^2/(V s)); "<<(K0 > 0 ? "scaled to K0 = " + to_string(K0) + " cm^2/(V s): nu/nu_L = " + to_string(s2.nu_const / nu_L)
                                         : string("plain Langevin"))<<endl;
            s2.proc.push_back({"He2+/He Langevin, isotropic", IProcType::ISOTROPIC, cross_section(CS_RANGES, 0.0f)});
            if (has_key("k_conv_m6_s")) K_CONV = get_double("k_conv_m6_s");
            if (K_CONV <= 0) fatal("k_conv_m6_s must be > 0");
            CONV_EVERY = s2.n_sub;
            P_CONV = 1.0 - exp(- K_CONV * GAS_DENSITY * GAS_DENSITY * static_cast<double>(CONV_EVERY) * DT_E);
            gas.ions.push_back(s2);
            cout<<">> eduPIC: He2+: mass "<<2.0 * gas.mass<<" kg, Langevin k_L = "<<k_L<<" m^3/s, nu used = "<<s2.nu_const
                <<" 1/s; He+ -> He2+: k_conv = "<<K_CONV<<" m^6/s, tested every "<<CONV_EVERY<<" steps, P = "<<P_CONV<<endl;
        }
    } else {
        fatal("unknown gas '" + GAS_NAME + "' (available: Ar, He)");
    }
}

//----------------------------------------------------------------------//
//  read input.txt and set the derived constants                        //
//----------------------------------------------------------------------//

void read_scheme_and_seed(void){                          // optional keys common to both modes
    if (has_key("collision_scheme")) {
        string cs = get_string("collision_scheme");
        if (cs == "per_particle") COLL_SCHEME = CollScheme::PER_PARTICLE;
        else if (cs == "null")    COLL_SCHEME = CollScheme::NULL_COLLISION;
        else if (cs == "per_particle_screened") COLL_SCHEME = CollScheme::PER_PARTICLE_SCREENED;
        else fatal("collision_scheme must be 'per_particle', 'null' or 'per_particle_screened'");
    }
    if (has_key("electron_targets")) {
        string et = get_string("electron_targets");
        if (et == "cold")         THERMAL_E = false;
        else if (et == "thermal") THERMAL_E = true;
        else fatal("electron_targets must be 'cold' or 'thermal'");
        // per_particle would need a target atom for every electron at every step (not implemented)
        if (THERMAL_E && COLL_SCHEME == CollScheme::PER_PARTICLE)
            fatal("electron_targets = thermal needs collision_scheme = null or per_particle_screened");
    }
    if (has_key("seed")) {
        long long s = get_int("seed");
        if (s < 0 || s > 4294967295LL) fatal("seed must be in [0, 2^32-1]");
        SEED_GIVEN = true;
        SEED = static_cast<uint32_t>(s);
    }
    if (has_key("rng")) {
        string r = get_string("rng");
        if (r == "mt19937")     USE_PHILOX = false;
        else if (r == "philox") USE_PHILOX = true;
        else fatal("rng must be 'mt19937' or 'philox'");
    }
}

void read_input_swarm(void){
    for (const char *k : {"n_grid", "steps_per_cycle", "frequency_Hz", "voltage_V", "gap_m", "weight",
                          "electrode_area_m2", "n_init", "init_Ti_K", "transparency_pow", "transparency_gnd",
                          "e_reflection", "see_energy_eV", "drive", "current_amplitude_A_m2", "dc_choke_H_m2",
                          "power_log", "power_control", "power_target_W_m2", "power_gain", "power_max_step",
                          "power_update_cycles"})
        if (has_key(k)) fatal(string("key '") + k + "' is not used in swarm mode");
    GAS_NAME            = get_string("gas");
    PRESSURE            = get_double("pressure_Pa");
    TEMPERATURE         = get_double("T_gas_K");      // only for the gas density: electrons hit atoms at rest
    SWARM_EN_TD         = get_double("swarm_EN_Td");
    DT_E                = get_double("swarm_dt_s");
    if (has_key("swarm_ions")) { SWARM_IONS = get_string("swarm_ions");  SWARM_N_E = get_int("swarm_n_ions"); }
    else SWARM_N_E = get_int("swarm_n_e");
    SWARM_RELAX_STEPS   = get_int("swarm_relax_steps");
    SWARM_MEASURE_STEPS = get_int("swarm_measure_steps");
    SWARM_BLOCKS        = static_cast<int>(get_int("swarm_blocks"));
    if (has_key("init_Te_K")) INIT_TE = get_double("init_Te_K");
    read_scheme_and_seed();

    if (PRESSURE <= 0 || TEMPERATURE <= 0) fatal("pressure_Pa and T_gas_K must be > 0");
    if (SWARM_EN_TD <= 0 || DT_E <= 0)     fatal("swarm_EN_Td and swarm_dt_s must be > 0");
    if (SWARM_N_E < 1)                     fatal("swarm_n_e must be >= 1");
    if (SWARM_RELAX_STEPS < 0)             fatal("swarm_relax_steps must be >= 0");
    if (SWARM_BLOCKS < 2)                  fatal("swarm_blocks must be >= 2");
    if (SWARM_MEASURE_STEPS < SWARM_BLOCKS || SWARM_MEASURE_STEPS % SWARM_BLOCKS != 0)
        fatal("swarm_measure_steps must be a positive multiple of swarm_blocks");
    if (INIT_TE < 0)                       fatal("init_Te_K must be >= 0");

    GAS_DENSITY = PRESSURE / (K_BOLTZMANN * TEMPERATURE);
    set_gas();                                            // ion keys are still required; the ions are discarded
    if (!SWARM_IONS.empty()) {                            // ion swarm: every species advances with swarm_dt_s
        if (!USE_PHILOX) fatal("swarm_ions needs rng = philox");
        if (INIT_TE > 0) fatal("init_Te_K is not used with swarm_ions");
        for (auto &sp : gas.ions) sp.dt = DT_E;
        if (HE2_CONV) P_CONV = 1.0 - exp(- K_CONV * GAS_DENSITY * GAS_DENSITY * DT_E);   // tested every step
    }
    check_all_keys_used();
}

void read_stage_d(void){                                  // optional keys of the grid electrodes (after set_gas)
    bool given = false;
    auto opt = [&](const string &key, double &v){
        if (!has_key(key)) return;
        given = true;
        v = get_double(key);
        if (v < 0 || v > 1) fatal(key + " must be in [0, 1]");
    };
    opt("transparency_pow", TAU_POW);
    opt("transparency_gnd", TAU_GND);
    opt("e_reflection", E_REFLECTION);
    for (auto &s : gas.ions) {
        opt("see_gamma." + s.name, s.see_gamma);
        if (s.see_gamma > 0) SEE_ON = true;
    }
    if (has_key("see_energy_eV")) {
        given = true;
        SEE_ENERGY = get_double("see_energy_eV");
        if (!SEE_ON)         fatal("see_energy_eV is given, but no see_gamma.<species> > 0");
        if (SEE_ENERGY <= 0) fatal("see_energy_eV must be > 0");
        SEE_SPEED = sqrt(2.0 * SEE_ENERGY * EV_TO_J / E_MASS);
    } else if (SEE_ON) fatal("see_gamma.<species> > 0 needs see_energy_eV");
    if (given && !USE_PHILOX) fatal("the grid electrode keys (transparency_*, e_reflection, see_*) need rng = philox");
    STAGE_D = (TAU_POW > 0 || TAU_GND > 0 || E_REFLECTION > 0 || SEE_ON);
    X_MAX_IN = nextafter(L, 0.0);                         // reflected and emitted electrons stay below it, so that
    while (static_cast<size_t>(X_MAX_IN * INV_DX) > static_cast<size_t>(N_G - 2))   // the deposition writes inside the grid
        X_MAX_IN = nextafter(X_MAX_IN, 0.0);
}

void read_drive(void){                                    // optional keys of the drive (2026-10-26)
    bool given = false;
    auto onoff = [&](const string &key) -> bool {
        given = true;
        const string v = get_string(key);
        if (v == "on")  return true;
        if (v != "off") fatal(key + " must be 'on' or 'off'");
        return false;
    };
    if (has_key("drive")) {
        given = true;
        const string d = get_string("drive");
        if (d == "current")      DRIVE_CURRENT = true;
        else if (d != "voltage") fatal("drive must be 'voltage' (default) or 'current'");
    }
    if (has_key("current_amplitude_A_m2")) {
        given = true;
        if (!DRIVE_CURRENT) fatal("current_amplitude_A_m2 needs drive = current");
        J0_AMP = get_double("current_amplitude_A_m2");
        if (J0_AMP <= 0) fatal("current_amplitude_A_m2 must be > 0");
    } else if (DRIVE_CURRENT) fatal("drive = current needs current_amplitude_A_m2");
    if (has_key("dc_choke_H_m2")) {
        given = true;
        if (!DRIVE_CURRENT) fatal("dc_choke_H_m2 needs drive = current");
        DC_CHOKE = get_double("dc_choke_H_m2");
        if (DC_CHOKE <= 0) fatal("dc_choke_H_m2 must be > 0 (omit it for no DC path)");
    }
    if (has_key("power_log")) POWER_LOG_KEY = onoff("power_log");
    if (has_key("power_control")) POWER_CONTROL = onoff("power_control");
    const bool pc_keys = has_key("power_target_W_m2") || has_key("power_gain") || has_key("power_max_step")
                         || has_key("power_update_cycles");
    if (POWER_CONTROL) {
        if (!DRIVE_CURRENT) fatal("power_control = on needs drive = current");
        P_TARGET   = get_double("power_target_W_m2");
        P_GAIN     = get_double("power_gain");
        P_MAX_STEP = get_double("power_max_step");
        if (has_key("power_update_cycles")) P_UPDATE_CYCLES = static_cast<int>(get_int("power_update_cycles"));
        if (P_TARGET <= 0 || P_GAIN <= 0)       fatal("power_target_W_m2 and power_gain must be > 0");
        if (P_MAX_STEP <= 0 || P_MAX_STEP >= 1) fatal("power_max_step must be in (0, 1)");
        if (P_UPDATE_CYCLES < 1)                fatal("power_update_cycles must be >= 1");
    } else if (pc_keys) fatal("power_target_W_m2, power_gain, power_max_step, power_update_cycles need power_control = on");
    if (given && !USE_PHILOX) fatal("the drive keys (drive, current_amplitude_A_m2, dc_choke_H_m2, power_*) need rng = philox");
    DRIVE_LOG = DRIVE_CURRENT || POWER_LOG_KEY;
}

void read_meta(void);                                     // stage E keys (defined with the metastable module)
void read_recomb(void);                                   // He2+ recombination keys (2026-11-08)

void read_input(void){
    load_input("input.txt");
    if (has_key("mode")) {
        string m = get_string("mode");
        if (m == "swarm") SWARM_MODE = true;
        else if (m != "discharge") fatal("mode must be 'discharge' (default) or 'swarm'");
    }
    if (SWARM_MODE) { read_input_swarm(); return; }
    GAS_NAME       = get_string("gas");
    N_G            = static_cast<int>(get_int("n_grid"));
    N_T            = static_cast<int>(get_int("steps_per_cycle"));
    FREQUENCY      = get_double("frequency_Hz");
    VOLTAGE        = get_double("voltage_V");
    L              = get_double("gap_m");
    PRESSURE       = get_double("pressure_Pa");
    TEMPERATURE    = get_double("T_gas_K");
    WEIGHT         = get_double("weight");
    ELECTRODE_AREA = get_double("electrode_area_m2");
    N_INIT         = static_cast<int>(get_int("n_init"));
    if (has_key("init_Te_K")) INIT_TE = get_double("init_Te_K");
    if (has_key("init_Ti_K")) INIT_TI = get_double("init_Ti_K");
    if (INIT_TE < 0 || INIT_TI < 0) fatal("init_Te_K and init_Ti_K must be >= 0");
    read_scheme_and_seed();

    if (N_G < 3)              fatal("n_grid must be >= 3");
    if (N_T < 1)              fatal("steps_per_cycle must be >= 1");
    if (has_key("xt_time_bins")) {
        const long long nb = get_int("xt_time_bins");
        if (nb < 1 || N_T % nb != 0) fatal("xt_time_bins must be >= 1 and divide steps_per_cycle");
        N_BIN = N_T / static_cast<int>(nb);
    } else if (N_T % N_BIN != 0) fatal("steps_per_cycle must be a multiple of " + to_string(N_BIN) + " (XT binning), or set xt_time_bins");
    if (has_key("ion_collision_check")) {
        const string c = get_string("ion_collision_check");
        if (c == "reached")    ION_CHECK_REACHED = true;
        else if (c != "table") fatal("ion_collision_check must be 'table' (default) or 'reached'");
    }
    if (FREQUENCY <= 0 || L <= 0 || PRESSURE <= 0 || TEMPERATURE <= 0 || WEIGHT <= 0 || ELECTRODE_AREA <= 0)
        fatal("frequency_Hz, gap_m, pressure_Pa, T_gas_K, weight, electrode_area_m2 must be > 0");
    if (N_INIT < 1)           fatal("n_init must be >= 1");

    PERIOD      = 1.0 / FREQUENCY;
    DT_E        = PERIOD / static_cast<double>(N_T);
    DX          = L / static_cast<double>(N_G - 1);
    INV_DX      = 1.0 / DX;
    GAS_DENSITY = PRESSURE / (K_BOLTZMANN * TEMPERATURE);
    OMEGA       = TWO_PI * FREQUENCY;
    N_XT        = N_T / N_BIN;

    set_gas();                                            // reads the species-dependent keys
    read_stage_d();
    read_drive();
    read_meta();                                          // stage E (2026-10-31)
    read_recomb();                                        // He2+ recombination (2026-11-08)
    if (has_key("excitation_xt")) {                       // diagnostic only (measurement mode): exc_xt_<k>.dat
        const string v = get_string("excitation_xt");
        if (v == "on") EXC_XT = true;
        else if (v != "off") fatal("excitation_xt must be 'on' or 'off' (default)");
    }
    if (EXC_XT) {
        for (size_t k=0; k<gas.eproc.size(); ++k) if (gas.eproc[k].type == EProcType::EXCITATION) exc_proc.push_back(k);
        if (exc_proc.empty()) fatal("excitation_xt = on, but the gas has no excitation process");
    }
    check_all_keys_used();

    efield.assign(N_G, 0.0);  pot.assign(N_G, 0.0);
    e_density.assign(N_G, 0.0);  i_density.assign(N_G, 0.0);
    cumul_e_density.assign(N_G, 0.0);  cumul_i_density.assign(N_G, 0.0);
    for (auto *a : {&pot_xt, &efield_xt, &ne_xt, &ni_xt, &ue_xt, &ui_xt, &je_xt, &ji_xt, &powere_xt, &poweri_xt,
                    &meanee_xt, &meanei_xt, &counter_e_xt, &counter_i_xt, &ioniz_rate_xt}) a->assign(N_G * N_XT, 0.0);
    exc_rate_xt.assign(exc_proc.size(), xt_distr(N_G * N_XT, 0.0));
}

//----------------------------------------------------------------------//
//  calculation of total cross sections for electrons and ions          //
//----------------------------------------------------------------------//

void calc_total_cross_sections(void){
    sigma_tot_e.assign(CS_RANGES, 0.0f);
    sigma_ion_e.assign(CS_RANGES, 0.0f);
    for(size_t i{0}; i<CS_RANGES; ++i){
        float s = gas.eproc[0].sigma[i];
        for (size_t k{1}; k<gas.eproc.size(); ++k) s += gas.eproc[k].sigma[i];
        sigma_tot_e[i] = s * GAS_DENSITY;                                       // total macroscopic cross section of electrons
        float si = 0.0f;
        for (const auto &p : gas.eproc) if (p.type == EProcType::IONIZATION) si += p.sigma[i];
        sigma_ion_e[i] = si;
    }
    for (auto &sp : gas.ions){
        sp.sigma_tot.assign(CS_RANGES, 0.0f);
        for(size_t i{0}; i<CS_RANGES; ++i){
            float s = sp.proc[0].sigma[i];
            for (size_t k{1}; k<sp.proc.size(); ++k) s += sp.proc[k].sigma[i];
            sp.sigma_tot[i] = s * GAS_DENSITY;                                  // total macroscopic cross section of ions
        }
    }
}

//----------------------------------------------------------------------//
//  test of cross sections for electrons and ions                       //
//  (command line argument 'cs'): energy grid, then every table         //
//----------------------------------------------------------------------//

void test_cross_sections(void){
    ofstream f("cross_sections.dat");                             // cross sections saved in data file: cross_sections.dat
    f<<setprecision(9);                                           // enough digits to reproduce the float tables exactly
    ostream_iterator<float> tofile(f, "\n");

    for(size_t i{0}; i<CS_RANGES;++i){f<<i*DE_CS<<endl;}
    for(const auto & p:gas.eproc){
        cout<<">> eduPIC: cross_sections.dat: "<<p.name<<" (electron energy [eV])"<<endl;
        copy(p.sigma.begin(),p.sigma.end(),tofile);
    }
    for(const auto & sp:gas.ions){
        for(const auto & p:sp.proc){
            cout<<">> eduPIC: cross_sections.dat: "<<p.name<<" (centre-of-mass energy [eV])"<<endl;
            copy(p.sigma.begin(),p.sigma.end(),tofile);
        }
    }
    f.close();
}

//---------------------------------------------------------------------//
// find upper limit of collision frequencies                           //
//---------------------------------------------------------------------//

double max_electron_coll_freq (void){
    double e,v,nu,nu_max;
    nu_max = 0;
    for(size_t i{0}; i<CS_RANGES; ++i){
        e  = i * DE_CS;
        v  = sqrt(2.0 * e * EV_TO_J / E_MASS);
        nu = v * sigma_tot_e[i];
        if (nu > nu_max) {nu_max = nu;}
    }
    return nu_max;
}

double max_ion_coll_freq (const IonSpecies &sp, double e_cap = -1){   // e_cap >= 0: bins up to the one of e_cap [eV]
    if (sp.nu_const > 0) return sp.nu_const;              // Langevin: constant
    double e,g,nu,nu_max;
    nu_max = 0;
    const size_t i_end = (e_cap < 0) ? CS_RANGES
                       : min(static_cast<size_t>(CS_RANGES), static_cast<size_t>(e_cap / DE_CS + 0.5) + 1);
    for(size_t i{0}; i<i_end; ++i){
        e  = i * DE_CS;
        g  = sqrt(2.0 * e * EV_TO_J / sp.mu);
        nu = g * sp.sigma_tot[i];
        if (nu > nu_max) nu_max = nu;
    }
    return nu_max;
}

//---------------------------------------------------------------------//
// upper bounds of the collision frequencies for the null-collision    //
// scheme: a particle is looked up in the nearest 1 meV bin, so its    //
// energy can be up to half a bin above the bin centre; the speed is   //
// taken at the upper edge of each bin to make nu_max a strict bound   //
//---------------------------------------------------------------------//

void set_null_collision_bounds (void){
    NU_MAX_E = 0;
    for(size_t i{0}; i<CS_RANGES; ++i){
        double v = sqrt(2.0 * (i + 0.5) * DE_CS * EV_TO_J / E_MASS);
        NU_MAX_E = max(NU_MAX_E, v * static_cast<double>(sigma_tot_e[i]));
    }
    P_NULL_E = 1.0 - exp(- NU_MAX_E * DT_E);
    cout<<">> eduPIC: null collisions: electrons nu_max = "<<NU_MAX_E<<" 1/s, P = "<<P_NULL_E<<endl;
    for (auto &s : gas.ions){
        s.nu_max = 0;
        for(size_t i{0}; i<CS_RANGES; ++i){
            double g = sqrt(2.0 * (i + 0.5) * DE_CS * EV_TO_J / s.mu);
            s.nu_max = max(s.nu_max, g * static_cast<double>(s.sigma_tot[i]));
        }
        if (s.nu_const > 0) s.nu_max = s.nu_const;        // Langevin: exact bound
        s.p_null = 1.0 - exp(- s.nu_max * s.dt);
        cout<<">> eduPIC: null collisions: "<<s.name<<" nu_max = "<<s.nu_max<<" 1/s, P = "<<s.p_null<<endl;
    }
}

//----------------------------------------------------------------------//
// initialization of the simulation by placing a given number of        //
// electrons and ions (species 0) at random positions between the       //
// electrodes                                                           //
//----------------------------------------------------------------------//

void init(int nseed){
    IonSpecies &s = gas.ions[0];
    N_e = nseed;
    s.N = nseed;
    x_e.resize(nseed);
    s.x.resize(nseed);
    vx_e.resize(nseed, 0.0);                                      // initial velocity components of the electron
    vy_e.resize(nseed, 0.0);
    vz_e.resize(nseed, 0.0);
    s.vx.resize(nseed, 0.0);                                      // initial velocity components of the ion
    s.vy.resize(nseed, 0.0);
    s.vz.resize(nseed, 0.0);
    generate(x_e.begin(),x_e.end(),[=](){return L*R01(MTgen);});  // initial random position of the electron
    generate(s.x.begin(),s.x.end(),[=](){return L*R01(MTgen);});  // initial random position of the ion
    if (INIT_TE > 0) {                                            // optional Maxwellian velocities (no RNG calls otherwise)
        normal_distribution<> RE(0.0, sqrt(K_BOLTZMANN * INIT_TE / E_MASS));
        for (int k=0; k<nseed; ++k) { vx_e[k] = RE(MTgen); vy_e[k] = RE(MTgen); vz_e[k] = RE(MTgen); }
    }
    if (INIT_TI > 0) {
        normal_distribution<> RI(0.0, sqrt(K_BOLTZMANN * INIT_TI / s.mass));
        for (int k=0; k<nseed; ++k) { s.vx[k] = RI(MTgen); s.vy[k] = RI(MTgen); s.vz[k] = RI(MTgen); }
    }
}

//----------------------------------------------------------------------//
// e / gas atom collision: cold gas (target at rest, upstream) or, with  //
// electron_targets = thermal, target velocity (vax, vay, vaz) drawn by  //
// the caller; eindex is the bin of 1/2 m_e g^2, g = v_e - v_atom        //
// returns the index of the selected process in gas.eproc               //
//----------------------------------------------------------------------//

template<class RNG>
size_t collision_electron (RNG &rng, Spawn &spawn, double xe, double &vxe, double &vye, double &vze, const int &eindex,
                           double vax, double vay, double vaz){
    const double F1 = E_MASS   / (E_MASS + gas.mass);
    const double F2 = gas.mass / (E_MASS + gas.mass);
    double rnd;
    double g,g2,gx,gy,gz,wx,wy,wz,theta,phi;
    double chi,eta,chi2,eta2,sc,cc,se,ce,st,ct,sp,cp,energy,e_sc,e_ej;

    // calculate relative velocity before collision & velocity of the centre of mass

    if (THERMAL_E) {
        gx = vxe - vax;
        gy = vye - vay;
        gz = vze - vaz;
        wx = F1 * vxe + F2 * vax;
        wy = F1 * vye + F2 * vay;
        wz = F1 * vze + F2 * vaz;
    } else {                                         // cold gas (upstream arithmetic)
        gx = vxe;
        gy = vye;
        gz = vze;
        wx = F1 * vxe;
        wy = F1 * vye;
        wz = F1 * vze;
    }
    g  = sqrt(gx * gx + gy * gy + gz * gz);

    // find Euler angles

    if (gx == 0) {theta = 0.5 * PI;}
    else {theta = atan2(sqrt(gy * gy + gz * gz),gx);}
    if (gy == 0) {
        if (gz > 0){phi = 0.5 * PI;} else {phi = - 0.5 * PI;}
    } else {phi = atan2(gz, gy);}
    st  = sin(theta);
    ct  = cos(theta);
    sp  = sin(phi);
    cp  = cos(phi);

    // choose the type of collision based on the cross sections
    // (cumulative sums, the last process is taken if none of the others is selected)

    const size_t np = gas.eproc.size();
    double cum[16];
    if (np > 16) fatal("too many electron processes (max 16)");
    double t = 0.0;
    for (size_t k{0}; k<np; ++k) { t += gas.eproc[k].sigma[eindex]; cum[k] = t; }
    rnd  = rng.u01();
    size_t kp = 0;
    while (kp < np-1 && !(rnd < (cum[kp]/cum[np-1]))) kp++;
    const ElectronProcess &proc = gas.eproc[kp];

    // take into account energy loss in inelastic collisions
    // generate scattering and azimuth angles
    // in case of ionization handle the 'new' electron

    if (proc.type == EProcType::ELASTIC){            // elastic scattering
        chi = acos(1.0 - 2.0 * rng.u01());          // isotropic scattering
        eta = TWO_PI * rng.u01();                   // azimuthal angle
    } else if (proc.type == EProcType::EXCITATION){  // excitation
        energy = 0.5 * E_MASS * g * g;               // electron energy
        energy = fabs(energy - proc.threshold * EV_TO_J);  // subtract energy loss for excitation
        g = sqrt(2.0 * energy / E_MASS);             // relative velocity after energy loss
        chi = acos(1.0 - 2.0 * rng.u01());          // isotropic scattering
        eta = TWO_PI * rng.u01();                   // azimuthal angle
    } else {                                         // ionization
        energy = 0.5 * E_MASS * g * g;               // electron energy
        energy = fabs(energy - proc.threshold * EV_TO_J);  // subtract energy loss for ionization
        if (proc.model == IonizModel::OPAL) {
            e_ej = proc.w_ej * tan(rng.u01() * atan(energy/EV_TO_J / (2.0 * proc.w_ej))) * EV_TO_J;   // energy of the emitted electron
            e_sc = fabs(energy - e_ej);              // energy of incoming electron after collision
            g    = sqrt(2.0 * e_sc / E_MASS);        // relative velocity of incoming (original) electron
            g2   = sqrt(2.0 * e_ej / E_MASS);        // relative velocity of emitted (new) electron
            chi  = acos(sqrt(e_sc / energy));        // scattering angle for incoming electron
            chi2 = acos(sqrt(e_ej / energy));        // scattering angle for emitted electrons
            eta  = TWO_PI * rng.u01();              // azimuthal angle for incoming electron
            eta2 = eta + PI;                         // azimuthal angle for emitted electron
        } else {                                     // EQUAL_ISOTROPIC (Turner et al. 2013)
            e_sc = 0.5 * energy;                     // residual energy divided exactly equally
            e_ej = e_sc;
            g    = sqrt(2.0 * e_sc / E_MASS);
            g2   = g;
            chi  = acos(1.0 - 2.0 * rng.u01());     // isotropic scattering of the incoming electron
            eta  = TWO_PI * rng.u01();
            chi2 = acos(1.0 - 2.0 * rng.u01());     // isotropic, independent direction of the emitted electron
            eta2 = TWO_PI * rng.u01();
        }
        sc  = sin(chi2);
        cc  = cos(chi2);
        se  = sin(eta2);
        ce  = cos(eta2);
        gx  = g2 * (ct * cc - st * sc * ce);
        gy  = g2 * (st * cp * cc + ct * cp * sc * ce - sp * sc * se);
        gz  = g2 * (st * sp * cc + ct * sp * sc * ce + cp * sc * se);
        spawn.e.add(xe, wx + F2 * gx, wy + F2 * gy, wz + F2 * gz);   // add new electron
        const double vix = rng.rmb();                 // new ion: velocity is sampled from background thermal distribution
        const double viy = rng.rmb();                 // (drawn in this order, as upstream)
        const double viz = rng.rmb();
        spawn.ion[proc.product].add(xe, vix, viy, viz);
    }

    // scatter the primary electron

    sc  = sin(chi);
    cc  = cos(chi);
    se  = sin(eta);
    ce  = cos(eta);

    // compute new relative velocity:

    gx = g * (ct * cc - st * sc * ce);
    gy = g * (st * cp * cc + ct * cp * sc * ce - sp * sc * se);
    gz = g * (st * sp * cc + ct * sp * sc * ce + cp * sc * se);

    // post-collision velocity of the colliding electron

    vxe = wx + F2 * gx;
    vye = wy + F2 * gy;
    vze = wz + F2 * gz;
    return kp;
}

//----------------------------------------------------------------------//
// ion / gas atom collision                                             //
//----------------------------------------------------------------------//

template<class RNG>
void collision_ion (RNG &rng, const IonSpecies &s, double &vx_1, double &vy_1, double &vz_1,
                    double &vx_2, double &vy_2, double &vz_2, const int &e_index){
    const double F1 = s.mass   / (s.mass + gas.mass);  // = 0.5 for equal masses (upstream)
    const double F2 = gas.mass / (s.mass + gas.mass);
    double   g,gx,gy,gz,wx,wy,wz,rnd;
    double   theta,phi,chi,eta,st,ct,sp,cp,sc,cc,se,ce;

    // calculate relative velocity before collision
    // random Maxwellian target atom already selected (vx_2,vy_2,vz_2 velocity components of target atom come with the call)


    gx = vx_1-vx_2;
    gy = vy_1-vy_2;
    gz = vz_1-vz_2;
    g  = sqrt(gx * gx + gy * gy + gz * gz);
    wx = F1 * vx_1 + F2 * vx_2;
    wy = F1 * vy_1 + F2 * vy_2;
    wz = F1 * vz_1 + F2 * vz_2;

    // find Euler angles:

    if (gx == 0) {theta = 0.5 * PI;} else {theta = atan2(sqrt(gy * gy + gz * gz),gx);}
    if (gy == 0) {
        if (gz > 0){phi = 0.5 * PI;} else {phi = - 0.5 * PI;}
    } else {phi = atan2(gz, gy);}


    // determine the type of collision based on cross sections and generate scattering angle

    const size_t np = s.proc.size();
    double cum[16];
    if (np > 16) fatal("too many ion processes (max 16)");
    double t = 0.0;
    for (size_t k{0}; k<np; ++k) { t += s.proc[k].sigma[e_index]; cum[k] = t; }
    rnd = rng.u01();
    size_t kp = 0;
    while (kp < np-1 && !(rnd < (cum[kp]/cum[np-1]))) kp++;
    if  (s.proc[kp].type == IProcType::ISOTROPIC){         // isotropic scattering
        chi = acos(1.0 - 2.0 * rng.u01());                // isotropic scattering angle
    } else {                                               // backward scattering
        chi = PI;                                          // backward scattering angle
    }
    eta = TWO_PI * rng.u01();                             // azimuthal angle
    sc  = sin(chi);
    cc  = cos(chi);
    se  = sin(eta);
    ce  = cos(eta);
    st  = sin(theta);
    ct  = cos(theta);
    sp  = sin(phi);
    cp  = cos(phi);

    // compute new relative velocity:

    gx = g * (ct * cc - st * sc * ce);
    gy = g * (st * cp * cc + ct * cp * sc * ce - sp * sc * se);
    gz = g * (st * sp * cc + ct * sp * sc * ce + cp * sc * se);

    // post-collision velocity of the ion

    vx_1 = wx + F2 * gx;
    vy_1 = wy + F2 * gy;
    vz_1 = wz + F2 * gz;
}

//----------------------------------------------------------------------//
// collisions of all electrons in one time step (step 6 of do_one_cycle;//
// also used by run_swarm). Electrons created by an ionization are      //
// appended and tested in the same step (upstream behaviour).           //
// counts (optional): real collisions per process of gas.eproc          //
//----------------------------------------------------------------------//

// one electron: collision test and, if it collides, the collision (body of the upstream loop).
// Returns the process index, -1 for no collision, -2 if nu > nu_max (energy in err_energy).
// The velocities are passed to collision_electron as local copies: an ionization may append to vx_e etc.
// (mt19937 path), which may reallocate them; upstream passed vx_e[k] by reference, so the result was
// written through a dangling reference in that case (undefined behaviour, fixed 2026-10-18)

template<class RNG>
inline int collide_one_electron (RNG &rng, Spawn &spawn, size_t k, bool null_coll, bool screened, double &err_energy){
    double rnd = 0.0;
    if (null_coll || screened) {
        rnd = rng.u01();
        if (rnd >= P_NULL_E) return -1;            // null collision (null), or certainly no collision (screened)
    }
    // thermal targets: the target atom is drawn for candidates only, and the collision frequency uses the
    // relative velocity g = v - v_atom (energy 1/2 m_e g^2); nu <= nu_max still holds (bound over all bins)
    double vax = 0.0, vay = 0.0, vaz = 0.0;
    double gx = vx_e[k], gy = vy_e[k], gz = vz_e[k];
    if (THERMAL_E) {
        vax = rng.rmb();  vay = rng.rmb();  vaz = rng.rmb();
        gx -= vax;  gy -= vay;  gz -= vaz;
    }
    const double v_sqr    = gx * gx + gy * gy + gz * gz;
    const double velocity = sqrt(v_sqr);
    const double energy   = 0.5 * E_MASS * v_sqr / EV_TO_J;
    const size_t energy_index = min(static_cast<int>(energy / DE_CS + 0.5), CS_RANGES-1);
    const double nu = sigma_tot_e[energy_index] * velocity;
    bool collides;
    if (null_coll) {
        if (nu > NU_MAX_E) { err_energy = energy;  return -2; }
        collides = (rnd < P_NULL_E * nu / NU_MAX_E);
    } else if (screened) {
        if (nu > NU_MAX_E) { err_energy = energy;  return -2; }
        const double p_coll = 1 - exp(- nu * DT_E);    // collision probability for electrons, as per_particle
        collides = (rnd < p_coll);
    } else {
        const double p_coll = 1 - exp(- nu * DT_E);    // collision probability for electrons
        collides = (rng.u01() < p_coll);
    }
    if (!collides) return -1;
    double vxk = vx_e[k], vyk = vy_e[k], vzk = vz_e[k];
    const size_t kp = collision_electron(rng, spawn, x_e[k], vxk, vyk, vzk, energy_index, vax, vay, vaz);
    vx_e[k] = vxk;  vy_e[k] = vyk;  vz_e[k] = vzk;
    return static_cast<int>(kp);
}

void nu_max_error(double energy){
    fatal("electron at " + to_string(energy) + " eV has nu > nu_max (beyond the cross-section tables)");
}

// particles created in one chunk (philox path), appended to the global arrays in chunk order
struct ChunkBuf {
    vector<double>                 ex, evx, evy, evz;
    size_t                         en = 0;
    vector<array<vector<double>,4>> ix;                  // per ion species: x, vx, vy, vz
    vector<size_t>                 in;
    vector<Ullong>                 counts;
    Ullong                         ncoll = 0;
    void reset(size_t ns, size_t np){
        ex.clear();  evx.clear();  evy.clear();  evz.clear();  en = 0;
        ix.resize(ns);  for (auto &a : ix) for (auto &v : a) v.clear();
        in.assign(ns, 0);  counts.assign(np, 0);  ncoll = 0;
    }
    Spawn spawn(){
        Spawn sp;
        sp.e = {&ex, &evx, &evy, &evz, &en};
        for (size_t j=0; j<ix.size(); ++j) sp.ion.push_back({&ix[j][0], &ix[j][1], &ix[j][2], &ix[j][3], &in[j]});
        return sp;
    }
};

void append(vector<double> &dst, const vector<double> &src){ dst.insert(dst.end(), src.begin(), src.end()); }

void collide_electrons (vector<Ullong> *counts){
    // null-collision scheme: one random number R per particle; R < P_null selects a candidate, which collides
    // for real if R < P_null nu/nu_max, so P(real) = P_null nu/nu_max; energy is computed for candidates only
    // screened per-particle scheme: the same R, compared with p_coll = 1 - exp(-nu dt) as in per_particle;
    // since nu <= nu_max, p_coll <= P_null, so R >= P_null never collides and can be rejected before the
    // energy is computed. R is drawn at the same point of the random sequence as in per_particle (one per
    // electron, before any draw of collision_electron), so the result is identical to per_particle

    const bool null_coll = (COLL_SCHEME == CollScheme::NULL_COLLISION);
    const bool screened  = (COLL_SCHEME == CollScheme::PER_PARTICLE_SCREENED);
    double err_energy = 0;

    if (!USE_PHILOX) {                             // mt19937: serial, upstream order; electrons created by an
        MtRng rng;                                 // ionization are appended and tested in the same loop
        Spawn spawn;
        spawn.e = {&x_e, &vx_e, &vy_e, &vz_e, &N_e};
        for (auto &s : gas.ions) spawn.ion.push_back({&s.x, &s.vx, &s.vy, &s.vz, &s.N});
        for (size_t k=0; k<N_e; ++k){              // checking for occurrence of a collision for all electrons in every time step
            const int kp = collide_one_electron(rng, spawn, k, null_coll, screened, err_energy);
            if (kp == -2) nu_max_error(err_energy);
            if (kp >= 0) {                         // electron collision took place
                N_e_coll++;
                if (counts) (*counts)[kp]++;
            }
        }
        return;
    }

    // philox: chunks in parallel; new particles go to chunk buffers and are appended in chunk order; then the
    // new electrons are tested in the same step (as in the serial loop), repeated while new ones appear
    const size_t NS = gas.ions.size(), NP = gas.eproc.size();
    static vector<ChunkBuf> pool;
    size_t first = 0, last = N_e;
    while (first < last) {
        const size_t nch = (last - first + CHUNK - 1) / CHUNK;
        if (pool.size() < nch) pool.resize(nch);
        bool err = false;
        #pragma omp parallel for schedule(static)
        for (size_t c=0; c<nch; ++c){
            ChunkBuf &b = pool[c];
            b.reset(NS, NP);
            Spawn sp = b.spawn();
            const size_t k0 = first + c * CHUNK, k1 = min(last, k0 + CHUNK);
            for (size_t k=k0; k<k1; ++k){
                PhiloxRng rng(k, STEP_ID, PH_E_COLL);
                double e_err = 0;
                const int kp = collide_one_electron(rng, sp, k, null_coll, screened, e_err);
                if (kp == -2) {
                    #pragma omp critical
                    { err = true;  err_energy = e_err; }
                    continue;
                }
                if (kp >= 0) { b.ncoll++;  b.counts[kp]++; }
            }
        }
        if (err) nu_max_error(err_energy);
        for (size_t c=0; c<nch; ++c){
            const ChunkBuf &b = pool[c];
            append(x_e, b.ex);  append(vx_e, b.evx);  append(vy_e, b.evy);  append(vz_e, b.evz);  N_e += b.en;
            for (size_t j=0; j<NS; ++j){
                IonSpecies &s = gas.ions[j];
                append(s.x, b.ix[j][0]);  append(s.vx, b.ix[j][1]);  append(s.vy, b.ix[j][2]);  append(s.vz, b.ix[j][3]);
                s.N += b.in[j];
            }
            N_e_coll += b.ncoll;
            if (counts) for (size_t j=0; j<NP; ++j) (*counts)[j] += b.counts[j];
        }
        first = last;
        last  = N_e;
    }
}

//----------------------------------------------------------------------
// solve Poisson equation (Thomas algorithm)
//----------------------------------------------------------------------

void solve_Poisson (const xvector &rho1, const double &tt){
    const double A =  1.0;
    const double B = -2.0;
    const double C =  1.0;
    const double S = 1.0 / (2.0 * DX);
    const double ALPHA = -DX * DX / EPSILON0;
    static xvector g, w, f;
    g.resize(N_G); w.resize(N_G); f.resize(N_G);
    int  i;

    if (DRIVE_CURRENT && SIGMA_SET) {
        // current drive: the surface charge of the powered grid fixes E(0) = SIGMA / eps0. Gauss's law over each cell
        // gives the field at the cell midpoints (the half cell next to the grid holds rho1[0] DX / 2), and the
        // potential follows from the grounded grid, V(L) = 0. Equivalent to the tridiagonal system with its first
        // row replaced by the Neumann condition (Verboncoeur et al. 1993, eqs. 4-7)
        static xvector eh;
        eh.resize(N_G - 1);
        eh[0] = (SIGMA + rho1[0] * DX * 0.5) / EPSILON0;
        for (i=1; i<=N_G-2; ++i) eh[i] = eh[i-1] + rho1[i] * DX / EPSILON0;
        pot.back() = 0.0;
        for (i=N_G-2; i>=0; --i) pot[i] = pot[i+1] + eh[i] * DX;
    } else {

    // apply potential to the electrodes - boundary conditions

    pot.front() = VOLTAGE * cos(OMEGA * tt);    // potential at the powered electrode
    pot.back()  = 0.0;                          // potential at the grounded electrode

    // solve Poisson equation

    for(i=1; i<=N_G-2; ++i) f[i] = ALPHA * rho1[i];
    f[1] -= pot.front();
    f[N_G-2] -= pot.back();
    w[1] = C/B;
    g[1] = f[1]/B;
    for(i=2; i<=N_G-2; ++i){
        w[i] = C / (B - A * w[i-1]);
        g[i] = (f[i] - A * g[i-1]) / (B - A * w[i-1]);
    }
    pot[N_G-2] = g[N_G-2];
    for (i=N_G-3; i>0; --i) pot[i] = g[i] - w[i] * pot[i+1];    // potential at the grid points between the electrodes
    }

    // compute electric field

    for(i=1; i<=N_G-2; ++i) efield[i] = (pot[i-1] - pot[i+1]) * S;   // electric field at the grid points between the electrodes
    efield.front() = (pot[0]     - pot[1])     * INV_DX - rho1.front() * DX / (2.0 * EPSILON0);   // powered electrode
    efield.back()  = (pot[N_G-2] - pot[N_G-1]) * INV_DX + rho1.back()  * DX / (2.0 * EPSILON0);   // grounded electrode
    if (DRIVE_CURRENT && !SIGMA_SET) {                    // current drive, first solve: surface charge of this field
        SIGMA     = EPSILON0 * efield.front();
        SIGMA_SET = true;
    }
}

//---------------------------------------------------------------------//
// philox path: helpers for the parallel particle loops                 //
//---------------------------------------------------------------------//

inline int thread_id(void){
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline int max_threads(void){
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline size_t n_chunks(size_t n){ return (n + CHUNK - 1) / CHUNK; }

// sum of per-chunk partial arrays (nch x m, row-major) in chunk order: out[i] = sum_c part[c*m + i]
void sum_chunks(const vector<double> &part, size_t nch, size_t m, double *out){
    #pragma omp parallel for schedule(static)
    for (size_t i=0; i<m; ++i){
        double t = 0.0;
        for (size_t c=0; c<nch; ++c) t += part[c * m + i];
        out[i] = t;
    }
}

// as sum_chunks, for a call by all threads inside a parallel region (orphaned worksharing loop, implied barrier)
void sum_chunks_omp_for(const vector<double> &part, size_t nch, size_t m, double *out){
    #pragma omp for schedule(static)
    for (size_t i=0; i<m; ++i){
        double t = 0.0;
        for (size_t c=0; c<nch; ++c) t += part[c * m + i];
        out[i] = t;
    }
}

// per-thread integer-valued accumulators (EEPF, centre counter): exact in any order, merged once per cycle
vector<double> tl_eepf;
vector<Ullong> tl_center_count;

void merge_thread_accumulators(void){
    const int nt = static_cast<int>(tl_center_count.size());
    for (int th=0; th<nt; ++th){
        for (int i=0; i<N_EEPF; ++i) { eepf[i] += tl_eepf[th * N_EEPF + i];  tl_eepf[th * N_EEPF + i] = 0.0; }
        mean_energy_counter_center += tl_center_count[th];
        tl_center_count[th] = 0;
    }
}

//---------------------------------------------------------------------//
// philox path of do_one_cycle: one parallel region per RF cycle        //
//---------------------------------------------------------------------//
// Every thread handles one contiguous range of each particle array, the same range in all phases of a step
// (deposition, push with boundary test, collisions), so its particles stay in its own cache. The phases are
// separated by barriers; the serial parts (field solve, compaction offsets, appending new particles) run in
// 'single' blocks. A parallel region is opened once per cycle: opening one costs ~0.2 us per thread with
// libgomp on the development workstation, 2x AMD EPYC 9754 (7 us at 32 threads, 28 us at 128), a barrier ~3.5x less
// ([P1] Section 3.2).
// Deposition: fixed-point CIC weights, i.e. the fraction of a cell in units of 2^-32, summed in int64 (as the
// fixed-point force accumulation of Le Grand, Goetz, Walker, Comput. Phys. Commun. 184, 374 (2013)). Integer
// sums are exact in any order, so the densities do not depend on the thread ranges, and every particle
// deposits exactly 2^32 units. Weights differ from the floating-point CIC weights by < 2^-32 (relative
// deviation of the cell densities <= 3e-10 on the Ar reference state); no overflow below 2^31 particles per cell.
// Measurement mode: the ranges are made of whole chunks of CHUNK particles, and the diagnostic sums are
// formed per chunk and combined in chunk order, so they do not depend on the number of threads either.
// Results do not depend on the number of threads; electron and ion collisions and the push are identical
// to the per-chunk loops used before 2026-10-25 (same per-particle arithmetic and random numbers).

const double  FIX_SCALE = 4294967296.0;                   // 2^32 deposition units per particle
const int64_t FIX_ONE   = static_cast<int64_t>(1) << 32;

// range [lo, hi) of thread th of nt over n particles; whole_chunks: made of whole chunks of CHUNK particles
inline void thread_range(size_t n, bool whole_chunks, int th, int nt, size_t &lo, size_t &hi){
    if (whole_chunks) {
        const size_t nch = n_chunks(n);
        lo = min(n, nch * static_cast<size_t>(th) / static_cast<size_t>(nt) * CHUNK);
        hi = min(n, nch * static_cast<size_t>(th + 1) / static_cast<size_t>(nt) * CHUNK);
    } else {
        lo = n * static_cast<size_t>(th) / static_cast<size_t>(nt);
        hi = n * static_cast<size_t>(th + 1) / static_cast<size_t>(nt);
    }
}

// per-thread counters of one particle block (electrons or one ion species), one cache line each
struct alignas(64) ThreadCounts {
    size_t keep  = 0;                                     // particles inside [0, L] after the push
    Ullong lost_pow = 0, lost_gnd = 0;                    // particles lost at the electrodes
    Ullong thru_pow = 0, thru_gnd = 0;                    // grid electrodes: lost through a hole (included in lost_*)
    Ullong refl_pow = 0, refl_gnd = 0;                    // grid electrodes: electrons reflected (not lost)
    Ullong see_pow  = 0, see_gnd  = 0;                    // grid electrodes: secondary electrons emitted (ions)
    bool   refl_err = false;                              // a reflected electron is still outside [0, L]
    Ullong ncoll = 0;                                     // collisions
    size_t n_new = 0;                                     // electrons + ions created in this thread's collisions
    bool   err = false;                                   // nu > nu_max
    double err_energy = 0;
    double e_cm_max = 0;                                  // ions: highest CM energy of a collision test [eV]
    int64_t work = 0;                                     // field work on the particles in this step [2^-32 eV] (DRIVE_LOG)
};

//---------------------------------------------------------------------//
// drive: diagnostics and current-source state (philox path, serial    //
// parts of the step; see the DRIVE_CURRENT comment at the globals)    //
//---------------------------------------------------------------------//

// after every Poisson solve: V(0) samples, and the electrode current of the previous step from the charge balance of
// the powered grid, J = (sigma_now - sigma_prev - collected charge) / DT_E (into the grid from the circuit) [A/m^2]
void drive_after_poisson(void){
    const double v0  = pot.front();
    const double sig = DRIVE_CURRENT ? SIGMA : EPSILON0 * efield.front();
    DriveCycleSums &d = drive_sums;
    if (HAVE_PREV) {
        const double j  = (sig - SIG_PREV - QC_PREV) / DT_E;
        const double tm = Time - 0.5 * DT_E;
        d.j  += j;  d.jc += j * cos(OMEGA * tm);  d.js += j * sin(OMEGA * tm);  d.nj++;
        d.vj += 0.5 * (v0 + V_PREV) * j * DT_E;
    }
    d.v += v0;  d.vc += v0 * cos(OMEGA * Time);  d.vs += v0 * sin(OMEGA * Time);  d.nv++;
    V_PREV = v0;  SIG_PREV = sig;  HAVE_PREV = true;
}

// after the push of a step: charge reaching the powered grid plane (q_wire by the wires, q_thru through the holes,
// both counted as grid charge; n_thru_e / n_thru_i particles through the holes), DC choke and surface-charge update
// (current drive)
void drive_after_push(long long q_wire, long long q_thru, long long n_thru_e, long long n_thru_i){
    const double qc = static_cast<double>(q_wire + q_thru) * E_CHARGE * WEIGHT / ELECTRODE_AREA;   // [C/m^2]
    drive_sums.q_wire += q_wire;  drive_sums.q_thru += q_thru;
    if (V_PREV < 0) drive_sums.esc_e += n_thru_e;         // escaping phase: the potential behind the grid (~0)
    if (V_PREV > 0) drive_sums.esc_i += n_thru_i;         // attracts the particle away from the grid
    drive_sums.vq += V_PREV * static_cast<double>(q_thru) * E_CHARGE * WEIGHT / ELECTRODE_AREA;
    QC_PREV = qc;
    if (DRIVE_CURRENT) {
        if (DC_CHOKE > 0) J_SH += V_PREV * DT_E / DC_CHOKE;
        // exact integral of J_rf = -J0 sin(wt) over the step [Time, Time + DT_E]
        const double q_rf = J0_AMP * (cos(OMEGA * (Time + DT_E)) - cos(OMEGA * Time)) / OMEGA;
        SIGMA += q_rf - J_SH * DT_E + qc;
    }
}

// end of a cycle: powers, Fourier amplitudes (fundamental), means; power control; one line of drive_log.dat
void drive_end_of_cycle(void){
    DriveCycleSums &d = drive_sums;
    const double fw    = WEIGHT / ELECTRODE_AREA * EV_TO_J / FIX_WORK / PERIOD;   // [2^-32 eV per cycle] -> [W/m^2]
    const double p_e   = static_cast<double>(d.work_e) * fw;
    const double p_i   = static_cast<double>(d.work_i) * fw;
    const double p_src = d.vj / PERIOD;
    const double fq    = E_CHARGE * WEIGHT / ELECTRODE_AREA / PERIOD;              // [charges per cycle] -> [A/m^2]
    auto amp = [](double c, double s, long long n){ return n > 0 ? 2.0 * hypot(c, s) / static_cast<double>(n) : 0.0; };
    auto mean = [](double v, long long n){ return n > 0 ? v / static_cast<double>(n) : 0.0; };
    const double j0_used = J0_AMP;
    if (POWER_CONTROL) {
        P_ACCUM += p_e + p_i;  N_ACCUM++;
        if (N_ACCUM >= P_UPDATE_CYCLES) {
            const double pm = P_ACCUM / static_cast<double>(N_ACCUM);
            double f = (pm > 0) ? P_GAIN * (P_TARGET / pm - 1.0) : P_MAX_STEP;
            f = max(-P_MAX_STEP, min(P_MAX_STEP, f));
            J0_AMP *= 1.0 + f;
            P_ACCUM = 0;  N_ACCUM = 0;
        }
    }
    const bool header = !ifstream("drive_log.dat").good();
    ofstream f("drive_log.dat", ios_base::app);
    if (header) {
        f<<"# eduPIC drive log, one line per RF cycle (2026-10-26). V(0) and the electrode current J (into the powered grid"<<endl
         <<"# from the circuit) as A cos(wt + phi): amplitude, phase [rad], mean. P_abs = field work on the particles per"<<endl
         <<"# cycle; P_src = <V(0) J>; 1D energy balance P_abs = P_src + d(field energy)/dt. J_wire / J_thru = mean particle"<<endl
         <<"# current reaching the powered grid by the wires / through the holes (both counted as grid charge; positive:"<<endl
         <<"# positive charge into the grid); P_holes = -<V(0) J_thru>: power carried by the hole current (included in P_src)."<<endl
         <<"# J_esc_e / J_esc_i: charge current through the holes in the escaping phase (electrons at V(0) < 0, ions at V(0) > 0)."<<endl
         <<"# drive: 0 voltage, 1 current"<<endl
         <<"# cycle drive J0_used[A/m2] J0_next[A/m2] J_choke_end[A/m2] V1[V] phiV1 V_mean[V] J1[A/m2] phiJ1 J_mean[A/m2]"
         <<" P_abs_e[W/m2] P_abs_i[W/m2] P_abs[W/m2] P_src[W/m2] J_wire[A/m2] J_thru[A/m2] P_holes[W/m2] J_esc_e[A/m2] J_esc_i[A/m2]"<<endl;
    }
    f<<setprecision(10)<<scientific;
    f<<cycle<<" "<<(DRIVE_CURRENT ? 1 : 0)<<" "<<j0_used<<" "<<J0_AMP<<" "<<J_SH<<" "
     <<amp(d.vc, d.vs, d.nv)<<" "<<atan2(-d.vs, d.vc)<<" "<<mean(d.v, d.nv)<<" "
     <<amp(d.jc, d.js, d.nj)<<" "<<atan2(-d.js, d.jc)<<" "<<mean(d.j, d.nj)<<" "
     <<p_e<<" "<<p_i<<" "<<p_e + p_i<<" "<<p_src<<" "
     <<static_cast<double>(d.q_wire) * fq<<" "<<static_cast<double>(d.q_thru) * fq<<" "<<-d.vq / PERIOD<<" "
     <<-static_cast<double>(d.esc_e) * fq<<" "<<static_cast<double>(d.esc_i) * fq<<endl;
    d = DriveCycleSums();
}

// restart state of the drive: written with picdata.bin, read after it; exact (17 significant digits)
void save_drive_state(void){
    ofstream f("drive_state.dat");
    f<<"# eduPIC drive state: cycles_done drive_current sigma_set sigma[C/m2] J0[A/m2] J_choke[A/m2] P_accum[W/m2]"
       " n_accum have_prev V_prev[V] sigma_prev[C/m2] qc_prev[C/m2]"<<endl;
    f<<setprecision(17)<<scientific;
    f<<cycles_done<<" "<<DRIVE_CURRENT<<" "<<SIGMA_SET<<" "<<SIGMA<<" "<<J0_AMP<<" "<<J_SH<<" "<<P_ACCUM<<" "<<N_ACCUM<<" "
     <<HAVE_PREV<<" "<<V_PREV<<" "<<SIG_PREV<<" "<<QC_PREV<<endl;
}

void load_drive_state(void){
    ifstream f("drive_state.dat");
    if (!f) { cout<<">> eduPIC: drive_state.dat not found: the drive state starts from the particle state"<<endl;  return; }
    string line;
    getline(f, line);
    long long cd;  int dc, ss, hp;  double sig, j0, jsh, pa;  int na;
    f>>cd>>dc>>ss>>sig>>j0>>jsh>>pa>>na>>hp>>V_PREV>>SIG_PREV>>QC_PREV;
    if (!f) fatal("drive_state.dat: unreadable");
    if (cd != cycles_done) fatal("drive_state.dat is for cycle " + to_string(cd) + ", picdata.bin for cycle " + to_string(cycles_done));
    HAVE_PREV = hp;
    if (DRIVE_CURRENT && dc && DC_CHOKE <= 0 && jsh != 0.0) // guard (2026-11-02): without a choke a loaded choke current
        fatal("drive_state.dat has a choke current J_choke = " + to_string(jsh) + " A/m^2, but dc_choke_H_m2 is not set: "
              "it would flow as a constant DC current; set it to 0 in drive_state.dat (6th value) or give dc_choke_H_m2");
    if (DRIVE_CURRENT && dc) {                            // a current-driven state continues; otherwise sigma is set
        SIGMA = sig;  SIGMA_SET = ss;  J0_AMP = j0;  J_SH = jsh;  P_ACCUM = pa;  N_ACCUM = na;   // by the first solve
        cout<<">> eduPIC: drive state loaded: J0 = "<<J0_AMP<<" A/m^2 (input value replaced), J_choke = "<<J_SH<<" A/m^2"<<endl;
    }
}

//----------------------------------------------------------------------//
// stage E (2026-10-31, [P1] Section 2.6 and                         //
// Supplementary Section S4): metastables He* (2^3S + 2^1S lumped, index 0) and He2* //
// (a^3Sigma_u+, index 1) as 1D diffusion-reaction fluids [m^-3] on the //
// grid points, updated every META_EVERY electron steps (finite volume: //
// half cells at the grids, implicit diffusion and linear losses, the   //
// quadratic terms linearized with the old density). Sources: e-He      //
// triplet / singlet excitations of the MCC (fractions META_FTRIP /     //
// META_FSING). Losses: He* + 2He -> He2* + He (k3), pooling (beta,     //
// convention dn/dt = -beta n^2, one pair per event), He2* + M          //
// (META_DESTR), electron superelastic and stepwise ionization (MCC     //
// events at the update, constant-rate superelastic, Ralchenko 2008     //
// 2^3S ionization), kinetic flux META_WALLF n vbar to each grid (holes //
// tau and wires 1 - tau, all quenched; wires emit electrons with       //
// gamma*). Pooling pairs and secondary electrons are created as        //
// particles with a deterministic carry per cell / grid.                //
//----------------------------------------------------------------------//

bool    META_ON     = false;                              // key metastables = on (gas He, rng = philox, he2_conversion = on)
int     META_EVERY  = 0;                                  // key meta_update_steps: electron steps per update
double  META_DT     = 0;                                  // META_EVERY DT_E [s]
double  META_ACCEL  = 1.0;                                // key meta_accel: fluid time per update = META_ACCEL META_DT
                                                          // (spin-up; 1 = time accurate; particles always use META_DT)
double  META_FTRIP  = 1.0, META_FSING = 0.5;              // keys meta_triplet_fraction, meta_singlet_fraction
double  META_DN[2]  = {1.485e21, 1.078e21};               // keys meta_DN_He_m1s1, meta_DN_He2_m1s1: D N [1/(m s)]
                                                          // (Deloche 1976: D p0 = 420, 305 cm^2 Torr/s with p0 the pressure
                                                          // reduced to 273 K, p. 1161: D N = D p0 / (k 273.15 K); corrected
                                                          // 2026-11-02, before: 1.384e21, 1.005e21 (converted at 293 K))
double  META_D[2]   = {0, 0};                             // D [m^2/s] at the gas density
double  META_K3     = 1.7e-46;                            // key meta_k3_m6s (Myers & Cunningham 1977 I)
double  META_B11    = 1.8e-15;                            // key meta_beta11_m3s (Myers & Cunningham 1977 I)
double  META_B12    = 2.5e-15;                            // key meta_beta12_m3s (Deloche 1976)
double  META_B22    = 1.3e-16;                            // key meta_beta22_m3s (Myers & Cunningham 1977 II)
double  META_CHI[3] = {0.30, 0.15, 0.15};                 // keys meta_chi11/12/22: atomic-ion fraction of the pairs
                                                          // (Deloche: chi11 = 0.30; 0 < chi12, chi22 < 0.3: midpoint, to confirm)
double  META_DESTR  = 0.0;                                // key meta_he2_destruction_s: He2* + M -> 2He + M [1/s] (default 0)
double  META_GSUP[2] = {4.2e-15, 3.8e-15};                // keys meta_superelastic_He/He2_m3s (Deloche 1976 gamma1, gamma2)
bool    META_STEPWISE = true;                             // key meta_stepwise = on/off (Ralchenko 2008, 2^3S)
double  META_STEP_SCALE = 1.0;                            // key meta_stepwise_scale: multiplies sigma (code tests only)
double  META_GAMMA[2] = {0.9, 0.9};                       // keys meta_see_gamma.He/He2 (Dunning & Smith 1971)
double  META_WALLF  = 0.25;                               // key meta_wall_flux_factor: flux = META_WALLF n vbar (step 0)
double  META_U      = 0.0;                                // key meta_gas_velocity_m_s: plug-flow gas velocity [m/s], > 0 from
bool    META_U_KEY  = false;                              // the powered (x = 0) to the grounded grid (x = L); key present
                                                          // (2026-11-02)
double  META_E[2]   = {19.82, 17.9};                      // energy above 2 He(1^1S) [eV]: He* = triplet threshold of the
                                                          // e-He set; He2* key meta_he2_energy_eV (Deloche 1976 eqs. 25-40: 17.87-17.97)
const double META_I_HE  = 24.587;                         // ionization energy of He [eV]
const double META_D0_HE2P = 2.368;                        // He2+ dissociation energy [eV] (Holdener 2025)
const double META_I_STEP = 4.768;                         // ionization energy of He(2^3S) [eV] (Ralchenko 2008)
const double META_RAL_A[6] = {2.427e-01, -1.900e-01, 3.205e-01, 7.631e-01, -8.329e-01, -2.405e-01};
                                                          // Ralchenko 2008 Table 4, 2^3S (page image, 2026-10-31)
double  META_VBAR[2] = {0, 0};                            // mean thermal speeds [m/s]
int     META_PROC_TRIP = -1, META_PROC_SING = -1;         // indices of the triplet / singlet excitation in gas.eproc
int64_t META_WFRAC[2] = {0, 0};                           // fractions of the triplet / singlet as 2^32 fixed point
enum MetaPurpose : uint64_t { PH_META_E = 49, PH_META_POOL = 50, PH_META_SEE = 51 };

vector<double>  meta_n[2];                                // densities [m^-3] (state)
vector<double>  meta_pool_carry;                          // [3 channels][2 products][N_G] (state)
double          meta_see_carry[2] = {0, 0};               // [grid] (state)
vector<int64_t> meta_dep;                                 // [slot][3][N_G], slot = thread (or NT: serial loop);
                                                          // kinds: 0 He* source, 1 He* e-impact sink, 2 He2* sink
vector<array<Ullong,2>> meta_nexc;                        // [slot] triplet, singlet events since the last update
vector<array<Ullong,3>> meta_nmcc;                        // [thread] superelastic He*, He2*, stepwise
vector<double>  meta_nudt;                                // [thread] max nu META_DT of the electron-metastable test
double          META_NUDT_MAX = 0;                        // its maximum over the run (info.txt stability conditions)
vector<array<vector<double>,4>> meta_ebuf, meta_ibuf;     // [thread] electrons, He+ from stepwise ionization
size_t          meta_slots = 0;

struct MetaSums {                                         // areal [m^-2] fluid terms, particle counts
    double prod = 0, conv = 0, pool[2] = {0, 0}, lin[2] = {0, 0}, emcc[2] = {0, 0}, destr = 0;
    double hole[2][2] = {{0, 0}, {0, 0}}, wire[2][2] = {{0, 0}, {0, 0}};   // [species][grid]
    double inv0[2] = {0, 0}, clamp = 0;
    double flow[2] = {0, 0};                              // convective outflow with the gas (through the outflow grid holes)
    Ullong exc[2] = {0, 0}, sup[2] = {0, 0}, step = 0, pairs[2] = {0, 0}, see[2] = {0, 0}, updates = 0;
};
MetaSums meta_cyc;                                        // this cycle (meta_log.dat)
MetaSums meta_run;                                        // sums over the cycles of this run (info.txt, measurement mode)
double   meta_run_cycles = 0;
xt_distr meta_n_xt[2];                                    // measurement mode: XT densities He*, He2* (time integral over the
                                                          // steps of each bin of the density seen by the particles) [m^-3 steps]
vector<double> meta_acc;                                  // run means: [5][N_G] n1, n2, S1, pairs, k3 conversion; n updates
double meta_acc_n = 0;
vector<array<double,11>> meta_flux_t;                     // per update of the current cycle: t, hole/wire, convective fluxes

double meta_volume(size_t i){ return (i == 0 || i == static_cast<size_t>(N_G) - 1) ? 0.5 * DX : DX; }
double meta_inventory(int s){ double v = 0; for (size_t i=0; i<static_cast<size_t>(N_G); ++i) v += meta_volume(i) * meta_n[s][i]; return v; }

double meta_sigma_step(double e){                         // e + He(2^3S) -> He+ + 2e [m^2], Ralchenko 2008 eq. (9)
    if (e <= META_I_STEP) return 0.0;
    const double x = 1.0 - META_I_STEP / e;
    double s = META_RAL_A[0] * log(e / META_I_STEP), p = 1.0;
    for (int i=1; i<6; ++i) { p *= x;  s += META_RAL_A[i] * p; }
    return max(0.0, 1.0e-13 / (META_I_STEP * e) * s * 1.0e-4);
}

// one implicit step of V_i (n_i - n_old_i)/dt = D (n_{i+1} - 2 n_i + n_{i-1})/dx [interior faces] - h n_i [i = 0, N-1]
// + V_i (src_i - lin_i n_i), finite volumes V_i (half cells at the ends); Thomas algorithm. Returns clamped mass.
// Gas flow u [m/s] (advection, 2026-11-02): face flux of u n - D dn/dx by exponential fitting,
// F_{i+1/2} = (D/dx) [B(-P) n_i - B(P) n_{i+1}], P = u dx/D, B(z) = z/(e^z - 1) (exact for constant coefficients and no
// source between the nodes; B(0) = 1 gives the diffusive flux); inflow grid: no metastables in the gas, flux h n as before;
// outflow grid: h n + |u| n. u = 0 takes the original branch (byte-identical results).
double meta_solve(vector<double> &n, const vector<double> &src, const vector<double> &lin, double D, double h, double dt,
                  size_t N, double dx, double u = 0.0){
    vector<double> a(N), b(N), c(N), r(N);
    const double g = D / dx;
    if (u == 0.0) {
        for (size_t i=0; i<N; ++i){
            const double V = (i == 0 || i == N - 1) ? 0.5 * dx : dx;
            a[i] = (i > 0) ? -g : 0.0;
            c[i] = (i < N - 1) ? -g : 0.0;
            b[i] = V / dt + V * lin[i] + ((i > 0) ? g : 0.0) + ((i < N - 1) ? g : 0.0) + ((i == 0 || i == N - 1) ? h : 0.0);
            r[i] = V / dt * n[i] + V * src[i];
        }
    } else {
        const double P = u * dx / D;
        const double gp = g * P / expm1(P), gm = gp + g * P;           // g B(P), g B(-P) = g (B(P) + P)
        const size_t iout = (u > 0) ? N - 1 : 0;
        for (size_t i=0; i<N; ++i){
            const double V = (i == 0 || i == N - 1) ? 0.5 * dx : dx;
            a[i] = (i > 0) ? -gm : 0.0;                                 // -F_{i-1/2} in row i: -gB(-P) n_{i-1} + gB(P) n_i
            c[i] = (i < N - 1) ? -gp : 0.0;                             // +F_{i+1/2} in row i: gB(-P) n_i - gB(P) n_{i+1}
            b[i] = V / dt + V * lin[i] + ((i > 0) ? gp : 0.0) + ((i < N - 1) ? gm : 0.0) + ((i == 0 || i == N - 1) ? h : 0.0)
                 + ((i == iout) ? fabs(u) : 0.0);
            r[i] = V / dt * n[i] + V * src[i];
        }
    }
    for (size_t i=1; i<N; ++i){ const double m = a[i] / b[i-1];  b[i] -= m * c[i-1];  r[i] -= m * r[i-1]; }
    n[N-1] = r[N-1] / b[N-1];
    for (size_t i=N-1; i-- > 0; ) n[i] = (r[i] - c[i] * n[i+1]) / b[i];
    double clamped = 0;
    for (size_t i=0; i<N; ++i) if (n[i] < 0) { clamped -= ((i == 0 || i == N - 1) ? 0.5 * dx : dx) * n[i];  n[i] = 0; }
    return clamped;
}

void read_meta(void){                                     // after set_gas, read_stage_d, read_drive
    if (!has_key("metastables")) return;
    const string v = get_string("metastables");
    if (v == "off") return;
    if (v != "on") fatal("metastables must be 'on' or 'off' (default)");
    META_ON = true;
    if (GAS_NAME != "He")  fatal("metastables = on needs gas = He");
    if (!USE_PHILOX)       fatal("metastables = on needs rng = philox");
    if (!HE2_CONV)         fatal("metastables = on needs he2_conversion = on (pooling makes He2+; stage C first)");
    META_EVERY = static_cast<int>(get_int("meta_update_steps"));
    if (META_EVERY < 1 || N_T % META_EVERY != 0) fatal("meta_update_steps must be >= 1 and divide steps_per_cycle");
    META_DT = META_EVERY * DT_E;
    auto opt = [](const string &k, double &x, double lo, double hi){
        if (!has_key(k)) return;
        x = get_double(k);
        if (!(x >= lo && x <= hi)) fatal(k + " must be in [" + to_string(lo) + ", " + to_string(hi) + "]");
    };
    const double BIG = 1e300;
    opt("meta_accel", META_ACCEL, 1.0, 1e6);
    if (META_ACCEL != 1.0 && measurement_mode)            // XT densities and info.txt fluxes would mix fluid and real time
        fatal("meta_accel > 1 is refused in measurement mode (use meta_accel = 1 for measurements)");
    opt("meta_triplet_fraction", META_FTRIP, 0, 1);  opt("meta_singlet_fraction", META_FSING, 0, 1);
    opt("meta_DN_He_m1s1", META_DN[0], 1e-300, BIG);  opt("meta_DN_He2_m1s1", META_DN[1], 1e-300, BIG);
    opt("meta_k3_m6s", META_K3, 0, BIG);
    opt("meta_beta11_m3s", META_B11, 0, BIG);  opt("meta_beta12_m3s", META_B12, 0, BIG);  opt("meta_beta22_m3s", META_B22, 0, BIG);
    opt("meta_chi11", META_CHI[0], 0, 1);  opt("meta_chi12", META_CHI[1], 0, 1);  opt("meta_chi22", META_CHI[2], 0, 1);
    opt("meta_he2_destruction_s", META_DESTR, 0, BIG);
    opt("meta_superelastic_He_m3s", META_GSUP[0], 0, BIG);  opt("meta_superelastic_He2_m3s", META_GSUP[1], 0, BIG);
    opt("meta_see_gamma.He", META_GAMMA[0], 0, 1);  opt("meta_see_gamma.He2", META_GAMMA[1], 0, 1);
    opt("meta_wall_flux_factor", META_WALLF, 0, BIG);
    META_U_KEY = has_key("meta_gas_velocity_m_s");
    opt("meta_gas_velocity_m_s", META_U, -1e3, 1e3);
    if (META_U != 0.0 && fabs(META_U) < 1e-10) fatal("meta_gas_velocity_m_s: 0 < |u| < 1e-10 m/s is refused (use 0)");
    opt("meta_he2_energy_eV", META_E[1], 0, 1e3);         // upper bound E(He*) checked below, after the cross sections
    opt("meta_stepwise_scale", META_STEP_SCALE, 0, BIG);
    if (has_key("meta_stepwise")) {
        const string w = get_string("meta_stepwise");
        if (w == "off") META_STEPWISE = false; else if (w != "on") fatal("meta_stepwise must be 'on' (default) or 'off'");
    }
    if ((META_GAMMA[0] > 0 || META_GAMMA[1] > 0) && SEE_SPEED <= 0)
        fatal("meta_see_gamma > 0 needs see_energy_eV (the energy of the secondary electrons)");
    vector<size_t> exc;
    for (size_t k=0; k<gas.eproc.size(); ++k) if (gas.eproc[k].type == EProcType::EXCITATION) exc.push_back(k);
    if (exc.size() != 2) fatal("metastables = on needs exactly two e-He excitation processes (triplet and singlet sums)");
    const bool first_trip = gas.eproc[exc[0]].threshold < gas.eproc[exc[1]].threshold;
    META_PROC_TRIP = static_cast<int>(first_trip ? exc[0] : exc[1]);
    META_PROC_SING = static_cast<int>(first_trip ? exc[1] : exc[0]);
    META_E[0] = gas.eproc[META_PROC_TRIP].threshold;
    if (META_E[1] > META_E[0]) fatal("meta_he2_energy_eV must not exceed E(He*) = triplet threshold " + to_string(META_E[0]) + " eV");
    META_WFRAC[0] = llround(META_FTRIP * FIX_SCALE);
    META_WFRAC[1] = llround(META_FSING * FIX_SCALE);
    for (int s=0; s<2; ++s){
        META_D[s]    = META_DN[s] / GAS_DENSITY;
        META_VBAR[s] = sqrt(8.0 * K_BOLTZMANN * TEMPERATURE / (PI * (s + 1) * gas.mass));
        meta_n[s].assign(N_G, 0.0);
    }
    meta_pool_carry.assign(6 * static_cast<size_t>(N_G), 0.0);
    meta_acc.assign(5 * static_cast<size_t>(N_G), 0.0);
    for (int s=0; s<2; ++s) meta_n_xt[s].assign(static_cast<size_t>(N_G) * N_XT, 0.0);
    cout<<">> eduPIC: metastables: update every "<<META_EVERY<<" steps ("<<META_DT<<" s), accel "<<META_ACCEL
        <<", D = "<<META_D[0]<<" / "<<META_D[1]<<" m^2/s, k3 = "<<META_K3<<", beta11/12/22 = "<<META_B11<<" / "<<META_B12<<" / "
        <<META_B22<<", chi = "<<META_CHI[0]<<" / "<<META_CHI[1]<<" / "<<META_CHI[2]<<", destruction "<<META_DESTR
        <<" 1/s, superelastic "<<META_GSUP[0]<<" / "<<META_GSUP[1]<<", stepwise "<<(META_STEPWISE ? "on" : "off")
        <<", gamma* "<<META_GAMMA[0]<<" / "<<META_GAMMA[1]<<", wall factor "<<META_WALLF<<", E(He*) "<<META_E[0]
        <<" eV, E(He2*) "<<META_E[1]<<" eV"<<endl;
    if (META_U_KEY) cout<<">> eduPIC: metastables: gas velocity "<<META_U<<" m/s (plug flow, outflow at the "
                        <<(META_U >= 0 ? "grounded grid x = L" : "powered grid x = 0")<<")"<<endl;
}

void meta_alloc(int nt){                                  // per-thread buffers (philox cycle)
    if (meta_slots == static_cast<size_t>(nt) + 1) return;
    meta_slots = static_cast<size_t>(nt) + 1;
    meta_dep.assign(meta_slots * 3 * N_G, 0);
    meta_nexc.assign(meta_slots, {0, 0});
    meta_nmcc.assign(nt, {0, 0, 0});
    meta_nudt.assign(nt, 0.0);
    meta_ebuf.resize(nt);  meta_ibuf.resize(nt);
}

inline void meta_deposit(size_t slot, int kind, double x, int64_t frac){   // linear weighting, 2^32 fixed point x frac/2^32
    double rint;
    const double  rmod = modf(x * INV_DX, &rint);
    const size_t  p    = static_cast<size_t>(rint);
    const int64_t q    = static_cast<int64_t>(rmod * FIX_SCALE);
    int64_t *d = &meta_dep[(slot * 3 + kind) * N_G];
    if (frac == FIX_ONE) { d[p] += FIX_ONE - q;  d[p+1] += q; }
    else { d[p] += static_cast<int64_t>((static_cast<__int128>(FIX_ONE - q) * frac) >> 32);
           d[p+1] += static_cast<int64_t>((static_cast<__int128>(q) * frac) >> 32); }
}

inline void meta_on_collision(size_t slot, int kp, double x){   // called for every real electron collision
    if (kp == META_PROC_TRIP)      { meta_nexc[slot][0]++;  if (META_WFRAC[0] > 0) meta_deposit(slot, 0, x, META_WFRAC[0]); }
    else if (kp == META_PROC_SING) { meta_nexc[slot][1]++;  if (META_WFRAC[1] > 0) meta_deposit(slot, 0, x, META_WFRAC[1]); }
}

inline void iso_velocity(PhiloxRng &rng, double speed, double &vx, double &vy, double &vz){
    const double ct = 1.0 - 2.0 * rng.u01(), st = sqrt(max(0.0, 1.0 - ct * ct)), ph = TWO_PI * rng.u01();
    vx = speed * ct;  vy = speed * st * cos(ph);  vz = speed * st * sin(ph);
}

// part 1 of an update (every thread, its own electron range): electron - metastable collisions with the old densities
void meta_mcc_thread(int th, int nt, bool whole_chunks){
    size_t lo, hi;  thread_range(N_e, whole_chunks, th, nt, lo, hi);
    array<vector<double>,4> &eb = meta_ebuf[th], &ib = meta_ibuf[th];
    for (auto &v : eb) v.clear();
    for (auto &v : ib) v.clear();
    const double w_he_sigma = RMB_SIGMA;                  // He+ mass = atom mass (default): thermal like the gas atoms
    for (size_t k=lo; k<hi; ++k){
        double rint;
        const double rmod = modf(x_e[k] * INV_DX, &rint);
        const size_t p    = static_cast<size_t>(rint);
        const double n1 = (1.0 - rmod) * meta_n[0][p] + rmod * meta_n[0][p+1];
        const double n2 = (1.0 - rmod) * meta_n[1][p] + rmod * meta_n[1][p+1];
        if (n1 <= 0 && n2 <= 0) continue;
        const double v2 = vx_e[k] * vx_e[k] + vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k];
        const double v  = sqrt(v2), e = 0.5 * E_MASS * v2 / EV_TO_J;
        const double nu0 = META_GSUP[0] * n1, nu1 = META_GSUP[1] * n2;
        const double nu2 = META_STEPWISE ? META_STEP_SCALE * n1 * meta_sigma_step(e) * v : 0.0;
        const double nu  = nu0 + nu1 + nu2;
        if (nu <= 0) continue;
        if (nu * META_DT > meta_nudt[th]) meta_nudt[th] = nu * META_DT;
        PhiloxRng rng(k, STEP_ID, PH_META_E);
        if (rng.u01() >= 1.0 - exp(-nu * META_DT)) continue;
        const double r = rng.u01() * nu;
        if (r < nu0 + nu1) {                              // superelastic: the electron gains the excitation energy
            const int s = (r < nu0) ? 0 : 1;
            iso_velocity(rng, sqrt(2.0 * (e + META_E[s]) * EV_TO_J / E_MASS), vx_e[k], vy_e[k], vz_e[k]);
            meta_deposit(th, 1 + s, x_e[k], FIX_ONE);
            meta_nmcc[th][s]++;
        } else {                                          // stepwise ionization of He*: residual energy shared equally
            const double sp = sqrt(2.0 * max(0.0, 0.5 * (e - META_I_STEP)) * EV_TO_J / E_MASS);
            iso_velocity(rng, sp, vx_e[k], vy_e[k], vz_e[k]);
            double vx, vy, vz;  iso_velocity(rng, sp, vx, vy, vz);
            eb[0].push_back(x_e[k]);  eb[1].push_back(vx);  eb[2].push_back(vy);  eb[3].push_back(vz);
            ib[0].push_back(x_e[k]);  ib[1].push_back(w_he_sigma * rng.normal());
            ib[2].push_back(w_he_sigma * rng.normal());  ib[3].push_back(w_he_sigma * rng.normal());
            meta_deposit(th, 1, x_e[k], FIX_ONE);
            meta_nmcc[th][2]++;
        }
    }
}

void meta_emit_see(int g, Ullong n, uint64_t step){       // n secondary electrons from the wires of grid g (stage D law)
    if (n == 0) return;
    PhiloxRng rng(static_cast<uint64_t>(g), step, PH_META_SEE);
    for (Ullong i=0; i<n; ++i){
        const double ct = sqrt(1.0 - rng.u01()), st = sqrt(1.0 - ct * ct), ph = TWO_PI * rng.u01();
        const double vn = SEE_SPEED * ct, xe = vn * rng.u01() * DT_E;
        x_e.push_back(g == 0 ? xe : min(L - xe, X_MAX_IN));
        vx_e.push_back(g == 0 ? vn : -vn);
        vy_e.push_back(SEE_SPEED * st * cos(ph));  vz_e.push_back(SEE_SPEED * st * sin(ph));
        N_e++;
    }
    if (g == 0) {                                          // the emitted electrons leave +e on the powered grid: grid
        const double qc = static_cast<double>(n) * E_CHARGE * WEIGHT / ELECTRODE_AREA;   // charge, not source current
        if (DRIVE_CURRENT) SIGMA += qc;
        if (DRIVE_LOG) { QC_PREV += qc;  drive_sums.q_wire += static_cast<long long>(n); }   // collected-charge term of J
                                                          // (also with voltage drive + power_log, review 2026-11-02)
    }
}

// fluid step of the two metastable species over dtf [s] (used by meta_update_serial and the metamarch test mode):
// He*: source s1 = production - e-impact sink (explicit), losses k3 N^2 + pooling linearized with the old densities;
// He2*: source k3 N^2 n1 (new He*) - e-impact sink sk2, losses beta22 (linearized), mixed pooling with the new He*,
// destruction. Returns the clamped areal density [m^-2].
double meta_fluid_step(vector<double> &n1, vector<double> &n2, const vector<double> &s1, const vector<double> &sk2,
                       double dtf, size_t N, double dx){
    vector<double> lin(N), s2(N), lin2(N);
    const vector<double> n2old = n2;
    for (size_t i=0; i<N; ++i) lin[i] = META_K3 * GAS_DENSITY * GAS_DENSITY + META_B11 * n1[i] + 0.5 * META_B12 * n2old[i];
    const double h1 = META_WALLF * META_VBAR[0], h2 = META_WALLF * META_VBAR[1];
    double clamp = meta_solve(n1, s1, lin, META_D[0], h1, dtf, N, dx, META_U);
    for (size_t i=0; i<N; ++i){
        s2[i]   = META_K3 * GAS_DENSITY * GAS_DENSITY * n1[i] - sk2[i];
        lin2[i] = META_B22 * n2old[i] + 0.5 * META_B12 * n1[i] + META_DESTR;
    }
    clamp += meta_solve(n2, s2, lin2, META_D[1], h2, dtf, N, dx, META_U);
    return clamp;
}

// test mode ./atmPIC1D metamarch IN OUT (test T3 of analysis/meta_steady.py): marches meta_fluid_step with frozen
// sources to compare its fixed point with analysis/meta_steady.py. IN (text, SI units): line 1: N dx D1 D2 h1 h2 u
// k3N2 b11 b12 b22 destr dt nsteps; then N lines: S nu1 nu2 n1 n2 (He* source [m^-3 s^-1], e-impact frequencies
// [1/s], initial densities [m^-3]); the e-impact sinks nu n use the densities before each step, as the particle
// deposits do. OUT: N lines n1 n2 after nsteps steps. h = wall flux factor x vbar [m/s]. No input file is read.
int run_meta_march(const string &in, const string &out){
    ifstream f(in);
    if (!f.good()) { cerr<<"metamarch: cannot read "<<in<<endl;  return 1; }
    size_t N;  double dx, h1, h2, k3n2, dt;  long nsteps;
    f>>N>>dx>>META_D[0]>>META_D[1]>>h1>>h2>>META_U>>k3n2>>META_B11>>META_B12>>META_B22>>META_DESTR>>dt>>nsteps;
    GAS_DENSITY = 1.0;  META_K3 = k3n2;  META_WALLF = 1.0;  META_VBAR[0] = h1;  META_VBAR[1] = h2;
    vector<double> S(N), nu1(N), nu2(N), n1(N), n2(N), s1(N), sk2(N);
    for (size_t i=0; i<N; ++i) f>>S[i]>>nu1[i]>>nu2[i]>>n1[i]>>n2[i];
    if (!f) { cerr<<"metamarch: "<<in<<" too short"<<endl;  return 1; }
    double clamp = 0;
    for (long s=0; s<nsteps; ++s){
        for (size_t i=0; i<N; ++i){ s1[i] = S[i] - nu1[i] * n1[i];  sk2[i] = nu2[i] * n2[i]; }
        clamp += meta_fluid_step(n1, n2, s1, sk2, dt, N, dx);
    }
    ofstream o(out);
    o<<setprecision(17);
    for (size_t i=0; i<N; ++i) o<<n1[i]<<" "<<n2[i]<<"\n";
    cout<<"metamarch: "<<nsteps<<" steps, dt "<<dt<<" s, u "<<META_U<<" m/s, clamped "<<clamp<<" m^-2 -> "<<out<<endl;
    return 0;
}

// part 2 of an update (one thread): append the MCC products, fluid step, wall fluxes and SEE, pooling pairs, sums
void meta_update_serial(int nt, size_t t_in_cycle){
    const size_t N = static_cast<size_t>(N_G);
    for (int u=0; u<nt; ++u){                             // stepwise products, thread order = electron order
        append(x_e, meta_ebuf[u][0]);  append(vx_e, meta_ebuf[u][1]);  append(vy_e, meta_ebuf[u][2]);  append(vz_e, meta_ebuf[u][3]);
        N_e += meta_ebuf[u][0].size();
        IonSpecies &s1 = gas.ions[0];
        append(s1.x, meta_ibuf[u][0]);  append(s1.vx, meta_ibuf[u][1]);  append(s1.vy, meta_ibuf[u][2]);  append(s1.vz, meta_ibuf[u][3]);
        s1.N += meta_ibuf[u][0].size();
        META_NUDT_MAX = max(META_NUDT_MAX, meta_nudt[u]);  meta_nudt[u] = 0.0;
        for (int s=0; s<2; ++s) meta_cyc.sup[s] += meta_nmcc[u][s];
        meta_cyc.step += meta_nmcc[u][2];
        meta_nmcc[u] = {0, 0, 0};
    }
    vector<int64_t> tot(3 * N, 0);                        // deposits summed over the slots (exact integers)
    for (size_t sl=0; sl<meta_slots; ++sl){
        for (size_t q=0; q<3*N; ++q) tot[q] += meta_dep[sl * 3 * N + q];
        meta_cyc.exc[0] += meta_nexc[sl][0];  meta_cyc.exc[1] += meta_nexc[sl][1];
        meta_nexc[sl] = {0, 0};
    }
    fill(meta_dep.begin(), meta_dep.end(), 0);
    if (measurement_mode) {                               // XT densities: the densities held since the last update apply to
        const size_t t0 = t_in_cycle + 1 - static_cast<size_t>(META_EVERY);   // steps t0..t_in_cycle (same cycle)
        for (size_t b = t0 / static_cast<size_t>(N_BIN); b <= t_in_cycle / static_cast<size_t>(N_BIN); ++b){
            const size_t lo = max(t0, b * N_BIN), hi = min(t_in_cycle + 1, (b + 1) * N_BIN);
            const double w = static_cast<double>(hi - lo);                     // steps of this update in bin b
            for (int s=0; s<2; ++s) for (size_t p=0; p<N; ++p) meta_n_xt[s][p * N_XT + b] += w * meta_n[s][p];
        }
    }
    const double dtf = META_ACCEL * META_DT;              // fluid time step
    const double fw  = WEIGHT / ELECTRODE_AREA / FIX_SCALE;   // fixed-point units -> real particles per m^2
    vector<double> src(N), sink(N), sk2(N);
    // He*: source (rate density over the real time META_DT), e-impact sink (explicit), k3, pooling (linearized)
    vector<double> n1old = meta_n[0], n2old = meta_n[1];
    for (size_t i=0; i<N; ++i){
        const double V = meta_volume(i);
        src[i]  = static_cast<double>(tot[i]) * fw / (V * META_DT);
        sink[i] = static_cast<double>(tot[N + i]) * fw / (V * META_DT);
        sk2[i]  = static_cast<double>(tot[2 * N + i]) * fw / (V * META_DT);
    }
    vector<double> s1(N);
    for (size_t i=0; i<N; ++i) s1[i] = src[i] - sink[i];
    meta_cyc.clamp += meta_fluid_step(meta_n[0], meta_n[1], s1, sk2, dtf, N, DX);
    double prod = 0, emcc1 = 0, conv = 0, pool1 = 0;
    for (size_t i=0; i<N; ++i){
        const double V = meta_volume(i);
        prod  += V * src[i] * dtf;  emcc1 += V * sink[i] * dtf;
        conv  += V * META_K3 * GAS_DENSITY * GAS_DENSITY * meta_n[0][i] * dtf;
        pool1 += V * (META_B11 * n1old[i] + 0.5 * META_B12 * n2old[i]) * meta_n[0][i] * dtf;
    }
    double emcc2 = 0, pool2 = 0, destr = 0;
    for (size_t i=0; i<N; ++i) emcc2 += meta_volume(i) * sk2[i] * dtf;
    for (size_t i=0; i<N; ++i){
        const double V = meta_volume(i);
        pool2 += V * (META_B22 * n2old[i] + 0.5 * META_B12 * meta_n[0][i]) * meta_n[1][i] * dtf;
        destr += V * META_DESTR * meta_n[1][i] * dtf;
    }
    meta_cyc.prod += prod;  meta_cyc.conv += conv;  meta_cyc.pool[0] += pool1;  meta_cyc.pool[1] += pool2;
    meta_cyc.emcc[0] += emcc1;  meta_cyc.emcc[1] += emcc2;  meta_cyc.destr += destr;
    // wall fluxes [m^-2 s^-1] at x = 0 (g = 0) and x = L (g = 1): holes tau, wires 1 - tau (SEE)
    const double tau[2] = {TAU_POW, TAU_GND};
    array<double,11> ft{};
    ft[0] = (static_cast<double>(t_in_cycle) + 1.0) * DT_E;
    for (int g=0; g<2; ++g){
        double see = 0;
        for (int s=0; s<2; ++s){
            const double G = META_WALLF * META_VBAR[s] * meta_n[s][g == 0 ? 0 : N - 1];
            meta_cyc.hole[s][g] += tau[g] * G * dtf;  meta_cyc.wire[s][g] += (1.0 - tau[g]) * G * dtf;
            ft[1 + 4 * g + 2 * s] = tau[g] * G;  ft[2 + 4 * g + 2 * s] = (1.0 - tau[g]) * G;
            see += META_GAMMA[s] * (1.0 - tau[g]) * G * META_DT * ELECTRODE_AREA / WEIGHT;
        }
        meta_see_carry[g] += see;
        const Ullong ne = static_cast<Ullong>(meta_see_carry[g]);
        meta_see_carry[g] -= static_cast<double>(ne);
        meta_emit_see(g, ne, STEP_ID);
        meta_cyc.see[g] += ne;
    }
    if (META_U != 0.0) {                                  // convective outflow [m^-2 s^-1] through the outflow grid holes
        const size_t iout = (META_U > 0) ? N - 1 : 0;
        for (int s=0; s<2; ++s){ const double C = fabs(META_U) * meta_n[s][iout];
                                 meta_cyc.flow[s] += C * dtf;  ft[9 + s] = C; }
    }
    meta_flux_t.push_back(ft);
    // pooling pairs (real time META_DT): channels 11, 12, 22; products He+ (fraction chi) and He2+
    const double e_pair[3] = {2 * META_E[0], META_E[0] + META_E[1], 2 * META_E[1]};
    const double i_prod[2] = {META_I_HE, META_I_HE - META_D0_HE2P};
    IonSpecies &sa = gas.ions[0], &sm = gas.ions[1];
    const double sig_m = RMB_SIGMA / sqrt(2.0);           // thermal speed spread of He2+ (mass 2 m_He)
    for (size_t i=0; i<N; ++i){
        const double V = meta_volume(i);
        const double n1 = meta_n[0][i], n2 = meta_n[1][i];
        const double rate[3] = {0.5 * META_B11 * n1 * n1, 0.5 * META_B12 * n1 * n2, 0.5 * META_B22 * n2 * n2};
        const double x0 = max(0.0, (static_cast<double>(i) - 0.5) * DX), x1 = min(X_MAX_IN, (static_cast<double>(i) + 0.5) * DX);
        for (int c=0; c<3; ++c){
            for (int pr=0; pr<2; ++pr){
                double &cy = meta_pool_carry[(c * 2 + pr) * N + i];
                cy += rate[c] * (pr == 0 ? META_CHI[c] : 1.0 - META_CHI[c]) * V * ELECTRODE_AREA * META_DT / WEIGHT;
                const Ullong np = static_cast<Ullong>(cy);
                if (np == 0) continue;
                cy -= static_cast<double>(np);
                PhiloxRng rng(i * 8 + c * 2 + pr, STEP_ID, PH_META_POOL);
                const double sp = sqrt(2.0 * max(0.0, e_pair[c] - i_prod[pr]) * EV_TO_J / E_MASS);
                IonSpecies &si = (pr == 0) ? sa : sm;
                const double sg = (pr == 0) ? RMB_SIGMA : sig_m;
                for (Ullong m=0; m<np; ++m){
                    const double x = x0 + (x1 - x0) * rng.u01();
                    double vx, vy, vz;  iso_velocity(rng, sp, vx, vy, vz);
                    x_e.push_back(x);  vx_e.push_back(vx);  vy_e.push_back(vy);  vz_e.push_back(vz);  N_e++;
                    si.x.push_back(x);  si.vx.push_back(sg * rng.normal());  si.vy.push_back(sg * rng.normal());
                    si.vz.push_back(sg * rng.normal());  si.N++;
                }
                meta_cyc.pairs[pr] += np;
            }
        }
        meta_acc[i]         += n1;
        meta_acc[N + i]     += n2;
        meta_acc[2 * N + i] += src[i];
        meta_acc[3 * N + i] += rate[0] + rate[1] + rate[2];
        meta_acc[4 * N + i] += META_K3 * GAS_DENSITY * GAS_DENSITY * n1;
    }
    meta_acc_n += 1;
    meta_cyc.updates++;
}

void meta_end_of_cycle(void){                             // one line of meta_log.dat, budget residuals
    MetaSums &m = meta_cyc;
    const double inv[2] = {meta_inventory(0), meta_inventory(1)};
    // fluid budgets [m^-2]: d inventory = in - out (exact for the scheme up to rounding and clamping)
    const double r1 = (inv[0] - m.inv0[0]) - (m.prod - m.emcc[0] - m.conv - m.pool[0] - m.hole[0][0] - m.hole[0][1]
                                                - m.wire[0][0] - m.wire[0][1] - m.flow[0]);
    const double r2 = (inv[1] - m.inv0[1]) - (m.conv - m.emcc[1] - m.pool[1] - m.destr - m.hole[1][0] - m.hole[1][1]
                                                - m.wire[1][0] - m.wire[1][1] - m.flow[1]);
    const bool fresh = !ifstream("meta_log.dat").good();
    ofstream f("meta_log.dat", ios_base::app);
    if (fresh) f<<"# eduPIC metastables (stage E), one line per cycle. Areal quantities [m^-2] over the cycle (fluid time);"
                  " counts = superparticles\n# cycle inv_He inv_He2 prod conv_k3 pool_He pool_He2 emcc_He emcc_He2 destr"
                  " hole_He_pow hole_He_gnd wire_He_pow wire_He_gnd hole_He2_pow hole_He2_gnd wire_He2_pow wire_He2_gnd"
                  " resid_He resid_He2 clamp n_trip n_sing n_sup_He n_sup_He2 n_stepwise pairs_He+ pairs_He2+ see_pow see_gnd"
                  " updates"<<(META_U_KEY ? " flow_He_out flow_He2_out" : "")<<"\n";
    f<<setprecision(10)<<cycle<<" "<<inv[0]<<" "<<inv[1]<<" "<<m.prod<<" "<<m.conv<<" "<<m.pool[0]<<" "<<m.pool[1]<<" "
     <<m.emcc[0]<<" "<<m.emcc[1]<<" "<<m.destr;
    for (int s=0; s<2; ++s) f<<" "<<m.hole[s][0]<<" "<<m.hole[s][1]<<" "<<m.wire[s][0]<<" "<<m.wire[s][1];
    f<<" "<<r1<<" "<<r2<<" "<<m.clamp<<" "<<m.exc[0]<<" "<<m.exc[1]<<" "<<m.sup[0]<<" "<<m.sup[1]<<" "<<m.step<<" "
     <<m.pairs[0]<<" "<<m.pairs[1]<<" "<<m.see[0]<<" "<<m.see[1]<<" "<<m.updates;
    if (META_U_KEY) f<<" "<<m.flow[0]<<" "<<m.flow[1];     // convective outflow (key present only: old files unchanged)
    f<<"\n";
    // ground-grid flux, time resolved over this cycle (overwritten every cycle: the last cycle of the run stays)
    ofstream ft("meta_flux_t.dat");
    ft<<"# cycle "<<cycle<<": t in cycle [s], metastable fluxes [m^-2 s^-1]: powered grid holes He*, wires He*, holes He2*,"
        " wires He2*, then the same at the grounded grid"
     <<(META_U_KEY ? string("; convective flux u n He*, He2* at the outflow grid (") + (META_U >= 0 ? "grounded" : "powered")
                     + ", through its holes)" : string(""))<<"\n"<<setprecision(8);
    const size_t ncol = META_U_KEY ? 11 : 9;
    for (const auto &a : meta_flux_t){ for (size_t q=0; q<ncol; ++q) ft<<a[q]<<" ";  ft<<"\n"; }
    meta_flux_t.clear();
    for (int s=0; s<2; ++s){                              // run sums (info.txt)
        for (int g=0; g<2; ++g){ meta_run.hole[s][g] += m.hole[s][g];  meta_run.wire[s][g] += m.wire[s][g]; }
        meta_run.flow[s] += m.flow[s];  meta_run.pairs[s] += m.pairs[s];  meta_run.see[s] += m.see[s];
    }
    meta_run.prod += m.prod;  meta_run.conv += m.conv;  meta_run_cycles += 1;
    m = MetaSums();
    m.inv0[0] = inv[0];  m.inv0[1] = inv[1];
}

void meta_save_profile(void){                             // run means at the updates: x, n(He*), n(He2*), He* source,
    if (meta_acc_n <= 0) return;                          // pooling pair rate, k3 conversion rate [m^-3, m^-3 s^-1]
    ofstream f("meta_profile.dat");
    f<<"# eduPIC metastables, means over the "<<meta_acc_n<<" updates of this run: x [m] n_He n_He2 [m^-3] S_He pairs conv_k3"
       " [m^-3 s^-1]\n"<<setprecision(8);
    const size_t N = static_cast<size_t>(N_G);
    for (size_t i=0; i<N; ++i){
        f<<i * DX;
        for (int q=0; q<5; ++q) f<<" "<<meta_acc[q * N + i] / meta_acc_n;
        f<<"\n";
    }
}

const char META_MAGIC[8] = {'E','D','U','P','I','C','m','1'};
void meta_save_state(void){
    ofstream f("metastables.bin", ios::binary);
    f.write(META_MAGIC, 8);
    int32_t ng = N_G, cd = cycles_done;
    f.write(reinterpret_cast<char*>(&ng), 4);  f.write(reinterpret_cast<char*>(&cd), 4);
    for (int s=0; s<2; ++s) f.write(reinterpret_cast<char*>(meta_n[s].data()), N_G * sizeof(double));
    f.write(reinterpret_cast<char*>(meta_pool_carry.data()), meta_pool_carry.size() * sizeof(double));
    f.write(reinterpret_cast<char*>(meta_see_carry), 2 * sizeof(double));
    f.write(reinterpret_cast<char*>(meta_cyc.inv0), 2 * sizeof(double));
}
void meta_load_state(void){                               // after load_particle_data; absent: start from zero densities
    ifstream f("metastables.bin", ios::binary);
    if (!f.good()) { cout<<">> eduPIC: metastables: no metastables.bin, starting from zero densities"<<endl;  return; }
    char mg[8];  f.read(mg, 8);
    if (!equal(mg, mg + 8, META_MAGIC)) fatal("metastables.bin: wrong format");
    int32_t ng, cd;  f.read(reinterpret_cast<char*>(&ng), 4);  f.read(reinterpret_cast<char*>(&cd), 4);
    if (ng != N_G) fatal("metastables.bin: n_grid differs");
    if (cd != cycles_done) fatal("metastables.bin: written after cycle " + to_string(cd) + ", picdata.bin after " + to_string(cycles_done));
    for (int s=0; s<2; ++s) f.read(reinterpret_cast<char*>(meta_n[s].data()), N_G * sizeof(double));
    f.read(reinterpret_cast<char*>(meta_pool_carry.data()), meta_pool_carry.size() * sizeof(double));
    f.read(reinterpret_cast<char*>(meta_see_carry), 2 * sizeof(double));
    f.read(reinterpret_cast<char*>(meta_cyc.inv0), 2 * sizeof(double));
    if (!f) fatal("metastables.bin: file too short");
    cout<<">> eduPIC: metastables loaded (cycle "<<cd<<"): inventories "<<meta_inventory(0)<<" / "<<meta_inventory(1)<<" m^-2"<<endl;
}

// solver self-tests (./atmPIC1D metatest; tests E1, E4, E6, Supplementary Section S4):
// no input file
//----------------------------------------------------------------------//
//  He2+ volume recombination (2026-11-08, [P1] Section 2.5)                                          //
//  He2+ + e (+ He or + e) -> products. Rate coefficient alpha(T_e, n_e) [m^3/s]; inside the formulas cm units  //
//  as in the papers (T in K, densities in cm^-3), converted to SI here.                                        //
//  deloche (default; Deloche et al. 1976 pp. 1164-1165, central values):                                       //
//      alpha = alpha_c + k0 n0 (T/293)^-x + ke n_e (T/293)^-y, alpha_c 0, k0 5e-27 cm6/s, x 1, ke 4.0e-20 cm6/s, y 4 //
//  stevefelt (sensitivity): alpha = k0 n0 + Stevefelt et al. 1975 eq. (29) (p. 1250, collisional-radiative):    //
//      1.55e-10 T^-0.63 + 6.0e-9 T^-2.18 n_e^0.37 + 3.8e-9 T^-4.5 n_e [cm3/s]; k0 default 0.5e-27 cm6/s       //
//      (our reading of Bates 1984 Table 1 at 1 atm)                                                            //
//  T is floored at T_gas:            electrons collide with a 300 K gas, lower values are sampling noise.   //
//----------------------------------------------------------------------//

enum class RecombModel { DELOCHE, STEVEFELT };
bool        RECOMB_ON     = false;                        // key recombination = on (he2_conversion = on, rng = philox)
RecombModel RECOMB_MODEL  = RecombModel::DELOCHE;         // key recomb_model = deloche | stevefelt
double      RECOMB_AC     = 0.0;                          // alpha_c [cm^3/s] (deloche)
double      RECOMB_K0     = 5.0e-27;                      // neutral-stabilized k0 [cm^6/s] (stevefelt default 0.5e-27)
double      RECOMB_X      = 1.0;                          // exponent of the neutral term (deloche)
double      RECOMB_KE     = 4.0e-20;                      // electron-stabilized ke [cm^6/s] (deloche)
double      RECOMB_Y      = 4.0;                          // exponent of the electron term (deloche)
int         RECOMB_EVERY  = 400;                          // test interval [electron steps] (U4)
double      RECOMB_SMOOTH = 5.0e-6;                       // smoothing width of n_e and T_e [m] (U3)
double      RECOMB_F1     = 0.70;                         // fraction of events giving He* (U2, Deloche p. 1165)
double      RECOMB_F2     = 0.0;                          // fraction giving He2* (U2; > 0 not implemented)

// rate coefficient [m^3/s]; T_K electron temperature [K] (floored at t_gas), ne, n0 [m^-3]
double recomb_alpha(RecombModel m, double T_K, double ne, double n0, double t_gas,
                    double ac, double k0, double x, double ke, double y){
    const double T = max(T_K, t_gas);
    if (m == RecombModel::DELOCHE)
        return ac * 1.0e-6 + k0 * 1.0e-12 * n0 * pow(T / 293.0, -x) + ke * 1.0e-12 * ne * pow(T / 293.0, -y);
    const double nec = ne * 1.0e-6;                       // cm^-3
    const double acr = 1.55e-10 * pow(T, -0.63) + 6.0e-9 * pow(T, -2.18) * pow(nec, 0.37) + 3.8e-9 * pow(T, -4.5) * nec;
    return k0 * 1.0e-12 * n0 + acr * 1.0e-6;
}
double recomb_alpha(double T_K, double ne){               // with the run's model, keys and gas
    return recomb_alpha(RECOMB_MODEL, T_K, ne, GAS_DENSITY, TEMPERATURE, RECOMB_AC, RECOMB_K0, RECOMB_X, RECOMB_KE, RECOMB_Y);
}

void read_recomb(void){                                   // after read_meta
    if (!has_key("recombination")) return;
    const string v = get_string("recombination");
    if (v == "off") return;
    if (v != "on") fatal("recombination must be 'on' or 'off' (default)");
    RECOMB_ON = true;
    if (GAS_NAME != "He") fatal("recombination = on needs gas = He");
    if (!USE_PHILOX)      fatal("recombination = on needs rng = philox");
    if (!HE2_CONV)        fatal("recombination = on needs he2_conversion = on (He2+ recombination)");
    auto opt = [](const string &k, double &x, double lo, double hi){
        if (!has_key(k)) return;
        x = get_double(k);
        if (!(x >= lo && x <= hi)) fatal(k + " must be in [" + to_string(lo) + ", " + to_string(hi) + "]");
    };
    if (has_key("recomb_model")) {
        const string m = get_string("recomb_model");
        if (m == "stevefelt") { RECOMB_MODEL = RecombModel::STEVEFELT;  RECOMB_K0 = 0.5e-27; }
        else if (m != "deloche") fatal("recomb_model must be 'deloche' (default) or 'stevefelt'");
    }
    opt("recomb_k0_cm6_s", RECOMB_K0, 0, 1e-20);
    if (RECOMB_MODEL == RecombModel::DELOCHE) {           // the other keys are not read for stevefelt (refused as unknown)
        opt("recomb_alpha_c_cm3_s", RECOMB_AC, 0, 1e-3);        // wide bound: artificial values for code tests
        opt("recomb_x", RECOMB_X, 0, 10);  opt("recomb_ke_cm6_s", RECOMB_KE, 0, 1e-15);  opt("recomb_y", RECOMB_Y, 0, 10);
    }
    if (has_key("recomb_every_steps")) RECOMB_EVERY = static_cast<int>(get_int("recomb_every_steps"));
    const int nsub2 = gas.ions.back().n_sub;              // He2+ subcycle: removed ion and electron deposited together
    if (RECOMB_EVERY < 1 || RECOMB_EVERY % nsub2 != 0 || N_T % RECOMB_EVERY != 0)
        fatal("recomb_every_steps must be a multiple of ion_subcycles.He2+ (" + to_string(nsub2) + ") and divide steps_per_cycle");
    opt("recomb_smooth_m", RECOMB_SMOOTH, 0, 0.1 * L);
    recomb_xt.assign(static_cast<size_t>(N_G) * N_XT, 0.0);   // measurement mode: event counts, normalized in norm_all_xt
    opt("recomb_frac_He", RECOMB_F1, 0, 1);  opt("recomb_frac_He2", RECOMB_F2, 0, 1);
    if (RECOMB_F1 + RECOMB_F2 > 1) fatal("recomb_frac_He + recomb_frac_He2 must be <= 1");
    if (RECOMB_F2 > 0) fatal("recomb_frac_He2 > 0 is not implemented (the fluid has no direct He2* source)");
    if (RECOMB_F1 > 0 && !META_ON) fatal("recomb_frac_He > 0 needs metastables = on (or set recomb_frac_He = 0)");
    const double dtr = RECOMB_EVERY * DT_E;
    cout<<">> eduPIC: He2+ recombination ("<<(RECOMB_MODEL == RecombModel::DELOCHE ? "deloche" : "stevefelt")
        <<"), tested every "<<RECOMB_EVERY<<" steps ("<<dtr<<" s), smoothing "<<RECOMB_SMOOTH<<" m, products He* "<<RECOMB_F1
        <<", He2* "<<RECOMB_F2<<endl;
    cout<<">> eduPIC: alpha [m^3/s] = "<<recomb_alpha(300.0, 1e18)<<" (300 K, 1e18 m^-3), "<<recomb_alpha(600.0, 1e18)
        <<" (600 K, 1e18 m^-3), "<<recomb_alpha(300.0, 1e19)<<" (300 K, 1e19 m^-3); T_e floored at "<<TEMPERATURE<<" K"<<endl;
}

// event step ([P1] Section 2.5), at the end of steps t with (t + 1) % RECOMB_EVERY == 0, after the
// conversion; RECOMB_EVERY is a multiple of the He2+ subcycle, so the removed He2+ and electron are both missing from the
// deposition of step t + 1 and the deposited charge stays exact. Cells j = [j DX, (j+1) DX), j = 0 .. N_G - 2.
// (1) per-thread electron sums per cell in fixed point (count, sum v x 2^10, sum v^2 in m^2/s^2): integer sums, exact in
// any order, so the result does not depend on the thread count; (2) merged per cell; (3) serial: sums pooled over the
// 2h+1 cells around j, h = round(recomb_smooth_m / (2 DX)), give n_e,j and T_e,j = m_e (<v^2> - <v>^2) / (3 k_B) (U3),
// alpha_j (T floored at T_gas) and P_j = 1 - exp(-alpha_j n_e,j RECOMB_EVERY DT_E); (4) each He2+ k in cell j recombines
// if u < P_j, u from philox (k, step, PH_RECOMB); (5) serial, events in ion order: an electron of the same cell is
// removed, the m-th of the cell in array order, m = floor(u' c_j), u' from one philox stream per cell (j, step,
// PH_RECOMB_E), redrawn if already taken; with no electron left in the cell the event is lost (counted, ion kept);
// ions and electrons compacted preserving order; a fraction RECOMB_F1 of He* per event deposited into the He* source
// (kind 0, serial slot) at the position of the ion. Kinetic energies of the removed pairs logged (recomb_log.dat).

enum RecombPurpose : uint64_t { PH_RECOMB = 52, PH_RECOMB_E = 53 };
struct RecombSums {
    Ullong tests = 0, events = 0, noelec = 0, redraw = 0;
    __int128 psum = 0;                                    // sum of P over the tested ions, units 2^-50
    double e_e = 0, e_i = 0;                              // kinetic energy of the removed electrons, ions [eV per superparticle]
};
RecombSums rc_cyc, rc_run;                                // this cycle (recomb_log.dat), this run (info.txt)
double rc_run_cycles = 0;
const double RC_PSCALE = 0x1.0p50;
const double RC_VSCALE = 1024.0;                          // fixed point of the velocity sums: 2^-10 m/s
vector<int64_t>  rc_cnt, rc_sv[3];                        // [thread][cell]
vector<__int128> rc_svv;                                  // [thread][cell]
vector<int64_t>  rc_C, rc_V[3];                           // [cell]
vector<__int128> rc_VV;                                   // [cell]
vector<double>   rc_P;                                    // [cell]
vector<vector<array<size_t,2>>> rc_ev;                    // [thread] events (ion index, cell)
vector<Ullong>   rc_noel;                                 // [thread] events lost: no electron in the cell
vector<__int128> rc_ps;                                   // [thread] sum of P, units 2^-50

inline size_t rc_cell(double x){ return min(static_cast<size_t>(x * INV_DX), static_cast<size_t>(N_G) - 2); }

void recomb_alloc(int nt){
    const size_t NC = static_cast<size_t>(N_G) - 1, M = static_cast<size_t>(nt) * NC;
    if (rc_cnt.size() == M) return;
    rc_cnt.assign(M, 0);  for (auto &v : rc_sv) v.assign(M, 0);  rc_svv.assign(M, 0);
    rc_C.assign(NC, 0);  for (auto &v : rc_V) v.assign(NC, 0);  rc_VV.assign(NC, 0);  rc_P.assign(NC, 0.0);
    rc_ev.assign(nt, {});  rc_noel.assign(nt, 0);  rc_ps.assign(nt, 0);
}

void recomb_cells_thread(int th, int nt, bool whole_chunks){       // (1)
    const size_t NC = static_cast<size_t>(N_G) - 1, o = static_cast<size_t>(th) * NC;
    int64_t *cn = &rc_cnt[o], *s0 = &rc_sv[0][o], *s1 = &rc_sv[1][o], *s2 = &rc_sv[2][o];
    __int128 *sq = &rc_svv[o];
    fill(cn, cn + NC, 0);  fill(s0, s0 + NC, 0);  fill(s1, s1 + NC, 0);  fill(s2, s2 + NC, 0);  fill(sq, sq + NC, 0);
    size_t lo, hi;  thread_range(N_e, whole_chunks, th, nt, lo, hi);
    for (size_t k=lo; k<hi; ++k){
        const size_t j = rc_cell(x_e[k]);
        cn[j]++;
        s0[j] += llround(vx_e[k] * RC_VSCALE);  s1[j] += llround(vy_e[k] * RC_VSCALE);  s2[j] += llround(vz_e[k] * RC_VSCALE);
        sq[j] += llround(vx_e[k] * vx_e[k] + vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k]);
    }
}

void recomb_merge_cells(int th, int nt){                  // (2), cells split over the threads
    const size_t NC = static_cast<size_t>(N_G) - 1;
    const size_t lo = NC * th / nt, hi = NC * (th + 1) / nt;
    for (size_t j=lo; j<hi; ++j){
        int64_t c = 0, v0 = 0, v1 = 0, v2 = 0;  __int128 q = 0;
        for (int u=0; u<nt; ++u){
            const size_t i = static_cast<size_t>(u) * NC + j;
            c += rc_cnt[i];  v0 += rc_sv[0][i];  v1 += rc_sv[1][i];  v2 += rc_sv[2][i];  q += rc_svv[i];
        }
        rc_C[j] = c;  rc_V[0][j] = v0;  rc_V[1][j] = v1;  rc_V[2][j] = v2;  rc_VV[j] = q;
    }
}

void recomb_probabilities(void){                          // (3), serial
    const size_t NC = static_cast<size_t>(N_G) - 1;
    const size_t h = static_cast<size_t>(llround(RECOMB_SMOOTH / (2.0 * DX)));
    const double dtr = RECOMB_EVERY * DT_E;
    for (size_t j=0; j<NC; ++j){
        const size_t lo = (j > h) ? j - h : 0, hi = min(NC - 1, j + h);
        int64_t c = 0, v[3] = {0, 0, 0};  __int128 q = 0;
        for (size_t i=lo; i<=hi; ++i){ c += rc_C[i];  for (int d=0; d<3; ++d) v[d] += rc_V[d][i];  q += rc_VV[i]; }
        if (c == 0) { rc_P[j] = 0.0;  continue; }
        const double cd = static_cast<double>(c);
        const double ne = cd * WEIGHT / (ELECTRODE_AREA * DX * static_cast<double>(hi - lo + 1));    // [m^-3]
        double var = static_cast<double>(q) / cd;
        for (int d=0; d<3; ++d){ const double m = static_cast<double>(v[d]) / RC_VSCALE / cd;  var -= m * m; }
        const double T = E_MASS * max(0.0, var) / (3.0 * K_BOLTZMANN);                            // [K]
        rc_P[j] = -expm1(-recomb_alpha(T, ne) * ne * dtr);
    }
}

void recomb_ions_thread(int th, int nt, bool whole_chunks){        // (4)
    const IonSpecies &s2 = gas.ions[1];
    vector<array<size_t,2>> &ev = rc_ev[th];
    ev.clear();
    Ullong noel = 0;  __int128 ps = 0;
    size_t lo, hi;  thread_range(s2.N, whole_chunks, th, nt, lo, hi);
    for (size_t k=lo; k<hi; ++k){
        const size_t j = rc_cell(s2.x[k]);
        const double P = rc_P[j];
        if (P <= 0) continue;
        ps += llround(P * RC_PSCALE);
        PhiloxRng rng(k, STEP_ID, PH_RECOMB);
        if (rng.u01() < P) { if (rc_C[j] > 0) ev.push_back({k, j});  else noel++; }
    }
    rc_noel[th] = noel;  rc_ps[th] = ps;
}

template <class V> void rc_remove_sorted(V &a, const vector<size_t> &rm){  // remove the sorted indices rm, order kept
    size_t w = rm[0], r = rm[0], q = 0;
    for (; r<a.size(); ++r){
        if (q < rm.size() && rm[q] == r) { q++;  continue; }
        a[w++] = a[r];
    }
    a.resize(w);
}

// meas: also add each event to recomb_xt (time bin t_index), linear weights of the removed ion's position on the two
// grid points of its cell, as the ionisation counts of ioniz_rate_xt (rc_cell clamps x = L into the last cell)
void recomb_events_serial(int nt, bool meas = false, size_t t_index = 0){   // (5)
    IonSpecies &s2 = gas.ions[1];
    rc_cyc.tests += s2.N;
    vector<array<size_t,2>> ev;
    for (int u=0; u<nt; ++u){
        ev.insert(ev.end(), rc_ev[u].begin(), rc_ev[u].end());
        rc_cyc.noelec += rc_noel[u];  rc_cyc.psum += rc_ps[u];
    }
    if (ev.empty()) return;
    map<size_t, vector<size_t>> cell_e;                   // electrons of the event cells, in array order
    for (const auto &e : ev) cell_e[e[1]];
    for (size_t k=0; k<N_e; ++k){
        auto it = cell_e.find(rc_cell(x_e[k]));
        if (it != cell_e.end()) it->second.push_back(k);
    }
    map<size_t, PhiloxRng> rng;
    map<size_t, vector<char>> taken;
    map<size_t, size_t> ntaken;
    vector<size_t> rm_e, rm_i;
    const int64_t frac = llround(RECOMB_F1 * static_cast<double>(FIX_ONE));
    for (const auto &e : ev){
        const size_t k = e[0], j = e[1];
        const vector<size_t> &list = cell_e[j];
        const size_t c = list.size();
        if (ntaken[j] == c) { rc_cyc.noelec++;  continue; }
        auto r = rng.find(j);
        if (r == rng.end()) { r = rng.emplace(j, PhiloxRng(j, STEP_ID, PH_RECOMB_E)).first;  taken[j].assign(c, 0); }
        vector<char> &tk = taken[j];
        size_t m;
        while (true) {
            m = min(static_cast<size_t>(r->second.u01() * static_cast<double>(c)), c - 1);
            if (!tk[m]) break;
            rc_cyc.redraw++;
        }
        tk[m] = 1;  ntaken[j]++;
        const size_t ke = list[m];
        rm_e.push_back(ke);  rm_i.push_back(k);
        rc_cyc.e_e += 0.5 * E_MASS * (vx_e[ke] * vx_e[ke] + vy_e[ke] * vy_e[ke] + vz_e[ke] * vz_e[ke]) / EV_TO_J;
        rc_cyc.e_i += 0.5 * s2.mass * (s2.vx[k] * s2.vx[k] + s2.vy[k] * s2.vy[k] + s2.vz[k] * s2.vz[k]) / EV_TO_J;
        if (META_ON && frac > 0) meta_deposit(static_cast<size_t>(nt), 0, s2.x[k], frac);
        if (meas) {
            const double rmod = s2.x[k] * INV_DX - static_cast<double>(j);
            recomb_xt[j*N_XT+t_index]     += (1.0-rmod);
            recomb_xt[(j+1)*N_XT+t_index] += rmod;
        }
        rc_cyc.events++;
    }
    if (rm_i.empty()) return;
    sort(rm_e.begin(), rm_e.end());                       // ion indices are already ascending (thread order)
    rc_remove_sorted(x_e, rm_e);  rc_remove_sorted(vx_e, rm_e);  rc_remove_sorted(vy_e, rm_e);  rc_remove_sorted(vz_e, rm_e);
    N_e -= rm_e.size();
    rc_remove_sorted(s2.x, rm_i);  rc_remove_sorted(s2.vx, rm_i);  rc_remove_sorted(s2.vy, rm_i);  rc_remove_sorted(s2.vz, rm_i);
    s2.N -= rm_i.size();
}

void recomb_end_of_cycle(void){                           // one line of recomb_log.dat
    const bool fresh = !ifstream("recomb_log.dat").good();
    ofstream f("recomb_log.dat", ios_base::app);
    if (fresh) f<<"# He2+ recombination per RF cycle (docs/proposal_recombination.md): cycle, He2+ tests, expected events"
                  " (sum of P), events, events lost (no electron in the cell), redraws, He* source [m^-2], events [m^-2],"
                  " kinetic energy removed with the electrons, with the ions [eV m^-2]"<<endl;
    const double wa = WEIGHT / ELECTRODE_AREA;
    f<<setprecision(10)<<scientific;
    f<<cycle<<" "<<rc_cyc.tests<<" "<<static_cast<double>(rc_cyc.psum) / RC_PSCALE<<" "<<rc_cyc.events<<" "<<rc_cyc.noelec
     <<" "<<rc_cyc.redraw<<" "<<static_cast<double>(rc_cyc.events) * RECOMB_F1 * wa<<" "<<static_cast<double>(rc_cyc.events) * wa
     <<" "<<rc_cyc.e_e * wa<<" "<<rc_cyc.e_i * wa<<endl;
    rc_run.tests += rc_cyc.tests;  rc_run.events += rc_cyc.events;  rc_run.noelec += rc_cyc.noelec;
    rc_run.redraw += rc_cyc.redraw;  rc_run.psum += rc_cyc.psum;  rc_run.e_e += rc_cyc.e_e;  rc_run.e_i += rc_cyc.e_i;
    rc_run_cycles += 1;
    rc_cyc = RecombSums();
}

// test R2 (tests/recomb_r2.py): decay of a uniform, field-free, motionless plasma (n_e = n(He2+)) under
// the event step itself (recomb_cells_thread ... recomb_events_serial, one thread), for both models at two T_e; the
// N(t) printed here is compared by tests/recomb_r2.py with n_{k+1} = n_k exp(-alpha(T_e, n_k) n_k dt_R).
// Synthetic set-up (no input file): 100 cells, 2000 electrons and 2000 He2+ per cell on average at 1e19 m^-3 (uniform
// random positions), Maxwellian electrons at T_e, gas 1 atm, 300 K; 1000 tests with dt_R = 2 / (alpha_0 n_0) / 1000.
int run_recomb_decay_test(void){
    N_G = 101;  L = 1.0e-4;  DX = L / (N_G - 1);  INV_DX = 1.0 / DX;  ELECTRODE_AREA = 1.0e-4;
    TEMPERATURE = 300.0;  GAS_DENSITY = 101325.0 / (K_BOLTZMANN * TEMPERATURE);
    const double n_init = 1.0e19;
    const size_t NP = 200000;
    WEIGHT = n_init * ELECTRODE_AREA * L / static_cast<double>(NP);
    META_ON = false;  RECOMB_EVERY = 1;
    gas.ions.assign(2, IonSpecies());
    gas.ions[1].name = "He2+";  gas.ions[1].mass = 2.0 * HE_MASS;
    recomb_alloc(1);
    cout<<setprecision(12)<<scientific;
    cout<<"# recombtest decay R2: model T_K n_gas_m3 n_init_m3 dt_R_s test N_e N_He2+ (cells "<<N_G - 1<<", W "<<WEIGHT
        <<", A "<<ELECTRODE_AREA<<" m^2, L "<<L<<" m)"<<endl;
    int icase = 0;
    for (RecombModel m : {RecombModel::DELOCHE, RecombModel::STEVEFELT})
        for (double T_eV : {0.03, 0.1}){
            RECOMB_MODEL = m;
            RECOMB_AC = 0;  RECOMB_X = 1;  RECOMB_KE = 4.0e-20;  RECOMB_Y = 4;
            RECOMB_K0 = (m == RecombModel::DELOCHE) ? 5.0e-27 : 0.5e-27;
            const double T_K = T_eV * EV_TO_J / K_BOLTZMANN, sv = sqrt(K_BOLTZMANN * T_K / E_MASS);
            const double a0 = recomb_alpha(T_K, n_init), dtr = 2.0 / (a0 * n_init) / 1000.0;
            DT_E = dtr;
            N_e = NP;  x_e.resize(NP);  vx_e.resize(NP);  vy_e.resize(NP);  vz_e.resize(NP);
            IonSpecies &s2 = gas.ions[1];
            s2.N = NP;  s2.x.resize(NP);  s2.vx.assign(NP, 0.0);  s2.vy.assign(NP, 0.0);  s2.vz.assign(NP, 0.0);
            for (size_t k=0; k<NP; ++k){
                PhiloxRng r(k, static_cast<uint64_t>(icase), 99);
                x_e[k] = r.u01() * L;  vx_e[k] = sv * r.normal();  vy_e[k] = sv * r.normal();  vz_e[k] = sv * r.normal();
                s2.x[k] = r.u01() * L;
            }
            rc_cyc = RecombSums();
            const char *mn = (m == RecombModel::DELOCHE) ? "deloche" : "stevefelt";
            for (int i=0; i<=1000; ++i){
                if (i % 50 == 0) cout<<"decay "<<mn<<" "<<T_K<<" "<<GAS_DENSITY<<" "<<n_init<<" "<<dtr<<" "<<i<<" "<<N_e<<" "<<s2.N<<endl;
                if (i == 1000) break;
                STEP_ID = static_cast<uint64_t>(icase) * 100000 + static_cast<uint64_t>(i);
                recomb_cells_thread(0, 1, false);
                recomb_merge_cells(0, 1);
                recomb_probabilities();
                recomb_ions_thread(0, 1, false);
                recomb_events_serial(1);
            }
            cout<<"# "<<mn<<" "<<T_K<<" K: events "<<rc_cyc.events<<", expected "<<static_cast<double>(rc_cyc.psum) / RC_PSCALE
                <<", lost "<<rc_cyc.noelec<<", redraws "<<rc_cyc.redraw<<endl;
            icase++;
        }
    return 0;
}

int run_recomb_test(void){                                // test R1: alpha of both models at fixed points, default keys
    const double n0 = 101325.0 / (K_BOLTZMANN * 300.0);   // 1 atm, 300 K [m^-3]
    cout<<setprecision(17)<<scientific;
    cout<<"# recombtest R1: model T_K ne_m3 n0_m3 alpha_m3_s (defaults: deloche ac 0 k0 5e-27 x 1 ke 4e-20 y 4;"
          " stevefelt k0 0.5e-27; T floor 300 K)"<<endl;
    for (double T : {100.0, 300.0, 350.0, 700.0, 3000.0})
        for (double ne : {1e15, 1e18, 9e18}){
            cout<<"deloche "<<T<<" "<<ne<<" "<<n0<<" "<<recomb_alpha(RecombModel::DELOCHE, T, ne, n0, 300.0, 0.0, 5e-27, 1.0, 4e-20, 4.0)<<endl;
            cout<<"stevefelt "<<T<<" "<<ne<<" "<<n0<<" "<<recomb_alpha(RecombModel::STEVEFELT, T, ne, n0, 300.0, 0, 0.5e-27, 0, 0, 0)<<endl;
        }
    return 0;
}

int run_meta_tests(void){
    int fails = 0;
    auto report = [&](const string &name, double err, double tol){
        const bool ok = fabs(err) <= tol;  if (!ok) fails++;
        cout<<(ok ? "PASS " : "FAIL ")<<name<<": "<<scientific<<setprecision(3)<<err<<" (tol "<<tol<<")"<<endl;
    };
    const size_t N = 801;  const double Lg = 1e-3, dx = Lg / (N - 1), D = 6e-5;
    // E1a: cosine mode with h = 0 (Neumann) is an exact eigenvector of the discrete operator:
    // lambda = (2D/dx^2)(1 - cos(pi dx/L)); backward Euler factor 1/(1 + (lambda + k) dt) per step
    {
        const double k = 1.0e5, dt = 1.0e-7;
        vector<double> n(N), src(N, 0.0), lin(N, k);
        for (size_t i=0; i<N; ++i) n[i] = 2.0 + cos(PI * i * dx / Lg);       // offset: n > 0 (no clamping); the constant is
        const double lam = 2 * D / (dx * dx) * (1 - cos(PI * dx / Lg));       // the eigenvector with eigenvalue 0
        for (int s=0; s<50; ++s) meta_solve(n, src, lin, D, 0.0, dt, N, dx);
        const double f = pow(1.0 / (1.0 + (lam + k) * dt), 50), f0 = pow(1.0 / (1.0 + k * dt), 50);
        double e = 0;  for (size_t i=0; i<N; ++i) e = max(e, fabs(n[i] - 2.0 * f0 - f * cos(PI * i * dx / Lg)));
        report("E1a cosine mode, 50 implicit steps vs exact discrete decay (max abs error)", e, 1e-12);
        report("E1a discrete eigenvalue vs D (pi/L)^2 (relative, O(dx^2))", lam / (D * PI * PI / (Lg * Lg)) - 1.0, 1e-5);
    }
    // E1b: uniform source, no volume loss, Robin flux h n at both ends: steady n = S x (L - x)/(2D) + S L/(2h), exact for
    // the finite-volume scheme (quadratic profile)
    {
        const double S = 1e24, h = 0.25 * 1.2e3;
        vector<double> n(N, 0.0), src(N, S), lin(N, 0.0);
        for (int s=0; s<200; ++s) meta_solve(n, src, lin, D, h, 1.0, N, dx);   // dt = 1 s: steady
        double e = 0;
        for (size_t i=0; i<N; ++i){ const double x = i * dx, ex = S * x * (Lg - x) / (2 * D) + S * Lg / (2 * h);
                                    e = max(e, fabs(n[i] / ex - 1.0)); }
        report("E1b uniform source + Robin ends, steady state vs analytic (max rel. error)", e, 1e-9);
    }
    // E1c: conservation: no source, no volume loss, Robin ends: inventory change = wall outflow h (n0 + nN) dt exactly
    {
        const double h = 300.0, dt = 2e-9;
        vector<double> n(N), src(N, 0.0), lin(N, 0.0);
        for (size_t i=0; i<N; ++i) n[i] = 1e19 * (1.0 + sin(3.0 * i * dx / Lg));
        auto inv = [&](const vector<double> &v){ double s = 0; for (size_t i=0; i<N; ++i) s += ((i == 0 || i == N - 1) ? 0.5 : 1.0) * dx * v[i]; return s; };
        double emax = 0;
        for (int s=0; s<100; ++s){ const double i0 = inv(n);  meta_solve(n, src, lin, D, h, dt, N, dx);
                                   emax = max(emax, fabs((i0 - inv(n)) / (h * (n[0] + n[N-1]) * dt) - 1.0)); }
        report("E1c inventory change = wall outflow, 100 steps (max rel. error)", emax, 1e-9);
    }
    // E4: pooling in a uniform box (h = 0): dn/dt = -beta n^2, n = n0 / (1 + beta n0 t). The linearized implicit step
    // n_new = n_old / (1 + beta n_old dt) gives 1/n_new = 1/n_old + beta dt: exact at any dt (to rounding)
    {
        const double beta = 1.8e-15, n0 = 1e20, T = 2e-5;
        double err[2];
        for (int r=0; r<2; ++r){
            const int ns = 200 << r;  const double dt = T / ns;
            vector<double> n(N, n0), src(N, 0.0), lin(N);
            for (int s=0; s<ns; ++s){ for (size_t i=0; i<N; ++i) lin[i] = beta * n[i];  meta_solve(n, src, lin, D, 0.0, dt, N, dx); }
            err[r] = n[N/2] / (n0 / (1 + beta * n0 * T)) - 1.0;
        }
        report("E4 pooling, dt = T/200: relative error (exact scheme)", err[0], 1e-12);
        report("E4 pooling, dt = T/400: relative error (exact scheme)", err[1], 1e-12);
    }
    // E6 (advection): steady D n'' - u n' - k n + S = 0 with flux F = u n - D n',
    // F(0) = -(h + max(-u,0)) n(0), F(L) = (h + max(u,0)) n(L) (no metastables in the inflowing gas). Analytic solution
    // n = S/k + A e^{r1 (x-L)} + B e^{r2 x}, r1,2 = (u +- sqrt(u^2 + 4 D k))/(2D); second-order convergence in dx.
    {
        const double S = 1e24, k = 1e5, h = 300.0;
        auto steady = [&](size_t M, double u){
            const double d = Lg / (M - 1);
            vector<double> n(M, 0.0), src(M, S), lin(M, k);
            for (int s=0; s<20; ++s) meta_solve(n, src, lin, D, h, 1.0, M, d, u);
            const double q = sqrt(u * u + 4 * D * k), r1 = (u + q) / (2 * D), r2 = (u - q) / (2 * D);
            const double a0 = h + max(-u, 0.0), aL = h + max(u, 0.0), c0 = u + a0, cL = u - aL;
            const double e1 = exp(-r1 * Lg), e2 = exp(r2 * Lg);
            const double m11 = e1 * (c0 - D * r1), m12 = c0 - D * r2, m21 = cL - D * r1, m22 = e2 * (cL - D * r2);
            const double y1 = -c0 * S / k, y2 = -cL * S / k, det = m11 * m22 - m12 * m21;
            const double A = (y1 * m22 - m12 * y2) / det, B = (m11 * y2 - m21 * y1) / det;
            double e = 0;
            for (size_t i=0; i<M; ++i){ const double x = i * d, ex = S / k + A * exp(r1 * (x - Lg)) + B * exp(r2 * x);
                                        e = max(e, fabs(n[i] / ex - 1.0)); }
            return e;
        };
        // the O(dx^2) error at n_grid 801 (~4e-4: decay length sqrt(D/k) = 24 um = 20 cells) is that of the u = 0 scheme
        for (double u : {0.0, 0.42, 2.0, -2.0}){
            const double e1 = steady(101, u), e2 = steady(201, u), e3 = steady(N, u);
            const string tag = "E6a u = " + to_string(u).substr(0, 5) + " m/s: ";
            report(tag + "steady state vs analytic, n_grid 801 (max rel. error)", e3, 1e-3);
            report(tag + "convergence order from n_grid 101 -> 201 (log2 ratio - 2)", log2(e1 / e2) - 2.0, 0.1);
        }
    }
    // E6b: conservation with flow, both signs: no source or volume loss; inventory change = (h (n0 + nN) + |u| n_out) dt
    for (double u : {0.42, -0.42, 50.0}){
        const double h = 300.0, dt = 2e-9;
        vector<double> n(N), src(N, 0.0), lin(N, 0.0);
        for (size_t i=0; i<N; ++i) n[i] = 1e19 * (1.0 + sin(3.0 * i * dx / Lg));
        auto inv = [&](const vector<double> &v){ double s = 0; for (size_t i=0; i<N; ++i) s += ((i == 0 || i == N - 1) ? 0.5 : 1.0) * dx * v[i]; return s; };
        double emax = 0;
        for (int s=0; s<100; ++s){ const double i0 = inv(n);  meta_solve(n, src, lin, D, h, dt, N, dx, u);
                                   const double out = h * (n[0] + n[N-1]) + fabs(u) * n[u > 0 ? N - 1 : 0];
                                   emax = max(emax, fabs((i0 - inv(n)) / (out * dt) - 1.0)); }
        report("E6b u = " + to_string(u).substr(0, 5) + " m/s: inventory change = wall + convective outflow, 100 steps (max rel. error)",
               emax, 1e-9);
    }
    // E6c: mirror symmetry: u < 0 with mirrored data gives the mirrored solution of u > 0 (to rounding)
    {
        const double h = 300.0, dt = 1e-8, u = 0.42;
        vector<double> n(N), m(N), src(N), srm(N), lin(N), lim(N);
        for (size_t i=0; i<N; ++i){ const double x = i * dx / Lg;
            n[i] = 1e19 * (1.0 + x * x);  src[i] = 1e25 * exp(-30 * (x - 0.2) * (x - 0.2));  lin[i] = 1e5 * (1 + x); }
        for (size_t i=0; i<N; ++i){ m[i] = n[N-1-i];  srm[i] = src[N-1-i];  lim[i] = lin[N-1-i]; }
        for (int s=0; s<50; ++s){ meta_solve(n, src, lin, D, h, dt, N, dx, u);  meta_solve(m, srm, lim, D, h, dt, N, dx, -u); }
        double e = 0;  for (size_t i=0; i<N; ++i) e = max(e, fabs(m[N-1-i] / n[i] - 1.0));
        report("E6c mirror symmetry u <-> -u, 50 steps (max rel. difference)", e, 1e-12);
    }
    // E6d: continuity at u -> 0: u = 1e-9 m/s against the u = 0 branch (difference at most of order u L/D ~ 2e-8)
    {
        const double h = 300.0, dt = 1e-8;
        vector<double> n(N), m(N), src(N, 1e25), lin(N, 1e5);
        for (size_t i=0; i<N; ++i) n[i] = m[i] = 1e19 * (1.0 + sin(3.0 * i * dx / Lg));
        for (int s=0; s<50; ++s){ meta_solve(n, src, lin, D, h, dt, N, dx, 0.0);  meta_solve(m, src, lin, D, h, dt, N, dx, 1e-9); }
        double e = 0;  for (size_t i=0; i<N; ++i) e = max(e, fabs(m[i] / n[i] - 1.0));
        report("E6d u = 1e-9 m/s vs u = 0 branch, 50 steps (max rel. difference)", e, 1e-7);
    }
    // stepwise cross section (Ralchenko 2008, 2^3S): peak 4.63e-20 m^2 near 12.8 eV
    {
        double pk = 0, ep = 0;
        for (double e=4.8; e<100; e+=0.01){ const double s = meta_sigma_step(e);  if (s > pk) { pk = s;  ep = e; } }
        report("stepwise sigma peak vs 4.63e-20 m^2 (relative)", pk / 4.63e-20 - 1.0, 5e-3);
        report("stepwise sigma peak energy vs 12.8 eV (relative)", ep / 12.8 - 1.0, 1e-2);
    }
    cout<<(fails == 0 ? "ALL PASS" : to_string(fails) + " FAIL")<<endl;
    return fails == 0 ? 0 : 1;
}

// collision test (and collision) of ion k of species j with the philox stream of this step
inline void collide_one_ion_philox(IonSpecies &s, size_t j, size_t k, bool null_coll, ThreadCounts &tc){
    PhiloxRng rng(k, STEP_ID, PH_ION_COLL + j);
    double rnd = 0.0;
    if (null_coll) {
        rnd = rng.u01();
        if (rnd >= s.p_null) return;
    }
    double vx_a = rng.rmb(), vy_a = rng.rmb(), vz_a = rng.rmb();
    const double gx = s.vx[k] - vx_a, gy = s.vy[k] - vy_a, gz = s.vz[k] - vz_a;
    const double g_sqr  = gx * gx + gy * gy + gz * gz;
    const double g      = sqrt(g_sqr);
    const double energy = 0.5 * s.mu * g_sqr / EV_TO_J;
    const int    ei     = min( static_cast<int>(energy / DE_CS + 0.5), CS_RANGES-1);
    const double nu     = (s.nu_const > 0) ? s.nu_const : s.sigma_tot[ei] * g;
    if (energy > tc.e_cm_max) tc.e_cm_max = energy;
    bool collides;
    if (null_coll) {
        if (nu > s.nu_max) { tc.err = true;  tc.err_energy = energy;  return; }
        collides = (rnd < s.p_null * nu / s.nu_max);
    } else {
        collides = (rng.u01() < 1 - exp(- nu * s.dt));
    }
    if (collides) {
        collision_ion(rng, s, s.vx[k], s.vy[k], s.vz[k], vx_a, vy_a, vz_a, ei);
        tc.ncoll++;
    }
}

void append_buffer(const ChunkBuf &b){
    append(x_e, b.ex);  append(vx_e, b.evx);  append(vy_e, b.evy);  append(vz_e, b.evz);  N_e += b.en;
    for (size_t j=0; j<gas.ions.size(); ++j){
        IonSpecies &s = gas.ions[j];
        append(s.x, b.ix[j][0]);  append(s.vx, b.ix[j][1]);  append(s.vy, b.ix[j][2]);  append(s.vz, b.ix[j][3]);
        s.N += b.in[j];
    }
}

void do_one_cycle_philox (void){
    const double DV       = ELECTRODE_AREA * DX;
    const double FACTOR_W = WEIGHT / DV;
    const double FACTOR_E = DT_E / E_MASS * E_CHARGE;
    const double MIN_X = 0.45 * L;                        // min. position for EEPF collection
    const double MAX_X = 0.55 * L;                        // max. position for EEPF collection
    const bool   null_coll = (COLL_SCHEME == CollScheme::NULL_COLLISION);
    const bool   screened  = (COLL_SCHEME == CollScheme::PER_PARTICLE_SCREENED);
    const bool   meas = measurement_mode;
    const int    NT = max_threads();
    const size_t NS = gas.ions.size(), NP = gas.eproc.size();
    const size_t NB = 1 + NS;                             // particle blocks: 0 electrons, 1 + j ion species j
    const size_t NGP = (static_cast<size_t>(N_G) + 7) & ~static_cast<size_t>(7);   // N_G padded to 64 bytes
    const size_t NX = exc_proc.size();                    // excitation_xt: one block of N_G after the electron sums
    const size_t ME = 4 * N_G + 1 + NX * N_G, MI = 3 * N_G;   // measurement sums per chunk: electrons, ions

    static xvector rho;
    static vector<int64_t> dep;                           // [block][thread][NGP], fixed-point densities
    static vector<ThreadCounts> tc;                       // [block][thread]
    static vector<size_t> off;                            // [block][thread + 1], compaction offsets
    static vector<ChunkBuf> tbuf;                         // [thread], particles created in collisions
    static vector<array<vector<double>,4>> spare;         // [block], target arrays of the compaction
    static vector<char> compact;                          // [block], particles lost in this step
    static vector<array<vector<double>,4>> sbuf;          // [species][thread], secondary electrons emitted in this step
    static vector<double> part_e, tot_e;                  // measurement sums, [chunk][ME] and [ME]
    static vector<array<vector<double>,4>> cbuf;          // [thread], He+ converted to He2+ in this step (stage C)
    static vector<size_t> ckeep, coff;                    // [thread], He+ kept; [thread + 1], their offsets
    static array<vector<double>,4> cspare;                // target arrays of the He+ compaction
    static size_t nconv_step = 0;                         // conversions in this step (shared)
    static vector<vector<double>> part_i, tot_i;          // [species]: [chunk][MI] and [MI]
    rho.resize(N_G);
    dep.assign(NB * NT * NGP, 0);
    tc.assign(NB * NT, ThreadCounts());
    off.assign(NB * (NT + 1), 0);
    tbuf.resize(NT);
    spare.resize(NB);
    compact.assign(NB, 0);
    sbuf.resize(NS * NT);
    cbuf.resize(NT);  ckeep.assign(NT, 0);  coff.assign(NT + 1, 0);
    if (META_ON) meta_alloc(NT);
    if (RECOMB_ON) recomb_alloc(NT);
    part_i.resize(NS);  tot_i.resize(NS);
    tot_e.resize(ME);
    for (size_t j=0; j<NS; ++j) tot_i[j].resize(MI);

    auto X  = [](size_t b) -> vector<double>& { return b == 0 ? x_e  : gas.ions[b-1].x;  };
    auto VX = [](size_t b) -> vector<double>& { return b == 0 ? vx_e : gas.ions[b-1].vx; };
    auto VY = [](size_t b) -> vector<double>& { return b == 0 ? vy_e : gas.ions[b-1].vy; };
    auto VZ = [](size_t b) -> vector<double>& { return b == 0 ? vz_e : gas.ions[b-1].vz; };
    auto NN = [](size_t b) -> size_t&         { return b == 0 ? N_e  : gas.ions[b-1].N;  };

    #pragma omp parallel num_threads(NT)
    {
    const int th = thread_id();
    for (size_t t=0; t<static_cast<size_t>(N_T); t++){   // a RF period is divided into N_T equal time intervals (time step DT_E)
        const size_t t_index = t / N_BIN;                 // index for XT distributions
        auto active = [&](size_t b){ return b == 0 || (t % gas.ions[b-1].n_sub) == 0; };   // ions: subcycling

        // step 1: densities at the grid points (fixed point, per thread), then summed over the threads

        for (size_t b=0; b<NB; ++b){
            if (!active(b)) continue;
            size_t lo, hi;  thread_range(NN(b), meas, th, NT, lo, hi);
            int64_t *d = &dep[(b * NT + th) * NGP];
            fill(d, d + N_G, 0);
            const vector<double> &x = X(b);
            for (size_t k=lo; k<hi; ++k){
                double rint;
                const double  rmod = modf(x[k] * INV_DX, &rint);
                const size_t  p    = static_cast<size_t>(rint);
                const int64_t q    = static_cast<int64_t>(rmod * FIX_SCALE);   // in [0, 2^32)
                d[p]   += FIX_ONE - q;
                d[p+1] += q;
            }
        }
        #pragma omp barrier
        for (size_t b=0; b<NB; ++b){
            if (!active(b)) continue;
            xvector &dens = (b == 0) ? e_density : gas.ions[b-1].density;
            const double f = FACTOR_W / FIX_SCALE;
            #pragma omp for schedule(static) nowait
            for (size_t i=0; i<static_cast<size_t>(N_G); ++i){
                int64_t sum = 0;
                for (int u=0; u<NT; ++u) sum += dep[(b * NT + u) * NGP + i];
                dens[i] = static_cast<double>(sum) * f;
            }
        }
        #pragma omp barrier

        // step 2: solve Poisson equation (serial)

        #pragma omp single
        {
            Time += DT_E;                                 // update of the total simulated time
            STEP_ID = static_cast<uint64_t>(cycle - 1) * static_cast<uint64_t>(N_T) + t;   // philox counter
            e_density.front() *= 2.0;
            e_density.back()  *= 2.0;
            transform(cumul_e_density.begin(),cumul_e_density.end(),e_density.begin(),cumul_e_density.begin(),[](auto x, auto y){return x+y;});
            for (auto &s : gas.ions)
                if ((t % s.n_sub) == 0) { s.density.front() *= 2.0;  s.density.back() *= 2.0; }
            fill(i_density.begin(),i_density.end(),0.0);            // total ion density (all species singly charged)
            for (const auto &s : gas.ions)
                transform(i_density.begin(),i_density.end(),s.density.begin(),i_density.begin(),[](auto x, auto y){return x+y;});
            transform(cumul_i_density.begin(),cumul_i_density.end(),i_density.begin(),cumul_i_density.begin(),[](auto x, auto y){return x+y;});
            transform(i_density.begin(),i_density.end(),e_density.begin(),rho.begin(),[](auto x, auto y){return E_CHARGE*(x-y);});
            solve_Poisson(rho,Time);                      // compute potential and electric field
            if (DRIVE_LOG) drive_after_poisson();
            if (meas) {                                   // sized here, zeroed in parallel by the owner of each chunk (push)
                part_e.resize(n_chunks(N_e) * ME);
                for (size_t j=0; j<NS; ++j)
                    if ((t % gas.ions[j].n_sub) == 0) part_i[j].resize(n_chunks(gas.ions[j].N) * MI);
            }
        }

        // steps 3-5: push, with the measurements of measurement mode, and boundary test (counted per thread)

        for (size_t b=0; b<NB; ++b){
            if (!active(b)) continue;
            size_t lo, hi;  thread_range(NN(b), meas, th, NT, lo, hi);
            vector<double> &x = X(b), &vx = VX(b), &vy = VY(b), &vz = VZ(b);
            IonSpecies *s = (b == 0) ? nullptr : &gas.ions[b-1];
            const double FACTOR_I = s ? s->dt / s->mass * E_CHARGE : 0.0;
            const double dt       = s ? s->dt : DT_E;
            ThreadCounts &c = tc[b * NT + th];
            if (meas && hi > lo) {                        // zero this thread's chunk rows (lo is a chunk boundary in
                const size_t m = s ? MI : ME;             // measurement mode, so the rows of different threads are disjoint;
                double *a = s ? part_i[b-1].data() : part_e.data();   // summation order unchanged, results bit-identical)
                fill(a + (lo / CHUNK) * m, a + n_chunks(hi) * m, 0.0);
            }
            size_t nk = 0;
            for (size_t k=lo; k<hi; ++k){
                double rint;
                const double rmod = modf(x[k] * INV_DX, &rint);
                const size_t p    = static_cast<size_t>(rint);
                const double e_x  = (1.0-rmod)*efield[p] + rmod*efield[p+1];
                if (meas && !s) {                         // measurements: old 'x' and mean 'v'
                    double *a = &part_e[(k / CHUNK) * ME];
                    const double mean_v = vx[k] - 0.5 * e_x * FACTOR_E;
                    a[p]           += (1.0-rmod);
                    a[p+1]         += rmod;
                    a[N_G+p]       += (1.0-rmod) * mean_v;
                    a[N_G+p+1]     += rmod * mean_v;
                    const double v_sqr  = mean_v * mean_v + vy[k] * vy[k] + vz[k] * vz[k];
                    const double energy = 0.5 * E_MASS * v_sqr / EV_TO_J;
                    a[2*N_G+p]     += (1.0-rmod) * energy;
                    a[2*N_G+p+1]   += rmod * energy;
                    const size_t ei = min( static_cast<int>(energy / DE_CS + 0.5), CS_RANGES-1);
                    const double rate = sigma_ion_e[ei] * sqrt(v_sqr) * DT_E * GAS_DENSITY;
                    a[3*N_G+p]     += (1.0-rmod) * rate;
                    a[3*N_G+p+1]   += rmod * rate;
                    for (size_t q=0; q<NX; ++q){
                        const double r = gas.eproc[exc_proc[q]].sigma[ei] * sqrt(v_sqr) * DT_E * GAS_DENSITY;
                        double *ax = a + 4*N_G + 1 + q*N_G;
                        ax[p]   += (1.0-rmod) * r;
                        ax[p+1] += rmod * r;
                    }
                    if ((MIN_X < x[k]) && (x[k] < MAX_X)){
                        const size_t ib = static_cast<size_t>(energy / DE_EEPF);
                        if (ib < static_cast<size_t>(N_EEPF)) tl_eepf[th * N_EEPF + ib] += 1.0;
                        a[4*N_G] += energy;
                        tl_center_count[th]++;
                    }
                } else if (meas) {
                    double *a = &part_i[b-1][(k / CHUNK) * MI];
                    const double mean_v = vx[k] + 0.5 * e_x * FACTOR_I;
                    a[p]         += (1.0-rmod);
                    a[p+1]       += rmod;
                    a[N_G+p]     += (1.0-rmod) * mean_v;
                    a[N_G+p+1]   += rmod * mean_v;
                    const double v_sqr  = mean_v * mean_v + vy[k] * vy[k] + vz[k] * vz[k];
                    const double energy = 0.5 * s->mass * v_sqr / EV_TO_J;
                    a[2*N_G+p]   += (1.0-rmod) * energy;
                    a[2*N_G+p+1] += rmod * energy;
                }
                if (DRIVE_LOG) {                          // field work of this kick, q E dt (v_old + v_new)/2 [eV]
                    const double vbar = s ? vx[k] + 0.5 * e_x * FACTOR_I : vx[k] - 0.5 * e_x * FACTOR_E;
                    c.work += llround((s ? e_x : -e_x) * dt * vbar * FIX_WORK);
                }
                if (s) vx[k] += e_x * FACTOR_I;           // update velocity and position
                else   vx[k] -= e_x * FACTOR_E;
                x[k] += vx[k] * dt;
                const bool pow = (x[k] < 0), gnd = (x[k] > L);
                if (!pow && !gnd) { nk++;  continue; }
                if (STAGE_D) {                            // grid electrode: hole or wire (own philox stream)
                    PhiloxRng rng(k, STEP_ID, s ? PH_ION_BOUND + (b-1) : PH_E_BOUND);
                    const bool   hole = rng.u01() < (pow ? TAU_POW : TAU_GND);
                    const double r2   = rng.u01();
                    if (hole) {
                        if (pow) c.thru_pow++;  else c.thru_gnd++;
                    } else if (!s && r2 < E_REFLECTION) { // electron reflected: mirrored position, reversed vx
                        x[k]  = pow ? -x[k] : min(2.0 * L - x[k], X_MAX_IN);
                        vx[k] = -vx[k];
                        if (x[k] < 0 || x[k] > L) c.refl_err = true;
                        if (pow) c.refl_pow++;  else c.refl_gnd++;
                        nk++;
                        continue;
                    } else if (s && r2 < s->see_gamma) {  // ion: secondary electron, cosine law into the gap, placed
                        const double ct = sqrt(1.0 - rng.u01());           // at a random fraction of one step's flight
                        const double st = sqrt(1.0 - ct * ct), ph = TWO_PI * rng.u01();
                        const double vn = SEE_SPEED * ct;
                        const double xe = vn * rng.u01() * DT_E;
                        array<vector<double>,4> &e = sbuf[(b-1) * NT + th];
                        e[0].push_back(pow ? xe : min(L - xe, X_MAX_IN));
                        e[1].push_back(pow ? vn : -vn);
                        e[2].push_back(SEE_SPEED * st * cos(ph));
                        e[3].push_back(SEE_SPEED * st * sin(ph));
                        if (pow) c.see_pow++;  else c.see_gnd++;
                    }
                }
                if (pow) c.lost_pow++;
                if (gnd) c.lost_gnd++;
                if (s) {                                  // IFED at the electrodes
                    const double v_sqr  = vx[k] * vx[k] + vy[k] * vy[k] + vz[k] * vz[k];
                    const double energy = 0.5 * s->mass * v_sqr / EV_TO_J;
                    const size_t ie = static_cast<size_t>(energy / DE_IFED);
                    if (ie < static_cast<size_t>(N_IFED)) {
                        if (pow) {
                            #pragma omp atomic
                            s->ifed_pow[ie]++;
                        } else {
                            #pragma omp atomic
                            s->ifed_gnd[ie]++;
                        }
                    }
                }
            }
            c.keep = nk;
        }
        #pragma omp barrier
        if (meas) {                                       // measurement sums: per chunk, combined in chunk order
            sum_chunks_omp_for(part_e, n_chunks(N_e), ME, tot_e.data());
            for (size_t j=0; j<NS; ++j)
                if ((t % gas.ions[j].n_sub) == 0) sum_chunks_omp_for(part_i[j], n_chunks(gas.ions[j].N), MI, tot_i[j].data());
        }

        // step 5: remove the particles outside [0, L], keeping the order of the others (order-preserving compaction)

        #pragma omp single
        {
            if (meas) {
                for (size_t p=0; p<static_cast<size_t>(N_G); p++){
                    counter_e_xt [p*N_XT+t_index] += tot_e[p];
                    ue_xt        [p*N_XT+t_index] += tot_e[N_G+p];
                    meanee_xt    [p*N_XT+t_index] += tot_e[2*N_G+p];
                    ioniz_rate_xt[p*N_XT+t_index] += tot_e[3*N_G+p];
                }
                for (size_t q=0; q<NX; ++q)
                    for (size_t p=0; p<static_cast<size_t>(N_G); p++)
                        exc_rate_xt[q][p*N_XT+t_index] += tot_e[4*N_G+1+q*N_G+p];
                mean_energy_accu_center += tot_e[4*N_G];
                for (size_t j=0; j<NS; ++j){
                    if ((t % gas.ions[j].n_sub) != 0) continue;
                    for (size_t p=0; p<static_cast<size_t>(N_G); p++){
                        counter_i_xt[p*N_XT+t_index] += tot_i[j][p];
                        ui_xt       [p*N_XT+t_index] += tot_i[j][N_G+p];
                        meanei_xt   [p*N_XT+t_index] += tot_i[j][2*N_G+p];
                    }
                }
            }
            long long q_wire = 0, q_thru = 0;             // drive: elementary charges at x = 0 in this step
            long long n_thru_e = 0, n_thru_i = 0;         // drive: particles through the holes at x = 0
            for (size_t b=0; b<NB; ++b){
                compact[b] = 0;
                if (!active(b)) continue;
                Ullong lp = 0, lg = 0, thp = 0, sep = 0;
                size_t *o = &off[b * (NT + 1)];
                for (int u=0; u<NT; ++u){
                    const ThreadCounts &c = tc[b * NT + u];
                    lp += c.lost_pow;  lg += c.lost_gnd;
                    o[u+1] = o[u] + c.keep;
                }
                for (int u=0; u<NT; ++u) { tc[b * NT + u].lost_pow = 0;  tc[b * NT + u].lost_gnd = 0; }
                if (b == 0) { N_e_abs_pow += lp;  N_e_abs_gnd += lg; }
                else        { gas.ions[b-1].N_abs_pow += lp;  gas.ions[b-1].N_abs_gnd += lg; }
                if (DRIVE_LOG) {                          // field work, summed in thread order (exact integers)
                    int64_t w = 0;
                    for (int u=0; u<NT; ++u) { w += tc[b * NT + u].work;  tc[b * NT + u].work = 0; }
                    if (b == 0) drive_sums.work_e += w;  else drive_sums.work_i += w;
                }
                if (STAGE_D) {
                    for (int u=0; u<NT; ++u){
                        ThreadCounts &c = tc[b * NT + u];
                        thp += c.thru_pow;  sep += c.see_pow;
                        if (c.refl_err) fatal("a reflected electron is outside [0, L] (moved more than the gap in one step)");
                        if (b == 0) { N_e_thru_pow += c.thru_pow;  N_e_thru_gnd += c.thru_gnd;
                                      N_e_refl_pow += c.refl_pow;  N_e_refl_gnd += c.refl_gnd; }
                        else        { IonSpecies &s = gas.ions[b-1];
                                      s.N_thru_pow += c.thru_pow;  s.N_thru_gnd += c.thru_gnd;
                                      s.N_see_pow  += c.see_pow;   s.N_see_gnd  += c.see_gnd; }
                        c.thru_pow = c.thru_gnd = c.refl_pow = c.refl_gnd = c.see_pow = c.see_gnd = 0;
                    }
                }
                if (DRIVE_LOG) {                          // wire hits = lost - through holes; an emitted secondary
                    const long long wire = static_cast<long long>(lp - thp);   // electron leaves +e on the grid
                    if (b == 0) { q_wire -= wire;  q_thru -= static_cast<long long>(thp);  n_thru_e += static_cast<long long>(thp); }
                    else        { q_wire += wire + static_cast<long long>(sep);  q_thru += static_cast<long long>(thp);
                                  n_thru_i += static_cast<long long>(thp); }
                }
                if (lp + lg > 0) {
                    compact[b] = 1;
                    for (auto &v : spare[b]) v.resize(o[NT]);
                }
            }
            if (DRIVE_LOG) drive_after_push(q_wire, q_thru, n_thru_e, n_thru_i);
        }
        bool any_compact = false;
        for (size_t b=0; b<NB; ++b) any_compact = any_compact || compact[b];
        if (any_compact) {
            for (size_t b=0; b<NB; ++b){
                if (!compact[b]) continue;
                size_t lo, hi;  thread_range(NN(b), meas, th, NT, lo, hi);
                const vector<double> &x = X(b), &vx = VX(b), &vy = VY(b), &vz = VZ(b);
                array<vector<double>,4> &d = spare[b];
                size_t j = off[b * (NT + 1) + th];
                for (size_t k=lo; k<hi; ++k){
                    if (x[k] < 0 || x[k] > L) continue;
                    d[0][j] = x[k];  d[1][j] = vx[k];  d[2][j] = vy[k];  d[3][j] = vz[k];  j++;
                }
            }
            #pragma omp barrier
            #pragma omp single
            {
                for (size_t b=0; b<NB; ++b){
                    if (!compact[b]) continue;
                    X(b).swap(spare[b][0]);  VX(b).swap(spare[b][1]);  VY(b).swap(spare[b][2]);  VZ(b).swap(spare[b][3]);
                    NN(b) = off[b * (NT + 1) + NT];
                }
                // secondary electrons (only emitted by lost ions, so only when compacting), appended species by
                // species and, within a species, in thread order = ion order: independent of the thread count;
                // they are tested for collisions in this step, as the electrons created by ionization
                if (SEE_ON) {
                    for (size_t j=0; j<NS; ++j){
                        for (int u=0; u<NT; ++u){
                            array<vector<double>,4> &e = sbuf[j * NT + u];
                            append(x_e, e[0]);  append(vx_e, e[1]);  append(vy_e, e[2]);  append(vz_e, e[3]);
                            N_e += e[0].size();
                            for (auto &v : e) v.clear();
                        }
                    }
                }
            }
        }

        // step 6: electron collisions; new particles go to the thread buffer and are appended in thread order,
        // i.e. in the order of their parents, as in the serial loop

        {
            size_t lo, hi;  thread_range(N_e, meas, th, NT, lo, hi);
            ChunkBuf &bf = tbuf[th];
            bf.reset(NS, NP);
            Spawn sp = bf.spawn();
            ThreadCounts &c = tc[th];
            for (size_t k=lo; k<hi; ++k){
                PhiloxRng rng(k, STEP_ID, PH_E_COLL);
                double e_err = 0;
                const int kp = collide_one_electron(rng, sp, k, null_coll, screened, e_err);
                if (kp == -2) { c.err = true;  c.err_energy = e_err;  continue; }
                if (kp >= 0) c.ncoll++;
                if (META_ON && kp >= 0) meta_on_collision(th, kp, x_e[k]);
            }
            size_t n_new = bf.en;
            for (size_t j=0; j<NS; ++j) n_new += bf.in[j];
            c.n_new = n_new;
        }
        #pragma omp barrier
        #pragma omp single
        {
            const size_t n_old = N_e;
            for (int u=0; u<NT; ++u){
                ThreadCounts &c = tc[u];
                if (c.err) nu_max_error(c.err_energy);
                N_e_coll += c.ncoll;
                c.ncoll = 0;
                if (c.n_new > 0) append_buffer(tbuf[u]);
            }
            // electrons created in this step are tested in the same step (as in the serial loop), in index order,
            // repeated while new ones appear
            size_t first = n_old, last = N_e;
            ChunkBuf &bf = tbuf[0];
            while (first < last) {
                bf.reset(NS, NP);
                Spawn sp = bf.spawn();
                for (size_t k=first; k<last; ++k){
                    PhiloxRng rng(k, STEP_ID, PH_E_COLL);
                    double e_err = 0;
                    const int kp = collide_one_electron(rng, sp, k, null_coll, screened, e_err);
                    if (kp == -2) nu_max_error(e_err);
                    if (kp >= 0) N_e_coll++;
                    if (META_ON && kp >= 0) meta_on_collision(NT, kp, x_e[k]);
                }
                append_buffer(bf);
                first = last;
                last  = N_e;
            }
            if (meas) {                                   // collect data from the grid
                for (size_t p=0; p<static_cast<size_t>(N_G); p++) {
                    pot_xt   [p*N_XT+t_index] += pot[p];
                    efield_xt[p*N_XT+t_index] += efield[p];
                    ne_xt    [p*N_XT+t_index] += e_density[p];
                    ni_xt    [p*N_XT+t_index] += i_density[p];
                }
            }
            if ((t % 1000) == 0) cout<<" c = "<<setw(8)<<cycle<<"  t = "<<setw(8)<<t<<"  #e = "<<setw(8)<<N_e<<"  #i = "<<setw(8)<<total_ions()<<endl;
        }

        // step 6, ions (subcycled), including the ions created in this step; no barrier is needed before the
        // next deposition, which reads only positions

        for (size_t j=0; j<NS; ++j){
            IonSpecies &s = gas.ions[j];
            if ((t % s.n_sub) != 0) continue;
            size_t lo, hi;  thread_range(s.N, meas, th, NT, lo, hi);
            ThreadCounts &c = tc[(1 + j) * NT + th];
            for (size_t k=lo; k<hi; ++k) collide_one_ion_philox(s, j, k, null_coll, c);
        }

        // step 7 (stage C): He+ -> He2+ conversion, only at the end of the step before a He2+ step, which is a He+
        // step too, so the converted ion is deposited once, as He2+, in the next step: charge is exact and the
        // positions of both species refer to the same time ([P1] Section 2.4). The He2+ keeps the
        // velocity of the He+. Decisions from philox (index, step, PH_ION_CONV), regenerated in the second pass;
        // converted ions are appended in thread order = He+ order: independent of the thread count.

        if (HE2_CONV && ((t + 1) % static_cast<size_t>(CONV_EVERY)) == 0) {
            #pragma omp barrier
            IonSpecies &s1 = gas.ions[0];
            size_t lo, hi;  thread_range(s1.N, meas, th, NT, lo, hi);
            array<vector<double>,4> &cb = cbuf[th];
            for (auto &v : cb) v.clear();
            for (size_t k=lo; k<hi; ++k){
                PhiloxRng rng(k, STEP_ID, PH_ION_CONV);
                if (rng.u01() < P_CONV) {
                    cb[0].push_back(s1.x[k]);  cb[1].push_back(s1.vx[k]);  cb[2].push_back(s1.vy[k]);  cb[3].push_back(s1.vz[k]);
                }
            }
            ckeep[th] = (hi - lo) - cb[0].size();
            #pragma omp barrier
            #pragma omp single
            {
                coff[0] = 0;
                for (int u=0; u<NT; ++u) coff[u+1] = coff[u] + ckeep[u];
                nconv_step = s1.N - coff[NT];
                N_CONV_TESTED += s1.N;
                if (nconv_step > 0) for (auto &v : cspare) v.resize(coff[NT]);
            }
            if (nconv_step > 0) {
                size_t jj = coff[th];
                for (size_t k=lo; k<hi; ++k){
                    PhiloxRng rng(k, STEP_ID, PH_ION_CONV);
                    if (rng.u01() < P_CONV) continue;
                    cspare[0][jj] = s1.x[k];  cspare[1][jj] = s1.vx[k];  cspare[2][jj] = s1.vy[k];  cspare[3][jj] = s1.vz[k];  jj++;
                }
                #pragma omp barrier
                #pragma omp single
                {
                    s1.x.swap(cspare[0]);  s1.vx.swap(cspare[1]);  s1.vy.swap(cspare[2]);  s1.vz.swap(cspare[3]);
                    s1.N = coff[NT];
                    IonSpecies &s2 = gas.ions[1];
                    for (int u=0; u<NT; ++u){
                        append(s2.x, cbuf[u][0]);  append(s2.vx, cbuf[u][1]);  append(s2.vy, cbuf[u][2]);  append(s2.vz, cbuf[u][3]);
                        s2.N += cbuf[u][0].size();
                    }
                    N_CONV += nconv_step;
                }
            }
        }

        // step 7b (2026-11-08): He2+ volume recombination every RECOMB_EVERY steps (after the conversion, before the
        // metastable update, which then includes the He* products); see recomb_cells_thread and the comment above it

        if (RECOMB_ON && ((t + 1) % static_cast<size_t>(RECOMB_EVERY)) == 0) {
            #pragma omp barrier
            recomb_cells_thread(th, NT, meas);
            #pragma omp barrier
            recomb_merge_cells(th, NT);
            #pragma omp barrier
            #pragma omp single
            recomb_probabilities();
            recomb_ions_thread(th, NT, meas);
            #pragma omp barrier
            #pragma omp single
            recomb_events_serial(NT, meas, t_index);
        }

        // step 8 (stage E): metastable update every META_EVERY steps: electron - metastable collisions (all threads,
        // old densities), then the fluid step, wall fluxes, SEE and pooling pairs (one thread)

        if (META_ON && ((t + 1) % static_cast<size_t>(META_EVERY)) == 0) {
            #pragma omp barrier
            meta_mcc_thread(th, NT, meas);
            #pragma omp barrier
            #pragma omp single
            meta_update_serial(NT, t);
        }
    }
    }   // end of the parallel region
    for (size_t j=0; j<NS; ++j){
        for (int u=0; u<NT; ++u){
            const ThreadCounts &c = tc[(1 + j) * NT + u];
            if (c.err) fatal(gas.ions[j].name + " at " + to_string(c.err_energy) + " eV (CM) has nu > nu_max (beyond the cross-section tables)");
            gas.ions[j].N_coll += c.ncoll;
            gas.ions[j].e_cm_max = max(gas.ions[j].e_cm_max, c.e_cm_max);
        }
    }
    merge_thread_accumulators();
    if (DRIVE_LOG) drive_end_of_cycle();
    if (META_ON) meta_end_of_cycle();
    if (RECOMB_ON) recomb_end_of_cycle();
    datafile<<cycle<<" "<<N_e<<" "<<total_ions();
    if (HE2_CONV) for (const auto &s : gas.ions) datafile<<" "<<s.N;      // stage C: per species
    datafile<<endl;
}

//---------------------------------------------------------------------//
// simulation of one radiofrequency cycle                              //
//---------------------------------------------------------------------//

void do_one_cycle (void){
    if (USE_PHILOX) { do_one_cycle_philox();  return; }   // parallel path; the code below is the serial mt19937 path
    const double DV       = ELECTRODE_AREA * DX;
    const double FACTOR_W = WEIGHT / DV;
    const double FACTOR_E = DT_E / E_MASS * E_CHARGE;
    const double MIN_X = 0.45 * L;                       // min. position for EEPF collection
    const double MAX_X = 0.55 * L;                       // max. position for EEPF collection
    size_t      k, t, p, energy_index;
    double   rmod, rint, g, g_sqr, gx, gy, gz, vx_a, vy_a, vz_a, e_x, energy, nu, p_coll, v_sqr, velocity;
    double   mean_v, rate;
    bool     out;
    static xvector  rho;
    rho.resize(N_G);
    size_t      t_index;

    for (t=0; t<static_cast<size_t>(N_T); t++){   // a RF period is divided into N_T equal time intervals (time step DT_E)
        Time += DT_E;              // update of the total simulated time
        t_index = t / N_BIN;       // index for XT distributions
        STEP_ID = static_cast<uint64_t>(cycle - 1) * static_cast<uint64_t>(N_T) + t;   // philox counter

        // step 1: compute densities at grid points

        fill(e_density.begin(),e_density.end(),0.0);             // electron density - computed in every time step
        for(k=0; k<N_e; ++k){
            rmod = modf(x_e[k] * INV_DX, &rint);
            p    = static_cast<int>(rint);
            e_density[p]   += (1.0-rmod) * FACTOR_W;
            e_density[p+1] += rmod * FACTOR_W;
        }
        e_density.front() *= 2.0;
        e_density.back()  *= 2.0;
        transform(cumul_e_density.begin(),cumul_e_density.end(),e_density.begin(),cumul_e_density.begin(),[](auto x, auto y){return x+y;});

        for (auto &s : gas.ions){
            if ((t % s.n_sub) == 0) {                            // ion density - computed in every n_sub-th time steps (subcycling)
                fill(s.density.begin(),s.density.end(),0.0);
                for(k=0; k<s.N; ++k){
                    rmod = modf(s.x[k] * INV_DX, &rint);
                    p    = static_cast<int>(rint);
                    s.density[p]   += (1.0-rmod) * FACTOR_W;
                    s.density[p+1] += rmod * FACTOR_W;
                }
                s.density.front() *= 2.0;
                s.density.back()  *= 2.0;
            }
        }
        fill(i_density.begin(),i_density.end(),0.0);            // total ion density (all species singly charged)
        for (const auto &s : gas.ions)
            transform(i_density.begin(),i_density.end(),s.density.begin(),i_density.begin(),[](auto x, auto y){return x+y;});
        transform(cumul_i_density.begin(),cumul_i_density.end(),i_density.begin(),cumul_i_density.begin(),[](auto x, auto y){return x+y;});

        // step 2: solve Poisson equation

        // get charge density
        transform(i_density.begin(),i_density.end(),e_density.begin(),rho.begin(),[](auto x, auto y){return E_CHARGE*(x-y);});
        solve_Poisson(rho,Time);                                               // compute potential and electric field

        // steps 3 & 4: move particles according to electric field interpolated to particle positions

        for(k=0; k<N_e; k++){                      // move all electrons in every time step
            rmod = modf(x_e[k] * INV_DX, &rint);
            p    = static_cast<int>(rint);
            e_x  = (1.0-rmod)*efield[p] + rmod*efield[p+1];

            if (measurement_mode) {

                // measurements: 'x' and 'v' are needed at the same time, i.e. old 'x' and mean 'v'

                mean_v = vx_e[k] - 0.5 * e_x * FACTOR_E;
                counter_e_xt[p*N_XT+t_index]   += (1.0-rmod);
                counter_e_xt[(p+1)*N_XT+t_index] += rmod;
                ue_xt[p*N_XT+t_index]   += (1.0-rmod) * mean_v;
                ue_xt[(p+1)*N_XT+t_index] += rmod * mean_v;
                v_sqr  = mean_v * mean_v + vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k];
                energy = 0.5 * E_MASS * v_sqr / EV_TO_J;
                meanee_xt[p*N_XT+t_index]   += (1.0-rmod) * energy;
                meanee_xt[(p+1)*N_XT+t_index] += rmod * energy;
                energy_index = min( static_cast<int>(energy / DE_CS + 0.5), CS_RANGES-1);
                velocity = sqrt(v_sqr);
                rate = sigma_ion_e[energy_index] * velocity * DT_E * GAS_DENSITY;
                ioniz_rate_xt[p*N_XT+t_index]   += (1.0-rmod) * rate;
                ioniz_rate_xt[(p+1)*N_XT+t_index] += rmod * rate;
                for (size_t q=0; q<exc_proc.size(); ++q){
                    const double r = gas.eproc[exc_proc[q]].sigma[energy_index] * velocity * DT_E * GAS_DENSITY;
                    exc_rate_xt[q][p*N_XT+t_index]     += (1.0-rmod) * r;
                    exc_rate_xt[q][(p+1)*N_XT+t_index] += rmod * r;
                }

                // measure EEPF in the center

                if ((MIN_X < x_e[k]) && (x_e[k] < MAX_X)){
                    energy_index = static_cast<int>(energy / DE_EEPF);
                    if (energy_index < N_EEPF) {eepf[energy_index] += 1.0;}
                    mean_energy_accu_center += energy;
                    mean_energy_counter_center++;
                }
            }

            // update velocity and position

            vx_e[k] -= e_x * FACTOR_E;
            x_e[k]  += vx_e[k] * DT_E;
        }

        for (auto &s : gas.ions){
            if ((t % s.n_sub) == 0) {              // move all ions in every n_sub-th time steps (subcycling)
                const double FACTOR_I = s.dt / s.mass * E_CHARGE;
                for(k=0; k<s.N; k++){
                    rmod = modf(s.x[k] * INV_DX, &rint);
                    p    = static_cast<int>(rint);
                    e_x  = (1.0-rmod)*efield[p] + rmod*efield[p+1];

                    if (measurement_mode) {

                        // measurements: 'x' and 'v' are needed at the same time, i.e. old 'x' and mean 'v'

                        mean_v = s.vx[k] + 0.5 * e_x * FACTOR_I;
                        counter_i_xt[p*N_XT+t_index]   += (1.0-rmod);
                        counter_i_xt[(p+1)*N_XT+t_index] += rmod;
                        ui_xt[p*N_XT+t_index]   += (1.0-rmod) * mean_v;
                        ui_xt[(p+1)*N_XT+t_index] += rmod * mean_v;
                        v_sqr  = mean_v * mean_v + s.vy[k] * s.vy[k] + s.vz[k] * s.vz[k];
                        energy = 0.5 * s.mass * v_sqr / EV_TO_J;
                        meanei_xt[p*N_XT+t_index]   += (1.0-rmod) * energy;
                        meanei_xt[(p+1)*N_XT+t_index] += rmod * energy;
                    }

                    // update velocity and position

                    s.vx[k] += e_x * FACTOR_I;
                    s.x[k]  += s.vx[k] * s.dt;
                }
            }
        }


        // step 5: check boundaries
        k = 0;
        while(k < x_e.size()) {    // check boundaries for all electrons in every time step
            out = false;
            if (x_e[k] < 0) {N_e_abs_pow++; out = true;}      // the electron is out at the powered electrode
            if (x_e[k] > L) {N_e_abs_gnd++; out = true;}      // the electron is out at the grounded electrode
            if (out) {                                        // remove the electron, if out
                x_e[k]=x_e.back(); x_e.pop_back();
                vx_e[k]=vx_e.back(); vx_e.pop_back();
                vy_e[k]=vy_e.back(); vy_e.pop_back();
                vz_e[k]=vz_e.back(); vz_e.pop_back();
                N_e--;
            } else k++;
        }

        for (auto &s : gas.ions){
            if ((t % s.n_sub) == 0) {         // check boundaries for all ions in every n_sub-th time steps (subcycling)
                k = 0;
                while(k < s.x.size()) {
                    out = false;
                    if (s.x[k] < 0) {             // the ion is out at the powered electrode
                        s.N_abs_pow++;
                        out    = true;
                        v_sqr  = s.vx[k] * s.vx[k] + s.vy[k] * s.vy[k] + s.vz[k] * s.vz[k];
                        energy = 0.5 * s.mass * v_sqr / EV_TO_J;
                        energy_index = static_cast<int>(energy / DE_IFED);
                        if (energy_index < N_IFED) {s.ifed_pow[energy_index]++;}   // save IFED at the powered electrode
                    }
                    if (s.x[k] > L) {             // the ion is out at the grounded electrode
                        s.N_abs_gnd++;
                        out    = true;
                        v_sqr  = s.vx[k] * s.vx[k] + s.vy[k] * s.vy[k] + s.vz[k] * s.vz[k];
                        energy = 0.5 * s.mass * v_sqr / EV_TO_J;
                        energy_index = static_cast<int>(energy / DE_IFED);
                        if (energy_index < N_IFED) {s.ifed_gnd[energy_index]++;}   // save IFED at the grounded electrode
                    }
                    if (out) {                    // delete the ion, if out
                            s.x[k]=s.x.back(); s.x.pop_back();
                            s.vx[k]=s.vx.back(); s.vx.pop_back();
                            s.vy[k]=s.vy.back(); s.vy.pop_back();
                            s.vz[k]=s.vz.back(); s.vz.pop_back();
                            s.N--;
                    } else k++;
                }
            }
        }

        // step 6: collisions

        collide_electrons(nullptr);                    // all electrons (both schemes)

        // null-collision scheme for ions: as for electrons (see collide_electrons); per_particle_screened
        // leaves the ions per_particle (screening them would reorder the random draws: the target atom is
        // drawn before the collision test)

        const bool null_coll = (COLL_SCHEME == CollScheme::NULL_COLLISION);
        MtRng mt;
        for (auto &s : gas.ions){
            if ((t % s.n_sub) == 0) {                  // checking for occurrence of a collision for all ions in every n_sub-th time steps (subcycling)
                for (k=0; k<s.N; ++k){
                    double rnd = 0.0;
                    if (null_coll) {                       // as for electrons; the target atom is drawn for candidates only
                        rnd = R01(MTgen);
                        if (rnd >= s.p_null) continue;     // null collision
                    }
                    vx_a = RMB(MTgen);                     // pick velocity components of a random gas atoms
                    vy_a = RMB(MTgen);
                    vz_a = RMB(MTgen);
                    gx   = s.vx[k] - vx_a;                 // compute the relative velocity of the collision partners
                    gy   = s.vy[k] - vy_a;
                    gz   = s.vz[k] - vz_a;
                    g_sqr = gx * gx + gy * gy + gz * gz;
                    g = sqrt(g_sqr);
                    energy = 0.5 * s.mu * g_sqr / EV_TO_J;
                    energy_index = min( static_cast<int>(energy / DE_CS + 0.5), CS_RANGES-1);
                    nu = s.sigma_tot[energy_index] * g;
                    if (energy > s.e_cm_max) s.e_cm_max = energy;
                    bool collides;
                    if (null_coll) {
                        if (nu > s.nu_max) fatal(s.name + " at " + to_string(energy) + " eV (CM) has nu > nu_max (beyond the cross-section tables)");
                        collides = (rnd < s.p_null * nu / s.nu_max);
                    } else {
                        p_coll = 1 - exp(- nu * s.dt);     // collision probability for ions
                        collides = (R01(MTgen) < p_coll);
                    }
                    if (collides) {                        // ion collision takes place
                        collision_ion (mt, s, s.vx[k], s.vy[k], s.vz[k], vx_a, vy_a, vz_a, energy_index);
                        s.N_coll++;
                    }
                }
            }
        }

        if (measurement_mode) {

            // collect data from the grid:

            for (p=0; p<static_cast<size_t>(N_G); p++) {
                pot_xt   [p*N_XT+t_index] += pot[p];
                efield_xt[p*N_XT+t_index] += efield[p];
                ne_xt    [p*N_XT+t_index] += e_density[p];
                ni_xt    [p*N_XT+t_index] += i_density[p];
            }
        }

           if ((t % 1000) == 0) cout<<" c = "<<setw(8)<<cycle<<"  t = "<<setw(8)<<t<<"  #e = "<<setw(8)<<N_e<<"  #i = "<<setw(8)<<total_ions()<<endl;
    }
    datafile<<cycle<<" "<<N_e<<" "<<total_ions()<<endl;
}

//---------------------------------------------------------------------//
// save and load particle coordinates                                  //
// picdata.bin format (version 2, little endian):                      //
//   char[8] "EDUPICv2", gas name, gap [m] (double), Time (double),    //
//   cycles_done (int32), N_e (uint64), x/vx/vy/vz of electrons,       //
//   number of ion species (int32), then per species: name, N (uint64),//
//   x/vx/vy/vz.  Strings: uint32 length + characters.                 //
// Read by tests/picdata.py.                                           //
//---------------------------------------------------------------------//

const char PICDATA_MAGIC[8] = {'E','D','U','P','I','C','v','2'};

void write_string(ofstream &f, const string &s){
    uint32_t n = s.size();
    f.write(reinterpret_cast<char*>(&n),sizeof(uint32_t));
    f.write(s.data(), n);
}

string read_string(ifstream &f){
    uint32_t n = 0;
    f.read(reinterpret_cast<char*>(&n),sizeof(uint32_t));
    if (!f || n > 1000) fatal("picdata.bin: corrupt string");
    string s(n, ' ');
    f.read(&s[0], n);
    return s;
}

void write_particles(ofstream &f, vector<double> &x, vector<double> &vx, vector<double> &vy, vector<double> &vz){
    uint64_t n = x.size();
    f.write(reinterpret_cast<char*>(&n),sizeof(uint64_t));
    f.write(reinterpret_cast<char*>(x.data()),n*sizeof(double));
    f.write(reinterpret_cast<char*>(vx.data()),n*sizeof(double));
    f.write(reinterpret_cast<char*>(vy.data()),n*sizeof(double));
    f.write(reinterpret_cast<char*>(vz.data()),n*sizeof(double));
}

size_t read_particles(ifstream &f, vector<double> &x, vector<double> &vx, vector<double> &vy, vector<double> &vz){
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n),sizeof(uint64_t));
    if (!f) fatal("picdata.bin: truncated file");
    x.resize(n); vx.resize(n); vy.resize(n); vz.resize(n);
    f.read(reinterpret_cast<char*>(x.data()),n*sizeof(double));
    f.read(reinterpret_cast<char*>(vx.data()),n*sizeof(double));
    f.read(reinterpret_cast<char*>(vy.data()),n*sizeof(double));
    f.read(reinterpret_cast<char*>(vz.data()),n*sizeof(double));
    if (!f) fatal("picdata.bin: truncated file");
    return n;
}

void save_particle_data(){
    ofstream f("picdata.bin",ios::binary);

    f.write(PICDATA_MAGIC, 8);
    write_string(f, gas.name);
    f.write(reinterpret_cast<char*>(&L),sizeof(double));
    f.write(reinterpret_cast<char*>(&Time),sizeof(double));
    int32_t cd = cycles_done;
    f.write(reinterpret_cast<char*>(&cd),sizeof(int32_t));
    write_particles(f, x_e, vx_e, vy_e, vz_e);
    int32_t ns = gas.ions.size();
    f.write(reinterpret_cast<char*>(&ns),sizeof(int32_t));
    for (auto &s : gas.ions){
        write_string(f, s.name);
        write_particles(f, s.x, s.vx, s.vy, s.vz);
    }
    f.close();

    cout<<">> eduPIC: data saved : "<<N_e<<" electrons "<<total_ions()<<" ions, "
    <<cycles_done<<" cycles completed, time is "<<scientific<<Time<<" [s]"<<endl;
}

//---------------------------------------------------------------------//
// load particle coordinates                                           //
//---------------------------------------------------------------------//

void load_particle_data(){
    ifstream f("picdata.bin",std::ios::binary);
    if (f.fail()) {cout<<">> eduPIC: ERROR: No particle data file found, try running initial cycle using argument '0'"<<endl; exit(1); }
    char magic[8];
    f.read(magic, 8);
    if (!f || !equal(magic, magic+8, PICDATA_MAGIC))
        fatal("picdata.bin is not in format EDUPICv2 (upstream eduPIC files must be converted, see tests/picdata.py)");
    string gname = read_string(f);
    if (gname != gas.name) fatal("picdata.bin was written for gas '" + gname + "', input.txt says '" + gas.name + "'");
    double gap;
    f.read(reinterpret_cast<char*>(&gap),sizeof(double));
    if (gap != L) fatal("picdata.bin was written for a different gap_m");
    f.read(reinterpret_cast<char*>(&Time),sizeof(double));
    int32_t cd;
    f.read(reinterpret_cast<char*>(&cd),sizeof(int32_t));
    cycles_done = cd;
    N_e = read_particles(f, x_e, vx_e, vy_e, vz_e);
    int32_t ns = 0;
    f.read(reinterpret_cast<char*>(&ns),sizeof(int32_t));
    if (ns != static_cast<int32_t>(gas.ions.size())) fatal("picdata.bin: number of ion species does not match the gas");
    for (auto &s : gas.ions){
        string sname = read_string(f);
        if (sname != s.name) fatal("picdata.bin: ion species '" + sname + "' found, '" + s.name + "' expected");
        s.N = read_particles(f, s.x, s.vx, s.vy, s.vz);
    }
    f.close();

    cout<<">> eduPIC: data loaded : "<<N_e<<" electrons "<<total_ions()<<" ions, "
    <<cycles_done<<" cycles completed before, time is "<<scientific<<Time<<" [s]"<<endl;
}

//---------------------------------------------------------------------//
// save density data                                                   //
// columns: x [m], n_e, n_i (all species) [m^-3]; with more than one   //
// ion species, the density of each species follows                   //
//---------------------------------------------------------------------//

void save_density(void){
    ofstream f("density.dat");
    f<<setprecision(12)<<fixed<<scientific;

    auto c=1.0/static_cast<double>(no_of_cycles)/static_cast<double>(N_T);
    for(size_t i{0}; i<static_cast<size_t>(N_G);++i){
        f<<i*DX<<" "<<cumul_e_density[i]*c<<" "<<cumul_i_density[i]*c;
        f<<endl;
    }
    f.close();
}

//---------------------------------------------------------------------//
// save EEPF data                                                      //
//---------------------------------------------------------------------//

void save_eepf(void) {
    ofstream f("eepf.dat");
    auto h=accumulate(eepf.begin(),eepf.end(),0.0);
    h *= DE_EEPF;
    f<<scientific;
    double energy {};
    for(size_t i{0}; i<N_EEPF;++i){
        energy=(i + 0.5) * DE_EEPF;
        f<<energy<<" "<<eepf[i] / h / sqrt(energy)<<endl;
    }
    f.close();
}

//---------------------------------------------------------------------//
// save IFED data (all ion species together)                           //
//---------------------------------------------------------------------//

void save_ifed(void) {
    double p, g, energy;
    ifed_vector ifed_pow {0}, ifed_gnd {0};
    for (const auto &s : gas.ions){
        for (size_t i{0}; i<N_IFED; ++i){ ifed_pow[i] += s.ifed_pow[i]; ifed_gnd[i] += s.ifed_gnd[i]; }
    }
    ofstream f("ifed.dat");
    f<<scientific;
    double h_pow = accumulate(ifed_pow.begin(),ifed_pow.end(),0.0);
    double h_gnd = accumulate(ifed_gnd.begin(),ifed_gnd.end(),0.0);
    h_pow *= DE_IFED;
    h_gnd *= DE_IFED;
    mean_i_energy_pow = 0.0;
    mean_i_energy_gnd = 0.0;
    for(size_t i{0}; i<N_IFED;++i){
        energy = (i + 0.5) * DE_IFED;
        p = static_cast<double>(ifed_pow[i]) / h_pow;
        g = static_cast<double>(ifed_gnd[i]) / h_gnd;
        f<<energy<<" "<<p<<" "<<g<<endl;
        mean_i_energy_pow += energy * p;
        mean_i_energy_gnd += energy * g;
    }
    f.close();
}

//--------------------------------------------------------------------//
// save XT data                                                       //
//--------------------------------------------------------------------//

void save_xt_1(xt_distr &distr, string fname) {
    ofstream f(fname);
    ostream_iterator<double> tof(f," ");
    auto it=distr.begin();

    f<<setprecision(8)<<fixed<<scientific;
    for(size_t i{0};i<static_cast<size_t>(N_G);++i){
        copy_n(it,N_XT,tof);
        advance(it,N_XT);
        f<<endl;
    }
    f.close();
}



void norm_all_xt(void){
    // normalize all XT data

    double f1 = static_cast<double>(N_XT) / static_cast<double>(no_of_cycles * N_T);
    double f2 = WEIGHT / (ELECTRODE_AREA * DX) / (no_of_cycles * (PERIOD / static_cast<double>(N_XT)));

    transform(pot_xt.begin(),pot_xt.end(),pot_xt.begin(),[=](auto y){return f1*y;});
    transform(efield_xt.begin(),efield_xt.end(),efield_xt.begin(),[=](auto y){return f1*y;});
    transform(ne_xt.begin(),ne_xt.end(),ne_xt.begin(),[=](auto y){return f1*y;});
    transform(ni_xt.begin(),ni_xt.end(),ni_xt.begin(),[=](auto y){return f1*y;});

    transform(ue_xt.begin(),ue_xt.end(),counter_e_xt.begin(),ue_xt.begin(),[](auto x, auto y){if(y>0){return x/y;}else{return 0.0;}});
    transform(ue_xt.begin(),ue_xt.end(),ne_xt.begin(),je_xt.begin(),[=](auto x, auto y){return -x*y*E_CHARGE;});
    transform(meanee_xt.begin(),meanee_xt.end(),counter_e_xt.begin(),meanee_xt.begin(),[](auto x, auto y){if(y>0){return x/y;}else{return 0.0;}});
    transform(ioniz_rate_xt.begin(),ioniz_rate_xt.end(),counter_e_xt.begin(),ioniz_rate_xt.begin(),[=](auto x, auto y){if(y>0){return x*f2;}else{return 0.0;}});
    for (auto &a : exc_rate_xt)
        transform(a.begin(),a.end(),counter_e_xt.begin(),a.begin(),[=](auto x, auto y){if(y>0){return x*f2;}else{return 0.0;}});

    transform(ui_xt.begin(),ui_xt.end(),counter_i_xt.begin(),ui_xt.begin(),[](auto x, auto y){if(y>0){return x/y;}else{return 0.0;}});
    transform(ui_xt.begin(),ui_xt.end(),ni_xt.begin(),ji_xt.begin(),[=](auto x, auto y){return x*y*E_CHARGE;});
    transform(meanei_xt.begin(),meanei_xt.end(),counter_i_xt.begin(),meanei_xt.begin(),[](auto x, auto y){if(y>0){return x/y;}else{return 0.0;}});

    if (RECOMB_ON)                                        // recombination events -> rate [m^-3 s^-1], as ioniz_rate_xt
        transform(recomb_xt.begin(),recomb_xt.end(),recomb_xt.begin(),[=](auto y){return f2*y;});
    if (META_ON) {                                        // metastable XT: mean density over the bin [m^-3]
        const double f3 = 1.0 / (static_cast<double>(no_of_cycles) * static_cast<double>(N_BIN));
        for (auto &a : meta_n_xt) transform(a.begin(),a.end(),a.begin(),[=](auto y){return f3*y;});
    }
    transform(je_xt.begin(),je_xt.end(),efield_xt.begin(),powere_xt.begin(),[=](auto x, auto y){return x*y;});
    transform(ji_xt.begin(),ji_xt.end(),efield_xt.begin(),poweri_xt.begin(),[=](auto x, auto y){return x*y;});
}


void save_all_xt(void){

    save_xt_1(pot_xt, "pot_xt.dat");
    save_xt_1(efield_xt, "efield_xt.dat");
    save_xt_1(ne_xt, "ne_xt.dat");
    save_xt_1(ni_xt, "ni_xt.dat");
    save_xt_1(je_xt, "je_xt.dat");
    save_xt_1(ji_xt, "ji_xt.dat");
    save_xt_1(powere_xt, "powere_xt.dat");
    save_xt_1(poweri_xt, "poweri_xt.dat");
    save_xt_1(meanee_xt, "meanee_xt.dat");
    save_xt_1(meanei_xt, "meanei_xt.dat");
    save_xt_1(ioniz_rate_xt, "ioniz_xt.dat");
    if (RECOMB_ON) save_xt_1(recomb_xt, "recomb_xt.dat");    // [m^-3 s^-1], N_G rows x N_XT time bins (as ioniz_xt.dat)
    if (META_ON) {                                        // stage E: density held during each bin, mean over the cycles
        save_xt_1(meta_n_xt[0], "meta_he_xt.dat");        // [m^-3], N_G rows x N_XT time bins (as ne_xt.dat)
        save_xt_1(meta_n_xt[1], "meta_he2_xt.dat");
    }
    if (exc_proc.empty()) return;
    ofstream f("exc_xt_processes.txt");                   // excitation_xt: which process each exc_xt_<k>.dat holds
    f<<"# k  threshold [eV]  process   (exc_xt_<k>.dat: rate [m^-3 s^-1], N_G rows x N_XT time bins, as ioniz_xt.dat)"<<endl;
    for (size_t q=0; q<exc_proc.size(); ++q){
        const ElectronProcess &e = gas.eproc[exc_proc[q]];
        f<<q+1<<"  "<<e.threshold<<"  "<<e.name<<endl;
        save_xt_1(exc_rate_xt[q], "exc_xt_" + to_string(q+1) + ".dat");
    }
}

//---------------------------------------------------------------------//
// simulation report including stability and accuracy conditions       //
// (lines per ion species are written only when there is more than one //
// species, so that the Ar report is identical to upstream)            //
//---------------------------------------------------------------------//

string label(const string &s){                                   // left-aligned label of the info.txt lines
    string r = s;
    if (r.size() < 38) r.append(38 - r.size(), ' ');
    return r + "= ";
}

void check_and_save_info(void){
    ofstream f("info.txt");
    string line (80,'-');
    f<<setprecision(4)<<fixed<<scientific;
    const bool multi = gas.ions.size() > 1;

    Ullong N_i_coll = 0, N_i_abs_pow = 0, N_i_abs_gnd = 0;
    for (const auto &s : gas.ions){ N_i_coll += s.N_coll; N_i_abs_pow += s.N_abs_pow; N_i_abs_gnd += s.N_abs_gnd; }

    double density = cumul_e_density[N_G / 2]
                        / static_cast<double>(no_of_cycles) / static_cast<double>(N_T);            // e density @ center
    double plas_freq = E_CHARGE * sqrt(density / EPSILON0 / E_MASS);                               // e plasma frequency @ center
    double meane = mean_energy_accu_center / static_cast<double>(mean_energy_counter_center);      // e mean energy @ center
    double kT = 2.0 * meane * EV_TO_J / 3.0;                                                       // k T_e @ center (approximate)
    double debye_length = sqrt(EPSILON0 * kT / density) / E_CHARGE;                                // e Debye length @ center
    double sim_time =  static_cast<double>(no_of_cycles) / FREQUENCY;                              // simulated time
    double ecoll_freq =  static_cast<double>(N_e_coll) / sim_time /  static_cast<double>(N_e);     // e collision frequency
    double icoll_freq =  static_cast<double>(N_i_coll) / sim_time /  static_cast<double>(total_ions());   // ion collision frequency

    f<<"########################## eduPIC simulation report ############################"<<endl;
    f<<"Simulation parameters:"<<endl;
    f<<"Gap distance                          = "<<L<<" [m]"<<endl;
    f<<"# of grid divisions                   = "<<N_G<<endl;
    f<<"Frequency                             = "<<FREQUENCY<<" [Hz]"<<endl;
    f<<"# of time steps / period              = "<<N_T<<endl;
    if (!multi) {
        f<<"# of electron / ion time steps        = "<<gas.ions[0].n_sub<<endl;
    } else {
        for (const auto &s : gas.ions) f<<label("# of electron / ion time steps " + s.name)<<s.n_sub<<endl;
    }
    f<<"Voltage amplitude                     = "<<VOLTAGE<<" [V]"<<endl;
    if (DRIVE_CURRENT) {
        f<<"Drive: current source, J0 (next)      = "<<J0_AMP<<" [A m^{-2}] (voltage_V only initialized the surface charge)"<<endl;
        f<<"DC choke                              = "<<DC_CHOKE<<" [H m^2] (0: no DC path)"<<endl;
        if (POWER_CONTROL) f<<"Power control: target                 = "<<P_TARGET<<" [W m^{-2}], gain "<<P_GAIN<<", max step "<<P_MAX_STEP
                            <<", every "<<P_UPDATE_CYCLES<<" cycle(s)"<<endl;
        f<<"(per-cycle V(0), current and powers in drive_log.dat)"<<endl;
    }
    f<<label("Pressure (" + gas.name + ")")<<PRESSURE<<" [Pa]"<<endl;
    f<<"Temperature                           = "<<TEMPERATURE<<" [K]"<<endl;
    f<<"Superparticle weight                  = "<<WEIGHT<<endl;
    f<<"# of simulation cycles in this run    = "<<no_of_cycles<<endl;
    f<<line<<endl;
    f<<"Plasma characteristics:"<<endl;
    f<<"Electron density @ center             = "<<density<<" [m^{-3}]"<<endl;
    f<<"Plasma frequency @ center             = "<<plas_freq<<" [rad/s]"<<endl;
    f<<"Debye length @ center                 = "<<debye_length<<" [m]"<<endl;
    f<<"Electron collision frequency          = "<<ecoll_freq<<" [1/s]"<<endl;
    f<<"Ion collision frequency               = "<<icoll_freq<<" [1/s]"<<endl;
    if (HE2_CONV) {                                       // stage C diagnostics
        for (const auto &s : gas.ions)
            f<<label(s.name + ": collisions in this run")<<static_cast<double>(s.N_coll)
             <<(s.nu_const > 0 ? " (Langevin, nu = " + to_string(s.nu_const) + " 1/s)" : string(""))<<endl;
        const double k_meas = (N_CONV_TESTED > 0)
            ? -log(1.0 - static_cast<double>(N_CONV) / static_cast<double>(N_CONV_TESTED))
              / (static_cast<double>(CONV_EVERY) * DT_E * GAS_DENSITY * GAS_DENSITY) : 0.0;
        f<<"He+ -> He2+ conversions in this run   = "<<static_cast<double>(N_CONV)<<" of "<<static_cast<double>(N_CONV_TESTED)
         <<" He+ tested (P = "<<P_CONV<<" per test, every "<<CONV_EVERY<<" steps)"<<endl;
        f<<"He+ -> He2+ k_conv measured / input   = "<<k_meas<<" / "<<K_CONV<<" [m^6/s]"<<endl;
    }
    if (RECOMB_ON) {                                      // He2+ recombination (2026-11-08), sums over the cycles of this run
        const double wa = WEIGHT / ELECTRODE_AREA, ex = static_cast<double>(rc_run.psum) / RC_PSCALE;
        f<<"He2+ recombination events (run)       = "<<static_cast<double>(rc_run.events)<<" of "<<ex<<" expected (sum of P); "
         <<static_cast<double>(rc_run.noelec)<<" lost (no electron in the cell), "<<static_cast<double>(rc_run.redraw)<<" redraws"<<endl;
        f<<"He2+ recombination rate (period mean) = "<<(rc_run_cycles > 0 ? static_cast<double>(rc_run.events) * wa / (rc_run_cycles * PERIOD) : 0.0)
         <<" [m^-2 s^-1]; tested every "<<RECOMB_EVERY<<" steps, model "<<(RECOMB_MODEL == RecombModel::DELOCHE ? "deloche" : "stevefelt")<<endl;
        f<<"(per cycle: recomb_log.dat; XT rate: recomb_xt.dat)"<<endl;
    }
    if (META_ON && meta_run_cycles > 0) {                 // stage E: period means over the cycles of this run (fluid time)
        const double tf = meta_run_cycles * META_ACCEL * PERIOD;
        const char *nm[2] = {"He*", "He2*"}, *gr[2] = {"powered", "grounded"};
        const int gout = (META_U >= 0) ? 1 : 0;
        f<<"Metastables (stage E): period means over the "<<meta_run_cycles<<" cycle(s) of this run, fluid time "<<tf
         <<" [s] (meta_accel "<<META_ACCEL<<"), gas velocity "<<META_U<<" [m/s]"<<endl;
        for (int s=0; s<2; ++s) for (int g=0; g<2; ++g)
            f<<label(string(nm[s]) + " flux, " + gr[g] + " grid holes")<<meta_run.hole[s][g] / tf
             <<" [m^{-2} s^{-1}] (kinetic); wires "<<meta_run.wire[s][g] / tf<<endl;
        for (int s=0; s<2; ++s)
            f<<label(string(nm[s]) + " convective, " + gr[gout] + " holes")<<meta_run.flow[s] / tf
             <<" [m^{-2} s^{-1}]; leaving through the "<<gr[gout]<<" holes (kinetic + convective) "
             <<(meta_run.hole[s][gout] + meta_run.flow[s]) / tf<<endl;
        f<<label("He* production / k3 conversion")<<meta_run.prod / tf<<" / "<<meta_run.conv / tf<<" [m^{-2} s^{-1}]"<<endl;
        f<<label("Pooling pairs He+ / He2+")<<static_cast<double>(meta_run.pairs[0]) / meta_run_cycles<<" / "
         <<static_cast<double>(meta_run.pairs[1]) / meta_run_cycles<<" per cycle (superparticles)"<<endl;
        f<<label("Metastable SEE, powered / grounded")<<static_cast<double>(meta_run.see[0]) / meta_run_cycles<<" / "
         <<static_cast<double>(meta_run.see[1]) / meta_run_cycles<<" per cycle (superparticles)"<<endl;
        f<<"(per cycle: meta_log.dat; time resolved, last cycle: meta_flux_t.dat; XT densities: meta_he_xt.dat, meta_he2_xt.dat)"<<endl;
    }
    f<<line<<endl;
    f<<"Stability and accuracy conditions:"<<endl;
    auto conditions_OK = true;
    auto c = plas_freq * DT_E;
    f<<"Plasma frequency @ center * DT_e      = "<<c<<" (OK if less than 0.20)"<<endl;
    if (c > 0.2) {conditions_OK = false;}
    c = DX / debye_length;
    f<<"DX / Debye length @ center            = "<<c<<" (OK if less than 1.00)"<<endl;
    if (c > 1.0) {conditions_OK = false;}
    c = max_electron_coll_freq() * DT_E;
    f<<"Max. electron coll. frequency * DT_E  = "<<c<<" (OK if less than 0.05"<<endl;
    if (c > 0.05) {conditions_OK = false;}
    if (META_ON) {                                        // one electron-metastable test per update (review 2026-11-02)
        c = META_NUDT_MAX;
        f<<"Max. e-metastable coll. freq. * DT_M  = "<<c<<" (OK if less than 0.05)"<<endl;
        if (c > 0.05) {conditions_OK = false;}
    }
    for (const auto &s : gas.ions){
        c = (ION_CHECK_REACHED ? max_ion_coll_freq(s, s.e_cm_max) : max_ion_coll_freq(s)) * s.dt;
        if (!multi) f<<"Max. ion coll. frequency * DT_I       = "<<c<<" (OK if less than 0.05)"<<endl;
        else        f<<label("Max. " + s.name + " coll. frequency * DT_I")<<c<<" (OK if less than 0.05)"<<endl;
        if (c > 0.05) {conditions_OK = false;}
        if (ION_CHECK_REACHED) {                          // the bound over the CM energies reached, and the table bound
            f<<label("  " + s.name + ": max. CM energy tested")<<s.e_cm_max<<" [eV] (ion_collision_check = reached)"<<endl;
            f<<label("  " + s.name + ": whole table * DT_I")<<max_ion_coll_freq(s) * s.dt<<" (INFO)"<<endl;
        }
    }
    if (conditions_OK == false){
        // upstream stopped here without saving any diagnostics; they are now saved anyway, with this warning
        f<<line<<endl;
        f<<"** STABILITY AND ACCURACY CONDITION(S) VIOLATED - REFINE SIMULATION SETTINGS! **"<<endl;
        f<<"** (diagnostics saved anyway: check whether the violation matters)            **"<<endl;
        f<<line<<endl;
        cout<<">> eduPIC: WARNING: STABILITY AND ACCURACY CONDITION(S) VIOLATED! "<<endl;
        cout<<">> eduPIC: for details see 'info.txt'; diagnostics are saved anyway"<<endl;
    }
    {
        // calculate maximum energy for which the Courant condition holds:
        double v_max = DX / DT_E;
        double e_max = 0.5 * E_MASS * v_max * v_max / EV_TO_J;
        f<<"Max e- energy for CFL     condition   = "<<e_max<<endl;
        f<<"Check EEPF to ensure that CFL is fulfilled for the majority of the electrons!"<<endl;
        f<<line<<endl;

        // saving of the following data is done here as some of the further lines need data
        // that are computed / normalized in these functions

        cout<<">> eduPIC: saving diagnostics data"<<endl;
        save_density();
        save_eepf();
        save_ifed();
        norm_all_xt();
        save_all_xt();
        f<<"Particle characteristics at the electrodes:"<<endl;
        f<<"Ion flux at powered electrode         = "<<N_i_abs_pow * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
        f<<"Ion flux at grounded electrode        = "<<N_i_abs_gnd * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
        if (multi) {
            for (const auto &s : gas.ions){
                f<<label(s.name + " flux at powered electrode")<<s.N_abs_pow * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
                f<<label(s.name + " flux at grounded electrode")<<s.N_abs_gnd * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
            }
        }
        f<<"Mean ion energy at powered electrode  = "<<mean_i_energy_pow<<" [eV]"<<endl;
        f<<"Mean ion energy at grounded electrode = "<<mean_i_energy_gnd<<" [eV]"<<endl;
        f<<"Electron flux at powered electrode    = "<<N_e_abs_pow * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
        f<<"Electron flux at grounded electrode   = "<<N_e_abs_gnd * WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD)<<" [m^{-2} s^{-1}]"<<endl;
        if (STAGE_D) {                                    // the fluxes above count the particles leaving the gap
            const double fl = WEIGHT / ELECTRODE_AREA / (no_of_cycles * PERIOD);
            f<<line<<endl;
            f<<"Grid electrodes: transparency pow / gnd = "<<TAU_POW<<" / "<<TAU_GND<<", e_reflection = "<<E_REFLECTION<<endl;
            for (const auto &s : gas.ions) f<<label("  see_gamma." + s.name)<<s.see_gamma<<endl;
            if (SEE_ON) f<<label("  see_energy")<<SEE_ENERGY<<" [eV]"<<endl;
            f<<"Electron flux through powered grid    = "<<N_e_thru_pow * fl<<" [m^{-2} s^{-1}] (included above)"<<endl;
            f<<"Electron flux through grounded grid   = "<<N_e_thru_gnd * fl<<" [m^{-2} s^{-1}] (included above)"<<endl;
            f<<"Electron flux reflected at powered    = "<<N_e_refl_pow * fl<<" [m^{-2} s^{-1}] (not included above)"<<endl;
            f<<"Electron flux reflected at grounded   = "<<N_e_refl_gnd * fl<<" [m^{-2} s^{-1}] (not included above)"<<endl;
            for (const auto &s : gas.ions){
                f<<label(s.name + " flux through powered grid")<<s.N_thru_pow * fl<<" [m^{-2} s^{-1}] (included above)"<<endl;
                f<<label(s.name + " flux through grounded grid")<<s.N_thru_gnd * fl<<" [m^{-2} s^{-1}] (included above)"<<endl;
                f<<label("SEE flux by " + s.name + " at powered")<<s.N_see_pow * fl<<" [m^{-2} s^{-1}]"<<endl;
                f<<label("SEE flux by " + s.name + " at grounded")<<s.N_see_gnd * fl<<" [m^{-2} s^{-1}]"<<endl;
            }
            f<<"Counts (pow / gnd): e- reflected "<<N_e_refl_pow<<" / "<<N_e_refl_gnd<<", e- through "<<N_e_thru_pow<<" / "<<N_e_thru_gnd
             <<", e- out "<<N_e_abs_pow<<" / "<<N_e_abs_gnd<<endl;
            for (const auto &s : gas.ions)
                f<<"Counts (pow / gnd): "<<s.name<<" out "<<s.N_abs_pow<<" / "<<s.N_abs_gnd<<", through "<<s.N_thru_pow<<" / "<<s.N_thru_gnd
                 <<", SEE "<<s.N_see_pow<<" / "<<s.N_see_gnd<<endl;
        }

        // calculate spatially and temporally averaged power absorption by the electrons and ions


        auto power_e = accumulate(powere_xt.begin(), powere_xt.end(), 0.0) / static_cast<double>(N_XT * N_G);
        auto power_i = accumulate(poweri_xt.begin(), poweri_xt.end(), 0.0) / static_cast<double>(N_XT * N_G);
        f<<line<<endl;
        f<<"Absorbed power calculated as <j*E>:"<<endl;
        f<<"Electron power density (average)      = "<<power_e<<" [W m^{-3}]"<<endl;
        f<<"Ion power density (average)           = "<<power_i<<" [W m^{-3}]"<<endl;
        f<<"Total power density (average)         = "<<power_e+power_i<<" [W m^{-3}]"<<endl;
        f<<line<<endl;
        f.close();

    }
}

//---------------------------------------------------------------------//
// swarm mode: electrons in a uniform constant field E = (E/N) N along //
// +x, no walls, no space charge ([P1] Section 3.1)                 //
// every step: push, collide_electrons (the discharge-mode collision   //
// code), discard the ions created, population control (random        //
// deletion down to swarm_n_e when the number exceeds twice that)      //
// diagnostics per electron and step, averaged over swarm_blocks       //
// blocks; mean and standard error of the block values are written    //
// to swarm_results.txt, block values to swarm_blocks.dat, the EEPF    //
// to swarm_eepf.dat. Energies in eV, velocities in m/s.               //
//---------------------------------------------------------------------//

struct SwarmBlock {
    double          n       = 0;     // electron-steps (electrons present at the push, summed over steps)
    double          eps     = 0;     // sum of energies with the time-centred velocity [eV]
    double          vx_push = 0;     // sum of v_x after the push, before the collisions [m/s]
    double          vx_cent = 0;     // sum of the time-centred v_x [m/s]
    double          work    = 0;     // energy gained in the pushes [eV]
    double          dE_coll = 0;     // energy change in the collision steps, new electrons included [eV]
    vector<double>  kexp;            // per process: sum of sigma_j(energy) v after the push [m^3/s]
    vector<Ullong>  counts;          // per process: real collisions
};

void run_swarm(void){
    const double    E_FIELD   = SWARM_EN_TD * 1.0e-21 * GAS_DENSITY;   // field along +x [V/m]
    const double    DV        = E_CHARGE * E_FIELD / E_MASS * DT_E;    // velocity change per step, along -x [m/s]
    const size_t    NP        = gas.eproc.size();
    const size_t    N_TARGET  = static_cast<size_t>(SWARM_N_E);
    const long long PER_BLOCK = SWARM_MEASURE_STEPS / SWARM_BLOCKS;
    const long long N_STEPS   = SWARM_RELAX_STEPS + SWARM_MEASURE_STEPS;
    const double    NU_MAX    = max_electron_coll_freq();             // bin-centre maximum, as in info.txt [1/s]
    const double    P_MAX     = 1.0 - exp(- NU_MAX * DT_E);

    cout<<">> eduPIC: swarm mode: E/N = "<<SWARM_EN_TD<<" Td, E = "<<E_FIELD<<" V/m, N = "<<GAS_DENSITY
        <<" m^-3, dt = "<<DT_E<<" s, P = 1 - exp(-nu_max dt) = "<<P_MAX<<endl;

    N_e = N_TARGET;                                       // electrons at rest, or Maxwellian (init_Te_K)
    x_e.assign(N_e, 0.0);  vx_e.assign(N_e, 0.0);  vy_e.assign(N_e, 0.0);  vz_e.assign(N_e, 0.0);
    if (INIT_TE > 0) {
        normal_distribution<> RE(0.0, sqrt(K_BOLTZMANN * INIT_TE / E_MASS));
        for (size_t k=0; k<N_e; ++k) { vx_e[k] = RE(MTgen); vy_e[k] = RE(MTgen); vz_e[k] = RE(MTgen); }
    }

    vector<SwarmBlock> blocks;
    vector<double>     eepf_s(N_EEPF, 0.0);
    double             eepf_over = 0;                     // electron-steps above the EEPF range
    Ullong             n_deleted = 0;
    vector<Ullong>     counts(NP, 0);
    SwarmBlock         acc;
    time_t             t_start = time(nullptr);

    for (long long step=0; step<N_STEPS; ++step){
        const bool measure = (step >= SWARM_RELAX_STEPS);
        STEP_ID = static_cast<uint64_t>(step);                // philox counter
        if (measure && (step - SWARM_RELAX_STEPS) % PER_BLOCK == 0) {
            acc = SwarmBlock();  acc.kexp.assign(NP, 0.0);  fill(counts.begin(), counts.end(), 0);
        }

        // push (positions are not advanced: nothing depends on x)

        double e_before = 0;                              // energy before the collision step [eV]
        if (USE_PHILOX) {
            // chunked: per chunk eps, vx_cent, vx_push, work, e_before, kexp[NP], eepf_over; summed in chunk order
            const size_t M = 6 + NP, nch = n_chunks(N_e);
            static vector<double> part;
            if (measure) part.assign(nch * M, 0.0);
            #pragma omp parallel for schedule(static)
            for (size_t c=0; c<nch; ++c){
                double *a = measure ? &part[c * M] : nullptr;
                const int th = thread_id();
                const size_t k1 = min(N_e, (c + 1) * CHUNK);
                for (size_t k=c*CHUNK; k<k1; ++k){
                    const double v0 = vx_e[k];
                    vx_e[k] = v0 - DV;
                    if (measure) {
                        const double vp2  = vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k];
                        const double vc   = v0 - 0.5 * DV;
                        const double eps  = 0.5 * E_MASS * (vc * vc + vp2) / EV_TO_J;
                        const double e1   = 0.5 * E_MASS * (vx_e[k] * vx_e[k] + vp2) / EV_TO_J;
                        a[0] += eps;
                        a[1] += vc;
                        a[2] += vx_e[k];
                        a[3] += e1 - 0.5 * E_MASS * (v0 * v0 + vp2) / EV_TO_J;
                        a[4] += e1;
                        const size_t ie = min(static_cast<int>(e1 / DE_CS + 0.5), CS_RANGES-1);
                        const double v1 = sqrt(vx_e[k] * vx_e[k] + vp2);
                        for (size_t j=0; j<NP; ++j) a[6+j] += gas.eproc[j].sigma[ie] * v1;
                        const size_t ib = static_cast<size_t>(eps / DE_EEPF);
                        if (ib < static_cast<size_t>(N_EEPF)) tl_eepf[th * N_EEPF + ib] += 1.0; else a[5] += 1.0;
                    }
                }
            }
            if (measure && nch > 0) {
                vector<double> tot(M);
                sum_chunks(part, nch, M, tot.data());
                acc.eps += tot[0];  acc.vx_cent += tot[1];  acc.vx_push += tot[2];  acc.work += tot[3];
                e_before = tot[4];  eepf_over += tot[5];
                for (size_t j=0; j<NP; ++j) acc.kexp[j] += tot[6+j];
            }
        } else
        for (size_t k=0; k<N_e; ++k){
            const double v0 = vx_e[k];
            vx_e[k] = v0 - DV;
            if (measure) {
                const double vp2  = vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k];
                const double vc   = v0 - 0.5 * DV;
                const double eps  = 0.5 * E_MASS * (vc * vc + vp2) / EV_TO_J;
                const double e1   = 0.5 * E_MASS * (vx_e[k] * vx_e[k] + vp2) / EV_TO_J;
                acc.eps     += eps;
                acc.vx_cent += vc;
                acc.vx_push += vx_e[k];
                acc.work    += e1 - 0.5 * E_MASS * (v0 * v0 + vp2) / EV_TO_J;
                e_before    += e1;
                // as in collide_electrons for cold targets; with thermal targets the true rate <sigma(g) g> differs
                // from sigma(v) v by O((v_atom/v)^2) ~ 1e-5 (not corrected)
                const size_t ie = min(static_cast<int>(e1 / DE_CS + 0.5), CS_RANGES-1);
                const double v1 = sqrt(vx_e[k] * vx_e[k] + vp2);
                for (size_t j=0; j<NP; ++j) acc.kexp[j] += gas.eproc[j].sigma[ie] * v1;
                const size_t ib = static_cast<size_t>(eps / DE_EEPF);
                if (ib < static_cast<size_t>(N_EEPF)) eepf_s[ib] += 1.0; else eepf_over += 1.0;
            }
        }
        if (measure) acc.n += static_cast<double>(N_e);

        // collisions (production code), then discard the ions they created

        collide_electrons(measure ? &counts : nullptr);
        if (measure) {
            double e_after = 0;
            if (USE_PHILOX) {
                const size_t nch = n_chunks(N_e);
                static vector<double> part;
                part.assign(nch, 0.0);
                #pragma omp parallel for schedule(static)
                for (size_t c=0; c<nch; ++c){
                    const size_t k1 = min(N_e, (c + 1) * CHUNK);
                    double t = 0.0;
                    for (size_t k=c*CHUNK; k<k1; ++k)
                        t += 0.5 * E_MASS * (vx_e[k] * vx_e[k] + vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k]) / EV_TO_J;
                    part[c] = t;
                }
                for (size_t c=0; c<nch; ++c) e_after += part[c];
            } else
            for (size_t k=0; k<N_e; ++k)
                e_after += 0.5 * E_MASS * (vx_e[k] * vx_e[k] + vy_e[k] * vy_e[k] + vz_e[k] * vz_e[k]) / EV_TO_J;
            acc.dE_coll += e_after - e_before;
        }
        for (auto &s : gas.ions) { s.x.clear(); s.vx.clear(); s.vy.clear(); s.vz.clear(); s.N = 0; }

        // population control: keep a random subset of N_TARGET electrons (partial Fisher-Yates shuffle)

        if (N_e > 2 * N_TARGET) {
            PhiloxRng prng(0, static_cast<uint64_t>(step), PH_SWARM_POP);       // philox: one serial stream
            for (size_t i=0; i<N_TARGET; ++i){
                const double r = USE_PHILOX ? prng.u01() : R01(MTgen);
                size_t j = i + static_cast<size_t>(r * static_cast<double>(N_e - i));
                if (j >= N_e) j = N_e - 1;
                swap(x_e[i], x_e[j]);  swap(vx_e[i], vx_e[j]);  swap(vy_e[i], vy_e[j]);  swap(vz_e[i], vz_e[j]);
            }
            n_deleted += N_e - N_TARGET;
            N_e = N_TARGET;
            x_e.resize(N_e);  vx_e.resize(N_e);  vy_e.resize(N_e);  vz_e.resize(N_e);
        }

        if (measure && (step - SWARM_RELAX_STEPS + 1) % PER_BLOCK == 0) { acc.counts = counts; blocks.push_back(acc); }
        if ((step + 1) % max(1LL, N_STEPS / 20) == 0)
            cout<<" step = "<<setw(12)<<step+1<<" / "<<N_STEPS<<(measure ? " (measuring)" : " (relaxing)")
                <<"  #e = "<<setw(8)<<N_e<<endl;
    }
    const double run_s = difftime(time(nullptr), t_start);
    if (USE_PHILOX)                                       // per-thread EEPF counts (integers: exact in any order)
        for (size_t th=0; th<tl_center_count.size(); ++th)
            for (int i=0; i<N_EEPF; ++i) eepf_s[i] += tl_eepf[th * N_EEPF + i];

    // block values: per electron; rate coefficients and powers reduced by the gas density N

    const int NQ = 7 + 2 * static_cast<int>(NP);
    vector<string> qname = {"mean_energy_eV", "W_disp_m_s", "W_cent_m_s", "power_field_per_N_eV_m3_s",
                            "power_coll_per_N_eV_m3_s", "power_growth_per_N_eV_m3_s", "power_balance_residual"};
    for (size_t j=0; j<NP; ++j) qname.push_back("k_count.C" + to_string(j+1) + "_m3_s");
    for (size_t j=0; j<NP; ++j) qname.push_back("k_expected.C" + to_string(j+1) + "_m3_s");
    vector<vector<double>> val(blocks.size(), vector<double>(NQ, 0.0));
    for (size_t b=0; b<blocks.size(); ++b){
        const SwarmBlock &B = blocks[b];
        const double tN = B.n * DT_E * GAS_DENSITY;      // electron-time times N [s m^-3]
        double nu_iz_N = 0;
        for (size_t j=0; j<NP; ++j) if (gas.eproc[j].type == EProcType::IONIZATION) nu_iz_N += B.counts[j] / tN;
        auto &v = val[b];
        v[0] = B.eps / B.n;
        v[1] = - B.vx_push / B.n;
        v[2] = - B.vx_cent / B.n;
        v[3] = B.work / tN;
        v[4] = - B.dE_coll / tN;
        v[5] = nu_iz_N * v[0];
        v[6] = (v[3] - v[4] - v[5]) / v[3];
        for (size_t j=0; j<NP; ++j) { v[7+j] = B.counts[j] / tN;  v[7+NP+j] = B.kexp[j] / B.n; }
    }
    vector<double> mean(NQ, 0.0), serr(NQ, 0.0);
    const double nb = static_cast<double>(blocks.size());
    for (int q=0; q<NQ; ++q){
        for (const auto &v : val) mean[q] += v[q] / nb;
        double s2 = 0;
        for (const auto &v : val) s2 += (v[q] - mean[q]) * (v[q] - mean[q]);
        serr[q] = sqrt(s2 / (nb - 1.0) / nb);
    }

    ofstream f("swarm_results.txt");
    f<<setprecision(10);
    f<<"# eduPIC swarm mode (docs/benchmarks.md, \"PIC swarm mode\"); W = drift velocity along -E (positive)"<<endl;
    f<<"# W_disp: v_x after the push (the displacement per step); W_cent: time-centred v_x (eduPIC convention)"<<endl;
    f<<"# k_count: counted real collisions; k_expected: <sigma_j v> with the speed after the push"<<endl;
    f<<"# powers per electron divided by N [eV m^3/s], as in BOLSIG+; growth = nu_iz,count/N * mean energy"<<endl;
    f<<"E_N_Td = "<<SWARM_EN_TD<<endl;
    f<<"E_field_V_m = "<<E_FIELD<<endl;
    f<<"gas_density_m3 = "<<GAS_DENSITY<<endl;
    f<<"dt_s = "<<DT_E<<endl;
    f<<"nu_max_s = "<<NU_MAX<<endl;
    f<<"P_max = "<<P_MAX<<endl;
    f<<"collision_scheme = "<<(COLL_SCHEME == CollScheme::NULL_COLLISION ? "null"
                               : COLL_SCHEME == CollScheme::PER_PARTICLE_SCREENED ? "per_particle_screened"
                               : "per_particle")<<endl;
    if (COLL_SCHEME != CollScheme::PER_PARTICLE) f<<"P_null = "<<P_NULL_E<<endl;
    f<<"electron_targets = "<<(THERMAL_E ? "thermal" : "cold")<<endl;
    if (THERMAL_E) f<<"T_gas_K = "<<TEMPERATURE<<endl;
    if (USE_PHILOX) f<<"rng = philox"<<endl;              // line absent with mt19937 (output unchanged)
    f<<"n_e_target = "<<N_TARGET<<endl;
    f<<"relax_steps = "<<SWARM_RELAX_STEPS<<endl;
    f<<"measure_steps = "<<SWARM_MEASURE_STEPS<<endl;
    f<<"blocks = "<<blocks.size()<<endl;
    f<<"electrons_deleted = "<<n_deleted<<endl;
    f<<"eepf_fraction_above_range = "<<eepf_over / (accumulate(eepf_s.begin(), eepf_s.end(), 0.0) + eepf_over)<<endl;
    f<<"run_time_s = "<<run_s<<endl;
    for (size_t j=0; j<NP; ++j){
        const auto &p = gas.eproc[j];
        f<<"# C"<<j+1<<" = "<<p.name<<", "<<(p.type == EProcType::ELASTIC ? "elastic" : p.type == EProcType::EXCITATION ? "excitation" : "ionization")
         <<", threshold "<<p.threshold<<" eV"<<endl;
    }
    f<<"# quantity  mean  standard_error (from the block values)"<<endl;
    for (int q=0; q<NQ; ++q) f<<qname[q]<<" "<<mean[q]<<" "<<serr[q]<<endl;
    f.close();

    ofstream fb("swarm_blocks.dat");
    fb<<setprecision(10)<<"# block";
    for (const auto &s : qname) fb<<" "<<s;
    fb<<endl;
    for (size_t b=0; b<val.size(); ++b){
        fb<<b;
        for (double x : val[b]) fb<<" "<<x;
        fb<<endl;
    }
    fb.close();

    ofstream fe("swarm_eepf.dat");                        // normalized to all electron-steps: sum f sqrt(e) de = 1 - fraction above range
    fe<<scientific<<"# energy_eV  EEPF_eV^-3/2  counts"<<endl;
    const double total = accumulate(eepf_s.begin(), eepf_s.end(), 0.0) + eepf_over;
    for (int i=0; i<N_EEPF; ++i){
        const double e = (i + 0.5) * DE_EEPF;
        fe<<e<<" "<<eepf_s[i] / (total * DE_EEPF) / sqrt(e)<<" "<<eepf_s[i]<<endl;
    }
    fe.close();

    cout<<">> eduPIC: swarm run completed in "<<run_s<<" s; mean energy = "<<mean[0]<<" +- "<<serr[0]
        <<" eV, W_disp = "<<mean[1]<<" +- "<<serr[1]<<" m/s"<<endl;
}

//---------------------------------------------------------------------//
// append the parameters of this invocation to input_history.txt       //
//---------------------------------------------------------------------//

//---------------------------------------------------------------------//
// ion swarm (stage C tests C1, C2; 2026-10-31): ions of all species   //
// in a uniform field E along +x in the gas, positions not tracked.    //
// Every step: push (time-centred velocity measured), collisions with  //
// the production routine, then (he2_conversion = on) the He+ -> He2+  //
// conversion with P = 1 - exp(-k_conv N^2 dt). Output:                //
// swarm_ion_results.txt (blocks: counts, drift, energy, collision     //
// frequency per species; summary with the exact constant-nu drift)    //
//---------------------------------------------------------------------//

void run_ion_swarm(void){
    const double E_FIELD = SWARM_EN_TD * 1.0e-21 * GAS_DENSITY;   // [V/m], along +x
    const size_t NS = gas.ions.size();
    const long long PER_BLOCK = SWARM_MEASURE_STEPS / SWARM_BLOCKS;
    const long long N_STEPS   = SWARM_RELAX_STEPS + SWARM_MEASURE_STEPS;
    const bool null_coll = (COLL_SCHEME == CollScheme::NULL_COLLISION);
    const double N_LOSCHMIDT = 2.6867811e25;              // standard density (273.15 K, 101325 Pa) [m^-3]
    size_t j0 = NS;
    for (size_t j=0; j<NS; ++j) if (gas.ions[j].name == SWARM_IONS) j0 = j;
    if (j0 == NS) fatal("swarm_ions: no ion species '" + SWARM_IONS + "'");
    {
        IonSpecies &s = gas.ions[j0];
        s.N = static_cast<size_t>(SWARM_N_E);
        s.x.assign(s.N, 0.0);  s.vx.resize(s.N);  s.vy.resize(s.N);  s.vz.resize(s.N);
        normal_distribution<> RI(0.0, sqrt(K_BOLTZMANN * TEMPERATURE / s.mass));      // thermal start
        for (size_t k=0; k<s.N; ++k) { s.vx[k] = RI(MTgen);  s.vy[k] = RI(MTgen);  s.vz[k] = RI(MTgen); }
    }
    cout<<">> eduPIC: ion swarm: "<<SWARM_IONS<<", E/N = "<<SWARM_EN_TD<<" Td, E = "<<E_FIELD<<" V/m, dt = "<<DT_E
        <<" s"<<(HE2_CONV ? ", He+ -> He2+ P = " + to_string(P_CONV) + " per step" : string(""))<<endl;

    const int NT = max_threads();
    vector<ThreadCounts> tc(NT);
    const size_t M = 3;                                   // per chunk: sum vx (centred), sum energy [eV], collisions
    struct Blk { vector<double> n, w, en, nc; vector<size_t> n_end; double t_end = 0; };
    vector<Blk> blocks;
    Blk acc;
    vector<char> flag;
    unsigned long long n_conv_total = 0;
    for (long long step=0; step<N_STEPS; ++step){
        const bool measure = (step >= SWARM_RELAX_STEPS);
        STEP_ID = static_cast<uint64_t>(step);
        if (measure && (step - SWARM_RELAX_STEPS) % PER_BLOCK == 0) {
            acc = Blk();  acc.n.assign(NS, 0.0);  acc.w.assign(NS, 0.0);  acc.en.assign(NS, 0.0);  acc.nc.assign(NS, 0.0);
        }
        for (size_t j=0; j<NS; ++j){
            IonSpecies &s = gas.ions[j];
            if (s.N == 0) continue;
            const double DV = E_CHARGE * E_FIELD / s.mass * DT_E;
            const size_t nch = n_chunks(s.N);
            static vector<double> part;
            part.assign(nch * M, 0.0);
            #pragma omp parallel for schedule(static)
            for (size_t c=0; c<nch; ++c){
                ThreadCounts &t = tc[thread_id()];
                double *a = &part[c * M];
                const size_t k1 = min(s.N, (c + 1) * CHUNK);
                for (size_t k=c*CHUNK; k<k1; ++k){
                    const double v0 = s.vx[k];
                    s.vx[k] = v0 + DV;
                    const double vc = v0 + 0.5 * DV;
                    a[0] += vc;
                    a[1] += 0.5 * s.mass * (vc * vc + s.vy[k] * s.vy[k] + s.vz[k] * s.vz[k]) / EV_TO_J;
                    const Ullong before = t.ncoll;
                    collide_one_ion_philox(s, j, k, null_coll, t);
                    a[2] += static_cast<double>(t.ncoll - before);
                }
            }
            for (const auto &t : tc) if (t.err) fatal(s.name + " at " + to_string(t.err_energy) + " eV (CM) has nu > nu_max");
            if (measure) {
                double tot[M];
                sum_chunks(part, nch, M, tot);
                acc.n[j] += static_cast<double>(s.N);  acc.w[j] += tot[0];  acc.en[j] += tot[1];  acc.nc[j] += tot[2];
            }
        }
        if (HE2_CONV && gas.ions[0].N > 0) {              // He+ -> He2+ (decisions in parallel, compaction serial)
            IonSpecies &s1 = gas.ions[0], &s2 = gas.ions[1];
            flag.assign(s1.N, 0);
            #pragma omp parallel for schedule(static)
            for (size_t k=0; k<s1.N; ++k){
                PhiloxRng rng(k, STEP_ID, PH_ION_CONV);
                flag[k] = (rng.u01() < P_CONV) ? 1 : 0;
            }
            size_t keep = 0;
            for (size_t k=0; k<s1.N; ++k){
                if (flag[k]) {
                    s2.x.push_back(s1.x[k]);  s2.vx.push_back(s1.vx[k]);  s2.vy.push_back(s1.vy[k]);  s2.vz.push_back(s1.vz[k]);
                    s2.N++;  n_conv_total++;
                } else {
                    s1.x[keep] = s1.x[k];  s1.vx[keep] = s1.vx[k];  s1.vy[keep] = s1.vy[k];  s1.vz[keep] = s1.vz[k];  keep++;
                }
            }
            s1.N = keep;
            s1.x.resize(keep);  s1.vx.resize(keep);  s1.vy.resize(keep);  s1.vz.resize(keep);
        }
        if (measure && (step - SWARM_RELAX_STEPS + 1) % PER_BLOCK == 0) {
            for (const auto &s : gas.ions) acc.n_end.push_back(s.N);
            acc.t_end = static_cast<double>(step + 1) * DT_E;
            blocks.push_back(acc);
        }
        if ((step + 1) % max(1LL, N_STEPS / 20) == 0) {
            cout<<" step = "<<setw(12)<<step+1<<" / "<<N_STEPS<<(measure ? " (measuring)" : " (relaxing)");
            for (const auto &s : gas.ions) cout<<"  #"<<s.name<<" = "<<s.N;
            cout<<endl;
        }
    }

    ofstream f("swarm_ion_results.txt");
    f<<setprecision(8);
    f<<"# eduPIC ion swarm (stage C tests, 2026-10-31). Gas "<<gas.name<<", N = "<<GAS_DENSITY<<" m^-3, E/N = "<<SWARM_EN_TD
     <<" Td, E = "<<E_FIELD<<" V/m (+x), dt = "<<DT_E<<" s, start: "<<SWARM_N_E<<" "<<SWARM_IONS<<" (thermal, "<<TEMPERATURE<<" K)"<<endl;
    f<<"# relax steps "<<SWARM_RELAX_STEPS<<", measure steps "<<SWARM_MEASURE_STEPS<<", blocks "<<SWARM_BLOCKS<<endl;
    for (const auto &s : gas.ions)
        f<<"# species "<<s.name<<": mass "<<s.mass<<" kg, mu "<<s.mu<<" kg, "
         <<(s.nu_const > 0 ? "Langevin nu = " + to_string(s.nu_const) + " 1/s" : string("cross-section table"))<<endl;
    if (HE2_CONV) f<<"# He+ -> He2+: k_conv = "<<K_CONV<<" m^6/s, P = "<<P_CONV<<" per step; conversions "<<n_conv_total<<endl;
    f<<"# block t_end[s]";
    for (const auto &s : gas.ions) f<<"  N_end("<<s.name<<") w[m/s] mean_energy[eV] nu_coll[1/s]";
    f<<endl;
    for (size_t b=0; b<blocks.size(); ++b){
        const Blk &B = blocks[b];
        f<<b<<" "<<B.t_end;
        for (size_t j=0; j<NS; ++j){
            const double n = B.n[j];
            f<<"  "<<B.n_end[j]<<" "<<(n > 0 ? B.w[j] / n : 0.0)<<" "<<(n > 0 ? B.en[j] / n : 0.0)<<" "
             <<(n > 0 ? B.nc[j] / (n * DT_E) : 0.0);
        }
        f<<endl;
    }
    f<<"# summary over blocks with particles (mean +- standard error):"<<endl;
    for (size_t j=0; j<NS; ++j){
        const IonSpecies &s = gas.ions[j];
        vector<double> w, nu, en;
        for (const auto &B : blocks) if (B.n[j] > 0) { w.push_back(B.w[j] / B.n[j]);  nu.push_back(B.nc[j] / (B.n[j] * DT_E));
                                                         en.push_back(B.en[j] / B.n[j]); }
        if (w.size() < 2) { f<<"# "<<s.name<<": fewer than 2 blocks with particles"<<endl;  continue; }
        auto ms = [](const vector<double> &v, double &m, double &e){
            m = 0;  for (double x : v) m += x;  m /= v.size();
            double q = 0;  for (double x : v) q += (x - m) * (x - m);
            e = sqrt(q / (v.size() - 1) / v.size());
        };
        double wm, we, num, nue, em, ee;
        ms(w, wm, we);  ms(nu, num, nue);  ms(en, em, ee);
        const double K0 = wm / E_FIELD * GAS_DENSITY / N_LOSCHMIDT * 1.0e4;   // reduced mobility [cm^2/(V s)]
        f<<"# "<<s.name<<": w = "<<wm<<" +- "<<we<<" m/s, mean energy = "<<em<<" +- "<<ee<<" eV, nu_coll = "<<num<<" +- "<<nue
         <<" 1/s, K0 = "<<K0<<" cm^2/(V s) ("<<w.size()<<" blocks)"<<endl;
        if (s.nu_const > 0) {
            const double w_ex = E_CHARGE * E_FIELD / (s.mu * s.nu_const);    // exact for constant nu, isotropic CM
            f<<"# "<<s.name<<": exact constant-nu drift eE/(mu nu) = "<<w_ex<<" m/s, ratio w/w_exact - 1 = "<<wm / w_ex - 1.0
             <<" +- "<<we / w_ex<<"; nu_coll/nu - 1 = "<<num / s.nu_const - 1.0<<" +- "<<nue / s.nu_const
             <<"; K0 exact = "<<w_ex / E_FIELD * GAS_DENSITY / N_LOSCHMIDT * 1.0e4<<" cm^2/(V s)"<<endl;
        }
    }
    f.close();
    cout<<">> eduPIC: swarm_ion_results.txt written"<<endl;
}


void log_input(uint32_t seed_used){
    ofstream f("input_history.txt", ios_base::app);
    time_t now = time(nullptr);
    char buf[64];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", localtime(&now));
    if (SWARM_MODE)
        f<<"# "<<buf<<": ./eduPIC swarm, random seed "<<seed_used<<(SEED_GIVEN ? " (seed key)" : " (random_device)")<<endl;
    else
        f<<"# "<<buf<<": ./eduPIC "<<arg1<<(measurement_mode ? " m" : "")<<", starting after cycle "<<cycles_done
         <<", random seed "<<seed_used<<(SEED_GIVEN ? " (seed key + cycles done)" : " (random_device)")<<endl;
    for (const auto &k : input_order) f<<k<<" = "<<input_keys[k]<<endl;
    f.close();
}

//------------------------------------------------------------------------------------------//
// main                                                                                     //
// reads input.txt from the working directory                                               //
// command line arguments:                                                                  //
// [1]: number of cycles (0 for init), or 'cs' to write cross_sections.dat and stop,        //
//      or 'swarm' for a swarm run (requires mode = swarm in input.txt)                     //
// [2]: "m" turns on data collection and saving                                             //
//------------------------------------------------------------------------------------------//

int main (int argc, char *argv[]){
    cout<<">> eduPIC: starting..."<<endl;
    cout<<">> eduPIC: **************************************************************************"<<endl;
    cout<<">> eduPIC: Copyright (C) 2021 Z. Donko et al."<<endl;
    cout<<">> eduPIC: Modified version (see the header of the source file)"<<endl;
    cout<<">> eduPIC: This program comes with ABSOLUTELY NO WARRANTY"<<endl;
    cout<<">> eduPIC: This is free software, you are welcome to use, modify and redistribute it"<<endl;
    cout<<">> eduPIC: according to the GNU General Public License, https://www.gnu.org/licenses/"<<endl;
    cout<<">> eduPIC: **************************************************************************"<<endl;

    bool cs_only = false;
    bool swarm   = false;
    if (argc == 1) {
        cout<<">> eduPIC: error = need starting_cycle argument"<<endl;
        return 1;
    } else {
        vector<string> argList(argv+1,argv+argc);
        if (argList[0] == "cs") {
            cs_only = true;
        } else if (argList[0] == "metatest") {          // stage E solver self-tests, no input file
            return run_meta_tests();
        } else if (argList[0] == "recombtest") {        // tests R1 (rate coefficient) and R2 (decay), no input file
            if (argList.size() > 1 && argList[1] == "decay") return run_recomb_decay_test();
            return run_recomb_test();
        } else if (argList[0] == "metamarch") {         // test T3 (advection): frozen-source march, no input file
            if (argList.size() != 3) { cerr<<"usage: eduPIC metamarch IN OUT"<<endl;  return 1; }
            return run_meta_march(argList[1], argList[2]);
        } else if (argList[0] == "swarm") {
            swarm = true;
            if (argc > 2) fatal("'./eduPIC swarm' takes no further arguments");
        } else {
            try { arg1 = stoi(argList[0]); } catch (...) { fatal("first argument must be a number of cycles or 'cs'"); }
            if (arg1 < 0) fatal("number of cycles must be >= 0");
        }
        if (argc > 2) {
            if (argList[1]=="m"){
                measurement_mode = true;                            // measurements will be done
            } else {
                measurement_mode = false;
            }
        }
    }

    read_input();
    if (swarm && !SWARM_MODE) fatal("'./eduPIC swarm' requires mode = swarm in input.txt");
    if (!swarm && !cs_only && SWARM_MODE) fatal("input.txt has mode = swarm: run './eduPIC swarm'");
    cout<<">> eduPIC: gas = "<<gas.name<<", ion species:";
    for (const auto &s : gas.ions) cout<<" "<<s.name;
    cout<<endl;

    calc_total_cross_sections();
    if (cs_only) { test_cross_sections(); cout<<">> eduPIC: cross_sections.dat written"<<endl; return 0; }
    if (COLL_SCHEME == CollScheme::NULL_COLLISION) set_null_collision_bounds();
    else if (COLL_SCHEME == CollScheme::PER_PARTICLE_SCREENED) {
        set_null_collision_bounds();                       // electron bound used for screening; ions stay per particle
        cout<<">> eduPIC: collision scheme: per particle, electrons screened with the bound above (ions per particle)"<<endl;
    }
    else cout<<">> eduPIC: collision scheme: per particle"<<endl;
    if (THERMAL_E) cout<<">> eduPIC: electron collisions with thermal targets (Maxwellian at "<<TEMPERATURE<<" K)"<<endl;
    if (USE_PHILOX) {
        tl_eepf.assign(static_cast<size_t>(max_threads()) * N_EEPF, 0.0);
        tl_center_count.assign(max_threads(), 0);
        cout<<">> eduPIC: rng = philox, "<<max_threads()<<" OpenMP thread(s), chunks of "<<CHUNK<<" particles"<<endl;
    } else if (max_threads() > 1) cout<<">> eduPIC: rng = mt19937: serial (threads are used only with rng = philox)"<<endl;
    if (STAGE_D) {
        cout<<">> eduPIC: grid electrodes: transparency pow / gnd = "<<TAU_POW<<" / "<<TAU_GND<<", e_reflection = "<<E_REFLECTION;
        for (const auto &s : gas.ions) cout<<", see_gamma."<<s.name<<" = "<<s.see_gamma;
        if (SEE_ON) cout<<", see_energy = "<<SEE_ENERGY<<" eV";
        cout<<endl;
    }
    if (DRIVE_CURRENT) {
        cout<<">> eduPIC: drive: current source, J0 = "<<J0_AMP<<" A/m^2";
        if (DC_CHOKE > 0) cout<<", DC choke = "<<DC_CHOKE<<" H m^2"; else cout<<", no DC path";
        if (POWER_CONTROL) cout<<", power control: target "<<P_TARGET<<" W/m^2, gain "<<P_GAIN<<", max step "<<P_MAX_STEP
                               <<", every "<<P_UPDATE_CYCLES<<" cycle(s)";
        cout<<endl;
    }
    if (DRIVE_LOG) cout<<">> eduPIC: drive diagnostics on (drive_log.dat, drive_state.dat)"<<endl;

    if (swarm) {                                          // single run, no restart file
        uint32_t seed_used = SEED_GIVEN ? SEED : rd();
        MTgen.seed(seed_used);
        RMB = normal_distribution<>(0.0, sqrt(K_BOLTZMANN * TEMPERATURE / gas.mass));   // new ions (discarded), thermal targets
        RMB_SIGMA = RMB.stddev();
        PHILOX_KEY[0] = seed_used;  PHILOX_KEY[1] = PHILOX_KEY1;
        log_input(seed_used);
        cout<<">> eduPIC: random seed = "<<seed_used<<endl;
        if (SWARM_IONS.empty()) run_swarm();  else run_ion_swarm();
        return 0;
    }

    if (measurement_mode) {
        cout<<">> eduPIC: measurement mode: on"<<endl;
    } else {
        cout<<">> eduPIC: measurement mode: off"<<endl;
    }

    if (arg1 == 0) {
        ifstream file("picdata.bin",std::ios::binary);
        if (file.good()) { file.close();
            cout<<">> eduPIC: Warning: Data from previous calculation are detected."<<endl;
            cout<<"           To start a new simulation from the beginning, please delete all output files before running ./eduPIC 0"<<endl;
            cout<<"           To continue the existing calculation, please specify the number of cycles to run, e.g. ./eduPIC 100"<<endl;
            exit(0);
        }
        cycles_done = 0;
    } else {
        load_particle_data();                             // read previous configuration from file
        if (DRIVE_LOG) load_drive_state();
        if (META_ON) meta_load_state();
    }

    // seed the random number generator and set up the gas atom velocity distribution

    uint32_t seed_used = SEED_GIVEN ? static_cast<uint32_t>(SEED + static_cast<uint32_t>(cycles_done)) : rd();
    MTgen.seed(seed_used);                                // also philox: initial particles (init) from MTgen
    RMB = normal_distribution<>(0.0, sqrt(K_BOLTZMANN * TEMPERATURE / gas.mass));
    RMB_SIGMA = RMB.stddev();
    PHILOX_KEY[0] = SEED_GIVEN ? SEED : seed_used;  PHILOX_KEY[1] = PHILOX_KEY1;   // seed itself: see the rng comment
    log_input(seed_used);
    cout<<">> eduPIC: random seed = "<<seed_used<<endl;

    datafile.open("conv.dat",ios_base::app);

    if (arg1 == 0) {
        no_of_cycles = 1;
        cycle = 1;                                        // init cycle
        init(N_INIT);                                     // seed initial electrons & ions
        cout<<">> eduPIC: running initializing cycle"<<endl;
        Time = 0;
        do_one_cycle();
        cycles_done = 1;
    } else {
        no_of_cycles = arg1;                              // run number of cycles specified in command line
        cout<<">> eduPIC: running "<<no_of_cycles<<" cycle(s)"<<endl;
        for (cycle=cycles_done+1;cycle<=cycles_done+no_of_cycles;cycle++) {do_one_cycle();}
        cycles_done += no_of_cycles;
    }
    datafile.close();
    save_particle_data();
    if (DRIVE_LOG) save_drive_state();
    if (META_ON) { meta_save_state();  meta_save_profile(); }
    if (measurement_mode) {
        check_and_save_info();
    }
    cout<<">> eduPIC: simulation of "<<no_of_cycles<<" cycle(s) is completed."<<endl;
}
