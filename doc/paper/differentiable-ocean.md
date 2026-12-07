# Differentiable ocean modeling across response timescales: scientific questions and numerical requirements

## 1. Introduction

Ocean circulation connects local exchanges of heat, freshwater, and momentum to changes in heat storage, transport, and climate over decades or longer. A surface heat-flux perturbation changes temperature immediately, modifies seasonal stratification, and can influence circulation as the interior adjusts. Uncertain mixing and basin geometry affect these pathways as well. Understanding them requires methods that connect uncertain inputs to observable consequences, distinguish competing physical explanations, and identify measurements that would improve prediction.

Derivatives provide a common language for these tasks. Tangent calculations describe how selected perturbations affect model outputs, while adjoints make scalar-objective gradients accessible across large control spaces. Ocean modeling has a long history of using these methods. Automatically generated MITgcm adjoints enabled large sensitivity and inverse calculations ([Heimbach et al., 2005][heimbach2005]), and ECCO integrated observations, forcing controls, and uncertain mixing into global state estimation ([Forget et al., 2015][forget2015]). More recent differentiable Veros and Oceananigans studies extend the software approaches available for combining ocean dynamics with differentiation and optimization ([Meunier et al., 2025][meunier2025]; [Moses et al., 2026][moses2026]). These developments motivate a broader assessment of the scientific questions that differentiable ocean models can address and the methods each question requires.

The response being differentiated is central to that assessment. An immediate tendency, a finite trajectory, an adjusted equilibrium, a repeating seasonal cycle, and an invariant climate statistic are different mathematical objects. They differ in what is held fixed, how the initial state adjusts, and whether the target concerns a particular evolution or a distribution of states. Extending an integration does not ensure that its derivative approaches the response of climate statistics. Even bounded shadowing calculations can omit part of the invariant response ([Ni, 2021][ni2021]). The relevant distinction therefore concerns the response definition as well as its timescale.

The scientific task imposes further requirements. Initial-state and forcing errors can compensate in an inverse problem. A calibrated mixing coefficient can absorb discretization error, and a closure that fits tendencies can produce an inaccurate circulation when embedded in the model. Observation value depends on uncertainty, redundancy, and the prediction being constrained. Geometry changes affect both physical transport and its numerical representation. Useful inference requires explicit controls, conservation constraints, error assumptions, and independent evaluation of the resulting predictions.

We organize this landscape into a matrix of 35 cases crossing seven scientific tasks with five response regimes. The tasks are sensitivity and mechanism analysis, state and forcing estimation, physical-parameter calibration, optimal perturbations, learning parameterizations, identifiability and observation design, and geometry and discretization design. The regimes are local, finite-trajectory, stable-equilibrium, adjusted-seasonal, and climate-statistical responses. For each cell, we connect established work to a concrete prospective question and identify difficulties arising from its physical and mathematical formulation. The examples range from distinguishing heat-flux and initial-temperature errors to testing learned mixing across seasons and evaluating transport through a modified passage.

Across these cases, recurring computational challenges determine which experiments are practical. Checkpointing addresses trajectory storage, implicit differentiation connects adjusted states to controls, and matrix-free uncertainty methods support inference and observing-system design. Other requirements remain less mature in their application to complex oceans. Full chaotic response must account for changes in the invariant measure, transferable closures need validation across resolutions and climates, and geometry optimization must accommodate changes in connectivity. We distinguish available mathematical methods, demonstrated ocean capabilities, and gaps in applicability or validation.

Three cross-cutting questions illustrate why these capabilities must work together. Can observations distinguish coupled models with opposite Atlantic overturning recovery outcomes? Can one learned ocean closure retain its skill across grids and warmer climates? Can uncertainty in ocean mixing be traced through heat-uptake patterns to atmospheric feedbacks and global warming? These questions combine observational constraints, nonlinear response, uncertain physics, and coupled dynamics. They provide longer-term research targets for the methods surveyed here.

The paper connects this research agenda to an evaluation protocol that separates response and derivative verification, solver convergence, and scientific outcome. Section 2 defines the response problems and matrix. Section 3 develops the 35 cases and the coupled questions. Section 4 surveys shared methods and their maturity, and section 5 proposes the protocol. Together, these elements provide a framework for judging what a differentiable ocean experiment can establish and what further capabilities its scientific question demands.

## 2. Problem framing

### 2.1. Controls, observations, and scientific objectives

Write the discretized model as

\[
x_{n+1}=F_{\theta,g}(x_n,\phi_n),
\qquad
y_n=H_g(x_n,\theta,\phi_n).
\]

Here, \(x_n\) contains the prognostic fields and the histories needed by the timestepping scheme. The prescribed forcing phase is \(\phi_n\), physical and forcing controls are collected in \(\theta\), and \(g\) describes geometry and grid coordinates. The observation operator \(H_g\) may contain profiles, inventories, or section transports. Both the dynamics and the observations can depend on geometry. An initial-condition control specifies \(x_0\) separately. All derivatives refer to the implemented numerical map within its declared domain of admissible controls.

Our illustrative global configuration uses approximately 4° horizontal resolution. Diagnostics include North Atlantic and Southern Ocean temperature and salinity profiles, North Atlantic heat content above 1000 m, advective heat transport at 26°N, Drake Passage transport, and Atlantic depth-coordinate overturning across 1000 m at 26°N. Heat and overturning transports include the supported Gent–McWilliams bolus contribution. These definitions matter because different transport operators need not have the same sensitivity. The depth-coordinate overturning diagnostic is a specified model observable rather than a complete description of AMOC structure.

Controls include initial temperature and salinity corrections, spatial patterns of heat, salinity, and wind forcing, positive mixing coefficients, a trainable tracer-flux law, bathymetric depth redistributions, vertical-level placement, and a continuously parameterized channel opening. The controls use dimensionless coordinates with specified physical scales, including 1 K for initial temperature, 0.1 g kg\(^{-1}\) for initial salinity, 20 W m\(^{-2}\) for heat flux, and 0.02 N m\(^{-2}\) for wind stress. These choices define the meaning of a control norm. A minimum-cost perturbation is meaningful only relative to such scales and to the spatial and temporal patterns allowed.

Admissibility is part of the problem. Initial tracer corrections preserve wet-volume inventories at each level. Heat and salinity forcing redistributions have zero area integral over the specified active surface, with applied budgets checked as that surface changes. Mixing coefficients use positive coordinates. Geometry changes require a stated inventory convention and conservative remapping. A salinity-flux control in this ocean configuration represents a prescribed buoyancy perturbation. Its interpretation as an actual freshwater intervention would require additional physical assumptions.

For a response operator \(\mathcal R_r\), an inverse or calibration problem can be written as

\[
\min_{c\in\mathcal A}
\frac12\left\|\mathcal R_r(c)-d\right\|_{\Gamma^{-1}}^2
+\mathcal P(c),
\]

where \(c\) collects the controls appropriate to the task, \(\mathcal A\) is their admissible set, \(d\) is the target data, \(\Gamma\) specifies the assumed error covariance, and \(\mathcal P\) encodes a stated penalty or prior. The initial experiments use synthetic targets to separate numerical recovery from model discrepancy. Such targets do not establish real-world parameter recovery. Higher-resolution Veros references provide an independent calculation for a numerical experiment, but share model assumptions with the coarse simulation and are not observational truth.

### 2.2. Five different response problems

**Local response.** The operator observes one timestep from a prepared state at specified forcing phases. Its derivative holds preparation fixed. It can expose direct forcing pathways and closure tendencies cheaply, but cannot include feedbacks that require subsequent timesteps. If a control enters after the relevant diagnostic is formed, that control has zero influence on that diagnostic in this response problem.

**Finite trajectory.** The operator observes a prescribed integration from \(x_0\), possibly at several times. Its tangent obeys

\[
\delta x_{n+1}=A_n\delta x_n+B_n\delta\theta,
\qquad
A_n=\partial_xF_{\theta,g},
\quad B_n=\partial_\theta F_{\theta,g},
\]

with geometry derivatives added when needed. Products of the \(A_n\) describe transport, adjustment, and amplification. The specified experiments range from days to a year, with an exactly ten-year window for the overturning-target problem. Checkpointing can reduce stored trajectory information at a recomputation cost, as in established ocean adjoints ([Heimbach et al., 2005][heimbach2005]). It does not remove amplification, nonsmoothness, solver error, or roundoff sensitivity.

**Stable equilibrium.** For a steady-forcing map \(P_{\theta,g}\), an adjusted state satisfies

\[
x^*=P_{\theta,g}(x^*),
\qquad
(I-P_x)\,\delta x^*=P_\theta\,\delta\theta.
\]

This derivative follows a selected solution branch. The map must include relevant prognostic histories, while conserved inventories and pressure gauges are constrained consistently. A small state residual alone does not establish a reliable sensitivity. Weakly damped modes and nonnormality can make \(I-P_x\) ill-conditioned even on an attracting branch. In the illustrative equilibrium experiment, forcing is held at a fixed annual phase, which defines a particular steady-forcing problem rather than an annual-mean climate.

**Adjusted seasonal cycle.** Replace \(P\) with the complete annual map and solve for a phase-consistent starting state. The experiment uses a 360-day year and twelve observation phases. Derivatives include the change in that starting state and its propagation around the cycle. Periodic forcing can also produce irregular or multiyear responses, so an attracting annual cycle must be demonstrated. Comparing phase-specific observations distinguishes a changed seasonal amplitude or timing from a changed annual mean.

**Climate statistics.** For a specified stationary regime with invariant measure \(\mu_c\), the target is

\[
\mathcal R_{\mathrm{stat}}(c)=
\int \Psi(x,c)\,\mathrm d\mu_c(x).
\]

For seasonal forcing, the measure includes forcing phase and its stated sampling weights. Our observables include means, variances, and sigmoid-smoothed exceedance frequencies with thresholds frozen from the baseline climate. They characterize a smooth event proxy at that threshold and width. A changing seasonal cycle alone can produce variance and exceedances, even without chaotic variability.

When a statistical derivative exists, changing the control affects both the observable and the measure. Differentiating a single long trajectory need not converge to that derivative. Shadowing methods provide alternatives to exponentially growing trajectory tangents, with nonintrusive tangent and adjoint formulations that can reuse existing derivative products ([Ni and Wang, 2017][ni2017]; [Ni and Talnikar, 2019][ni2019]). However, a bounded shadowing response can omit an unstable contribution to the full invariant response ([Ni, 2021][ni2021]). Validating solver convergence or tangent–adjoint consistency therefore cannot substitute for validating the statistical estimand. Independent forward ensembles, perturbation-scale comparisons, autocorrelation-aware uncertainty, and adjustment and sampling studies are required. If several attractors coexist, the experiment must specify whether it follows one attractor or changes a distribution over them.

### 2.3. A matrix of 35 cases

Table 1 crosses the scientific operation with the response being studied. Numbers identify the case discussions below. The ordering also corresponds to the executable [case registry](../../benchmarks/ad_demos/matrix.py). Each cell may contain several linked experiments, such as fitting a parameter and testing its withheld transport response. Nine additional focused or infrastructure experiments support the implementation and are outside this 35-case count.

| Scientific task | Local | Finite trajectory | Stable equilibrium | Adjusted seasonal cycle | Climate statistics |
| --- | --- | --- | --- | --- | --- |
| Sensitivity and mechanisms | 1 | 2 | 3 | 4 | 5 |
| State and forcing estimation | 6 | 7 | 8 | 9 | 10 |
| Physical-parameter calibration | 11 | 12 | 13 | 14 | 15 |
| Optimal perturbations | 16 | 17 | 18 | 19 | 20 |
| Learning parameterizations | 21 | 22 | 23 | 24 | 25 |
| Identifiability and observation design | 26 | 27 | 28 | 29 | 30 |
| Geometry and discretization | 31 | 32 | 33 | 34 | 35 |

The cross-product is useful because shared software does not imply shared scientific evidence. For example, closure weights can enter all five response operators, but passing a tendency-fit test answers only part of the closure question. Conversely, a failure in one response regime can be structurally informative without invalidating the same task in another regime. The research questions below concern the stated controls, observations, and configurations. They are not claims that the broader questions have never been studied.

## 3. Scientific questions across the 35 cases

Each case distinguishes a question already addressed in a stated model or observational setting from one proposed stretch question for a next-generation differentiable ocean. “Addressed” does not mean settled for the real ocean. The cited studies establish particular results under particular assumptions. The stretch questions are proposed experiments, not claims of priority or completed implementations.

To make the examples concrete, the Labrador Sea patch below means the wet ocean within 55–65°N, 45–60°W. The Southern Ocean wind band is 45–60°S. Unless stated otherwise, overturning means the Atlantic depth-coordinate transport across 1000 m at 26°N, and northern heat content covers 0–1000 m within 45–65°N in the Atlantic. Season-specific warm events use that season's baseline mean and standard deviation, with the smooth indicator defined in section 2.2. Flux redistributions are compensated outside the target region so that their global area integrals vanish. Numerical amplitudes, tolerances, and observation budgets in the stretch questions are proposed experimental choices. Some require richer controls, observations, or resolution than the current acceptance cases provide.

### 3.1. Sensitivity and mechanism analysis

#### 1. Local sensitivity

**What it is.** Differentiate an immediate tracer, buoyancy, or momentum response while holding the incoming ocean state fixed. This separates the direct action of a forcing from subsequent adjustment.

**Prior art and questions already addressed.** How do surface cooling, wind input, and entrainment enter upper-ocean evolution? The K-profile parameterization of [Large et al. (1994)][large1994] makes these pathways explicit. [Marotzke et al. (1999)][marotzke1999] demonstrated how ocean adjoints connect inputs to heat-transport diagnostics. These establish physical and computational foundations, rather than a universal instantaneous circulation response.

**Stretch question.** For a January Labrador Sea state, what salinity-flux perturbation cancels the immediate surface-density tendency caused by an additional 20 W m\(^{-2}\) of cooling, and does that compensation also cancel the one-step change in stratification across the mixed-layer base?

**Practical difficulties from first principles.** Local density compensation constrains a combination of temperature and salinity through the equation of state. It does not constrain their separate vertical profiles or mixing tendencies. Convective onset depends on vertical density differences, while diagnosed transport also depends on pressure and update timing. The derivative must therefore identify the state, depth, and instant to which “compensated” refers.

#### 2. Trajectory sensitivity

**What it is.** Follow the influence of a prescribed perturbation through a finite integration, resolving the arrival time and physical pathway of its effect.

**Prior art and questions already addressed.** Can a remote circulation perturbation be communicated rapidly by waves rather than by parcel transport? [Johnson and Marshall (2002)][johnson2002] explained distinct boundary-wave and interior-adjustment timescales in a reduced-gravity Atlantic. [Häfner et al. (2018)][hafner2018] investigated the North Atlantic wave response to Southern Ocean wind perturbations in Veros. The unresolved issue in a new configuration is the relative contribution to a specified heat or transport response.

**Stretch question.** After a 30-day, 0.02 N m\(^{-2}\) eastward wind-stress pulse over 45–60°S, how much of the northern heat-content anomaly at days 30, 90, and 360 comes from changed Atlantic heat-transport convergence, and when does the initial coastal-wave signal become a sustained advective response?

**Practical difficulties from first principles.** Pressure signals travel at wave speeds while heat inventories change through flux convergence. Those timescales need not coincide. Products of time-dependent tangent operators can amplify small errors, and a large endpoint gradient does not distinguish pathways. A causal account requires a consistent perturbed heat budget and finite-amplitude verification of the proposed decomposition.

#### 3. Equilibrium sensitivity

**What it is.** Differentiate a selected steady circulation branch, including complete adjustment of its hydrography and transport.

**Prior art and questions already addressed.** How do mixing, Southern Ocean winds, and northern sinking jointly set the pycnocline? [Gnanadesikan (1999)][gnanadesikan1999] provided a predictive balance model. [Abernathey et al. (2011)][abernathey2011] showed in an eddy-resolving channel that wind sensitivity also depends on the surface buoyancy boundary condition. [Dijkstra and Weijer (2005)][dijkstra2005] explicitly computed multiple global steady branches. These results make the branch, eddy response, and boundary conditions essential to an adjusted sensitivity.

**Stretch question.** If 10 W m\(^{-2}\) of steady heat input is moved from the tropical Atlantic into the Labrador Sea patch, what is the derivative of adjusted overturning on the vigorous branch, and how does it change as that branch approaches its freshwater-forcing fold?

**Practical difficulties from first principles.** The response contains \((I-P_x)^{-1}\). An eigenvalue approaching one can amplify a small forcing change into a large state change, and the branch derivative can cease to exist at a fold. Conserved salt inventory introduces additional constraints. Neither a long spin-up nor a small residual alone resolves branch selection or guarantees a well-conditioned derivative.

#### 4. Seasonal sensitivity

**What it is.** Differentiate observations around an adjusted annual cycle, including the change in its starting state.

**Prior art and questions already addressed.** Can rapid wind-driven transport variations dominate seasonal heat transport without representing an equivalent change in its mean? [Jayne and Marotzke (2001)][jayne2001] analyzed this distinction. [Large et al. (1994)][large1994] supplies a physical account of the changing upper-ocean mixing conditions through which seasonal forcing acts. Together they motivate separating forcing phase, storage, and circulation adjustment.

**Stretch question.** With annual-mean Southern Ocean wind stress unchanged, does delaying its annual harmonic by 30 days increase or decrease the following August's northern heat content after the full seasonal cycle readjusts?

**Practical difficulties from first principles.** The response combines a shift in forcing phase with a change in the phase-zero ocean state. Mixed-layer depth changes the heat capacity exposed to forcing, while entrainment carries memory between seasons. A phase error can masquerade as an amplitude change. The annual map must possess the attracting cycle being differentiated, and observations must use the same calendar phase.

#### 5. Statistical sensitivity

**What it is.** Differentiate a stationary distribution's observables, including changes in the probability of an unusual ocean state.

**Prior art and questions already addressed.** Does a longer ordinary adjoint necessarily improve climate sensitivity? [Lea et al. (2000)][lea2000] showed the contrary in the Lorenz system. NILSS and NILSAS provide bounded shadowing constructions ([Ni and Wang, 2017][ni2017]; [Ni and Talnikar, 2019][ni2019]), while [Ni (2021)][ni2021] identifies a potentially missing unstable contribution. These answer methodological questions under stated dynamical assumptions, not the validity of a global ocean estimator.

**Stretch question.** Under a sustained 10% strengthening of Southern Ocean winds, what is the derivative of the stationary probability that August northern heat content exceeds its fixed baseline mean by two baseline standard deviations, including both mean shifts and changes in intrinsic variability?

**Practical difficulties from first principles.** Changing a parameter changes which states are sampled and how often. A trajectory derivative captures neither effect automatically in the long-time limit. Correlated samples reduce information, tail events make finite-difference signals expensive to resolve, and attractor crises may destroy differentiability. Conditioning on August separates interannual variability from the deterministic annual cycle.

### 3.2. State and forcing estimation

#### 6. Local estimation

**What it is.** Infer initial tracer and surface-forcing corrections from observations over one numerical update.

**Prior art and questions already addressed.** Can a differentiable ocean recover a deliberately perturbed initial temperature field from synthetic downstream observations? [Meunier et al. (2025)][meunier2025] demonstrated this in Veros. [Stammer et al. (2004)][stammer2004] jointly adjusted initial temperature and salinity and air–sea fluxes over a decade. These show recovery in specified inverse problems, rather than uniqueness from one-step data.

**Stretch question.** Given only the next-step Labrador Sea surface temperature and a temperature profile to 1000 m, can an inverse calculation distinguish a 0.1 K initial warm error in the upper 100 m from a 20 W m\(^{-2}\) heat-flux bias when mixed-layer depth is also uncertain?

**Practical difficulties from first principles.** In a slab limit, the observed increment contains \(\delta T_0+\delta Q\,\Delta t/(\rho_0c_ph)\). Different combinations of initial temperature, flux, and depth therefore produce the same observation. Interior structure can add information only if it changes the observation Jacobian in a resolved way. Regularization selects among ambiguous solutions but does not manufacture observational distinction.

#### 7. Trajectory estimation

**What it is.** Jointly infer initial conditions and a forcing history from observations distributed through a finite integration.

**Prior art and questions already addressed.** Can ocean observations constrain surface-flux corrections while maintaining dynamical consistency? [Stammer et al. (2004)][stammer2004] obtained such estimates and compared adjustments with independent information. ECCO v4 extends this framework with mixing controls and diverse global constraints ([Forget et al., 2015][forget2015]). The adjustments remain conditional on the model and assumed errors.

**Stretch question.** Using twelve monthly Labrador Sea profiles and a year of transport at 26°N, can one distinguish a fresh upper-500-m initial anomaly of 0.05 g kg\(^{-1}\) from a year-long surface salinity-flux bias chosen to produce the same year-end salt deficit, and correctly predict overturning in year two?

**Practical difficulties from first principles.** An initial anomaly is advected and mixed, while a forcing error continually replenishes one. Those signatures separate only if observations resolve their evolution. Slow modes can retain memory for longer than the record, and uncertainty in mixing can blur the distinction. A successful year-end fit therefore needs temporal and out-of-window checks.

#### 8. Equilibrium estimation

**What it is.** Infer steady external forcing from an adjusted circulation, with initial-condition freedom removed within the selected branch.

**Prior art and questions already addressed.** Can climatological hydrography and surface fluxes constrain sustained ocean budgets? [Groeskamp et al. (2017)][groeskamp2017] inferred mixing and circulation in temperature–salinity coordinates. [Dijkstra and Weijer (2005)][dijkstra2005] established that changed freshwater patterns can support different steady circulations. A climatological budget inversion and a primitive-equation fixed point are distinct formulations.

**Stretch question.** Among zero-integral steady salinity-flux corrections that reproduce North Atlantic temperature and salinity profiles within 0.05 K and 0.02 g kg\(^{-1}\), what range of adjusted overturning remains possible when the correction may move freshwater between the Labrador and eastern subpolar basins?

**Practical difficulties from first principles.** A steady tracer field constrains the sum of advection, diffusion, and surface forcing. It need not identify their separate contributions. Branch multiplicity adds discrete ambiguity to continuous parameter tradeoffs. Global inventory balance imposes solvability conditions, and the inverse problem must specify whether it searches one branch or several.

#### 9. Seasonal estimation

**What it is.** Infer forcing amplitude and phase from an adjusted annual sequence of ocean observations.

**Prior art and questions already addressed.** [Stammer et al. (2004)][stammer2004] inferred time-dependent heat, freshwater, and momentum fluxes. [Jayne and Marotzke (2001)][jayne2001] showed how transport variability and heat storage are linked. These establish reasons to use temporal information, without implying that a seasonal forcing phase is uniquely identifiable.

**Stretch question.** Can twelve monthly Labrador Sea temperature profiles distinguish a winter heat-loss harmonic that is 20% too strong from one that occurs 30 days too early, when the entrainment coefficient is estimated simultaneously and the annual cycle is fully readjusted?

**Practical difficulties from first principles.** The ocean acts as a frequency-dependent filter. Changing mixed-layer heat capacity or entrainment can alter the amplitude and phase lag of temperature much as changing the forcing does. Monthly sampling limits phase resolution, and profiles measure the accumulated balance rather than the flux itself. The competing controls must be tested through their complete seasonal transfer functions.

#### 10. Statistical estimation

**What it is.** Infer external forcing from climate summaries while treating the realized sequence of weather and ocean anomalies as unobserved.

**Prior art and questions already addressed.** Can low-order statistics identify parameters of a chaotic model? [Schneider et al. (2017)][schneider2017] demonstrated statistical learning in a Lorenz-96 example and proposed its use for Earth-system models. Ocean flux reconstruction has a separate dynamical precedent in [Stammer et al. (2004)][stammer2004]. Their combination leaves an ocean-specific identification problem.

**Stretch question.** From twenty years of monthly Labrador Sea profiles, can the variance and fixed-threshold warm-event frequency distinguish a persistent 10 W m\(^{-2}\) winter heat-flux bias from a 20% error in Southern Ocean wind amplitude when both hypotheses have been adjusted to match mean northern heat content?

**Practical difficulties from first principles.** Matching the mean removes one discriminator but does not guarantee that the chosen higher moments separate the hypotheses. Finite records make those moments uncertain and mutually correlated. Unknown initial attractor membership or unremoved adjustment can generate the same apparent variability as a forcing change. More summaries help only if they add independent, resolved information.

### 3.3. Physical-parameter calibration

#### 11. Local calibration

**What it is.** Estimate coefficients of a specified physical closure from immediate state or flux responses.

**Prior art and questions already addressed.** Can physically structured mixing coefficients be calibrated against resolved turbulence? CATKE was calibrated against large-eddy simulations using ensemble Kalman inversion ([Wagner et al., 2025][wagner2025]). [Sane et al. (2023)][sane2023] learned diffusivity components within an energetic boundary-layer scheme. Neither approach makes a coefficient identifiable from a single uninformative state.

**Stretch question.** From one pre-convective Labrador Sea profile and its next-step temperature and momentum tendencies, can a factor-of-two error in upper-ocean diffusivity be distinguished from a 20% wind-stress error, before deep convection begins?

**Practical difficulties from first principles.** Diffusivity is observed through flux divergence, which depends on existing gradients. Wind changes both momentum and the energy available for mixing, so its tracer signature can resemble a coefficient change. Flat profiles provide little information about diffusion. The selected state must excite distinct responses, and the observations must resolve their vertical structure.

#### 12. Trajectory calibration

**What it is.** Fit physical coefficients against evolving profiles and transports over a specified integration window.

**Prior art and questions already addressed.** [Redi (1982)][redi1982] formulated diffusion along density surfaces, while [Gent and McWilliams (1990)][gent1990] parameterized eddy-related tracer and thickness transport. [Forget, Ferreira, and Liang (2015)][forgetmix2015] showed that Argo constraints can inform turbulent transport estimates. These distinguish the transport mechanisms that a calibration must avoid conflating.

**Stretch question.** Over one year, can a correction to Redi isopycnal diffusivity remove a 0.5 K bias at 500–1000 m in the eastern subtropical North Atlantic while keeping heat transport at 26°N within 0.05 PW of its observed target, with the GM coefficient held fixed and wind amplitude estimated jointly?

**Practical difficulties from first principles.** Tracer diffusion, eddy-induced advection, and wind-driven transport can compensate in a profile while carrying different heat fluxes. Numerical advection also supplies effective mixing. A fitted coefficient can therefore absorb discretization error or circulation bias. The profile and transport constraints need independent error models and tests outside the fitted season.

#### 13. Equilibrium calibration

**What it is.** Estimate physical coefficients from the sustained balances of a selected steady ocean.

**Prior art and questions already addressed.** [Gnanadesikan (1999)][gnanadesikan1999] linked pycnocline structure to mixing and overturning. [Groeskamp et al. (2017)][groeskamp2017] constrained distinct mixing contributions from climatological budgets, while [Waterhouse et al. (2014)][waterhouse2014] documented strong spatial structure in inferred diapycnal mixing. Together these motivate geographically constrained coefficients rather than an unconstrained global adjustment.

**Stretch question.** Can separate positive diffusivity multipliers for rough-bottom Southern Ocean waters and the quiet Atlantic interior fit deep North Atlantic profiles and overturning simultaneously, without exceeding a prescribed mechanical-energy budget for mixing?

**Practical difficulties from first principles.** Diffusive buoyancy transport requires energy, with an associated scale involving \(\rho_0\int\kappa N^2\,\mathrm dV\). Positivity alone supplies no energy budget. Several mixing distributions can maintain similar stratification while driving different pathways. Near-neutral circulation modes also amplify parameter changes, making equilibrium conditioning and physical admissibility inseparable parts of calibration.

#### 14. Seasonal calibration

**What it is.** Fit a common physical coefficient set across an adjusted annual sequence of mixing regimes.

**Prior art and questions already addressed.** KPP represents both local and nonlocal boundary-layer transport ([Large et al., 1994][large1994]). CATKE calibrates a prognostic-energy mixing scheme against multiple turbulent reference cases ([Wagner et al., 2025][wagner2025]). These provide concrete alternatives to a coefficient chosen from one seasonal profile.

**Stretch question.** Can one calibrated entrainment-and-dissipation coefficient set reproduce a 1500-m March mixed layer and a 50-m August mixed layer in the Labrador Sea, while also matching the April-to-June restratification rate in withheld reference data?

**Practical difficulties from first principles.** Winter mixing consumes or releases potential energy across a deep column, whereas summer heating builds a shallow buoyancy barrier. Coefficients enter these regimes differently. Crossing a convection threshold can change the active dynamics abruptly, and annual adjustment couples errors from one season into the next. Fitting both endpoints can still miss the transition between them.

#### 15. Statistical calibration

**What it is.** Fit physical parameters to stationary means and variability instead of a particular trajectory.

**Prior art and questions already addressed.** [Schneider et al. (2017)][schneider2017] demonstrated parameter learning from low-order chaotic statistics in an idealized system. [Sévellec and Fedorov (2013)][sevellec2013] identified a weakly damped AMOC mode in a realistic ocean model, connecting variability to dynamical damping rather than mean state alone.

**Stretch question.** Among mixing-and-wind combinations that match mean overturning within 0.5 Sv, does the variance of five-year-mean overturning exclude configurations whose internal Atlantic mode is too weakly damped, when assessed against a fixed independent long reference climate?

**Practical difficulties from first principles.** For a stochastically excited damped mode, variance depends on both forcing strength and decay rate. A larger variance does not uniquely diagnose weaker damping. Wind uncertainty, interacting modes, and finite records can preserve that ambiguity. The reference must separate forced variability from internal variability, and the statistical response must account for changes in both.

### 3.4. Optimal perturbations and constrained experiments

#### 16. Local perturbation

**What it is.** Find the admissible initial or forcing perturbation that produces the largest immediate response under a specified norm and conservation constraints.

**Prior art and questions already addressed.** Can the most amplifying ocean perturbation differ from the visibly dominant anomaly? [Zanna et al. (2010)][zanna2010] identified deep initial anomalies that efficiently excite tropical SST through nonnormal dynamics. [Mu et al. (2004)][mu2004] showed in a simple thermohaline model that finite-amplitude optimal perturbations can differ from their linear counterparts. These results make the norm and amplitude part of the physical question.

**Stretch question.** With zero net heat addition and an area-weighted RMS heat-flux perturbation of 20 W m\(^{-2}\), where should heat be removed and returned within the North Atlantic to maximize the next-step increase in Labrador Sea surface density, if the pattern must vary only on scales longer than 500 km?

**Practical difficulties from first principles.** A norm defines what counts as equally costly. Without spatial regularity, an optimizer can concentrate forcing into a shrinking area or exploit grid-scale responses. A density objective also depends on temperature-dependent expansion and background salinity. The projected gradient gives an infinitesimal optimum, whose direction need not remain optimal at the stated finite amplitude.

#### 17. Trajectory perturbation

**What it is.** Find a minimum-cost forcing history that achieves a specified finite-time circulation change.

**Prior art and questions already addressed.** [Zanna et al. (2011)][zanna2011] showed that deep high-latitude density anomalies can optimally amplify AMOC variability over several years in an idealized GCM. [Mu et al. (2004)][mu2004] demonstrated nonlinear optimal thermohaline perturbations in a simpler model. These establish efficient transient excitation, without determining a universal minimum-cost freshwater intervention.

**Stretch question.** What is the least integrated squared salinity-flux perturbation, confined to the Labrador Sea patch and compensated over the tropical Atlantic, that reduces overturning by 10% at year ten, when each annual forcing amplitude is bounded and the initial ocean is held fixed?

**Practical difficulties from first principles.** An endpoint reduction can arise from a reversible oscillation or a persistent rearrangement. Salt advection makes the response nonlinear and potentially asymmetric in forcing sign. The feasible set can contain disconnected solutions. A claimed local optimum needs feasible controls and consistent stationarity conditions, while persistence requires a separate recovery experiment after the forcing is removed.

#### 18. Equilibrium perturbation

**What it is.** Optimize a sustained perturbation for an adjusted response while remaining on a specified stable branch.

**Prior art and questions already addressed.** [Dijkstra and Weijer (2005)][dijkstra2005] determined how freshwater-pattern changes alter steady circulation branches. [Gnanadesikan (1999)][gnanadesikan1999] explained competing contributions to adjusted pycnocline balances. They establish that the location and compensation of forcing matter after adjustment, rather than only its basin integral.

**Stretch question.** Among steady North Atlantic heat-flux redistributions with zero integral, RMS amplitude at most 10 W m\(^{-2}\), and 500-km spatial smoothness, which maximizes adjusted northern heat content while leaving overturning within 5% of its baseline value on the vigorous branch?

**Practical difficulties from first principles.** The heat-content objective and circulation constraint depend on the same adjusted density field and can conflict. Sensitivities can grow near a fold, encouraging a search toward the boundary of branch existence. A branch-following optimum is conditional on that branch and its stability margin. It gives no global comparison with disconnected equilibria.

#### 19. Seasonal perturbation

**What it is.** Optimize the timing and location of annually repeated forcing for an observation on the adjusted seasonal cycle.

**Prior art and questions already addressed.** [Jayne and Marotzke (2001)][jayne2001] linked time-varying heat transport to heat storage, while [Large et al. (1994)][large1994] described the entrainment processes that alter upper-ocean heat capacity. These explain why equal heat inputs at different phases can have different responses. They do not determine the optimal annual redistribution for a chosen basin objective.

**Stretch question.** Move an equal-area 20 W m\(^{-2}\) heat-input anomaly between two 30-day windows over the Labrador Sea, with zero annual net input. Which pair of calendar windows produces the greatest August upper-200-m warming after annual adjustment, subject to a 0.1 K bound on March upper-1000-m cooling?

**Practical difficulties from first principles.** Equal integrated heat does not imply equal temperature change because the mixed-layer depth and entrained water vary with season. The March constraint couples the targeted summer response to retained winter memory. The optimum depends on the allowed temporal bandwidth, and a state near convective onset may respond nonsmoothly to a shift of forcing dates.

#### 20. Statistical perturbation

**What it is.** Optimize a control for a probability or other invariant statistic, rather than for a single realized event.

**Prior art and questions already addressed.** [Mu et al. (2004)][mu2004] established that nonlinear circulation vulnerability depends on perturbation direction and amplitude. [Lea et al. (2000)][lea2000] and [Ni (2021)][ni2021] explain why extending such optimization to climate statistics requires a different response calculation from a long ordinary adjoint.

**Stretch question.** Can a zero-integral annual heat-flux redistribution with RMS amplitude below 10 W m\(^{-2}\) halve the stationary August northern warm-event probability, defined against the fixed baseline mean-plus-two-standard-deviations threshold, while changing annual-mean overturning by less than 0.5 Sv?

**Practical difficulties from first principles.** A tail probability depends on the whole nearby distribution, not only its mean. Smoothing the event indicator changes the objective, while a narrow smoothing width makes information concentrate near rare threshold crossings. Optimization can exploit estimator noise. The proposed improvement needs independent probability estimates and a response method that includes the change in invariant measure.

### 3.5. Learning parameterizations

The illustrative baseline law is a conservative positive vertical diffusivity,

\[
\kappa(N^2;w)=10^{-5}
\exp\!\left[w_0+w_1\tanh\!\left(\frac{N^2}{10^{-5}\,\mathrm{s}^{-2}}\right)\right]
\,\mathrm{m}^2\,\mathrm{s}^{-1}.
\]

The acceptance cases first fit tendencies and then test transfer without refitting. The stretch questions ask when that family needs richer inputs or additional physical structure. They distinguish a priori tendency accuracy from the behavior of the embedded model.

#### 21. Local closure

**What it is.** Learn a local unresolved tracer-transport law from independently coarse-grained tendencies or fluxes.

**Prior art and questions already addressed.** Can learned ocean closures respect conservation while fitting unresolved tendencies? [Bolton and Zanna (2019)][bolton2019] demonstrated conservation-aware subgrid momentum inference in a quasi-geostrophic model. For vertical mixing, [Sane et al. (2023)][sane2023] learned strictly positive diffusivity components within an energetic scheme. The transported quantities and physical constraints differ between these examples.

**Stretch question.** In coarse-grained Labrador Sea columns immediately before convection, can any shared positive vertical diffusivity reproduce both heat and salt tendencies from the refined reference, or does their joint flux geometry require a nonlocal transport term?

**Practical difficulties from first principles.** A shared downgradient law constrains the signs and ratio of tracer fluxes through \(F_T=-\kappa\partial_zT\) and \(F_S=-\kappa\partial_zS\). Refinement can reveal nonlocal or laterally driven transport outside that family. No amount of weight optimization can represent an excluded flux direction. Filtering and reference projection must preserve the budgets used to define the target.

#### 22. Trajectory closure

**What it is.** Evaluate or train the closure through its effect on an evolving ocean, so that errors feed back into later closure inputs.

**Prior art and questions already addressed.** Does fitting tendencies alone guarantee stable, accurate free evolution? [Frezat et al. (2022)][frezat2022] showed advantages of a posteriori training in quasi-geostrophic turbulence. [Maddison (2026)][maddison2026] obtained stable learned coarse gyres with mean flow and variability in a bounded barotropic problem. These answer the question in particular idealized systems, rather than across primitive-equation regimes.

**Stretch question.** Can a closure trained on pre-winter Labrador Sea tendencies predict the depth and heat export of the following 90-day convective episode without refitting, when the initial surface salinity is 0.05 g kg\(^{-1}\) fresher than every training column?

**Practical difficulties from first principles.** An initial flux error changes stratification, which changes later fluxes and possibly the occurrence of convection. The closure consequently visits a distribution of inputs created by its own errors. Short training horizons can miss this feedback, whereas long horizons introduce sensitivity amplification and trajectory phase errors. Independent finite-window budgets are needed to identify the source of improvement.

#### 23. Equilibrium closure

**What it is.** Test whether a learned transport law sustains the correct adjusted circulation and hydrography on a specified branch.

**Prior art and questions already addressed.** [Sane et al. (2023)][sane2023] evaluated learned mixing components in an ocean–ice climate model beyond single-column training. [Gnanadesikan (1999)][gnanadesikan1999] explains why mixing can change global adjusted balances. Neither establishes that a local tendency-trained law preserves the location or stability of a circulation branch.

**Stretch question.** Can a diffusivity law trained entirely on refined column tendencies reproduce the refined model's steady Atlantic heat transport to within 0.05 PW and overturning to within 1 Sv, without fitting either transport and while preserving the prescribed mixing-energy budget?

**Practical difficulties from first principles.** At equilibrium, a persistent tendency error is amplified by the inverse adjustment operator. A small local error aligned with a weakly damped mode can dominate the global circulation bias. Several closures can sustain similar profiles through different flux balances. Reference and coarse equilibria need compatible inventories and physical forcing, and matching transports alone does not identify the right closure mechanism.

#### 24. Seasonal closure

**What it is.** Test a common learned law through an adjusted annual sequence of winter mixing and summer restratification.

**Prior art and questions already addressed.** KPP explicitly includes nonlocal boundary-layer transport ([Large et al., 1994][large1994]). [Sane et al. (2023)][sane2023] demonstrated learned diffusivity structure across forcing conditions, and CATKE calibrates a prognostic-energy alternative ([Wagner et al., 2025][wagner2025]). These supply physically different ways of supplying information beyond instantaneous stratification.

**Stretch question.** Can one law \(\kappa(N^2)\), fitted without seasonal labels, reproduce both winter deepening and spring restratification of the Labrador Sea when columns with the same \(N^2\) occur under opposite surface buoyancy fluxes, or is an explicit forcing or memory variable required?

**Practical difficulties from first principles.** Identical local stratification need not imply identical turbulent energy, shear, or nonlocal convective transport. If the correct flux is multivalued at fixed \(N^2\), no deterministic function of \(N^2\) alone can reproduce both regimes. Annual feedback also allows an error in winter mixing to persist into summer. This is a question of sufficient state information as well as fitting accuracy.

#### 25. Statistical closure

**What it is.** Assess whether a learned closure reproduces an invariant distribution, including variability and unusual events, rather than merely stable trajectories or mean profiles.

**Prior art and questions already addressed.** [Frezat et al. (2022)][frezat2022] assessed long-term transfer statistics in quasi-geostrophic turbulence. [Maddison (2026)][maddison2026] examined mean flow and intrinsic variability in learned gyres. [Schneider et al. (2017)][schneider2017] motivates fitting low-order statistics directly. Agreement in these settings does not establish distributional transfer to a different forcing climate.

**Stretch question.** After training in a present-day reference climate, can the same closure predict the August northern warm-event probability within its independently estimated sampling uncertainty in a climate with 2 K warmer imposed atmospheric temperatures, without retraining?

**Practical difficulties from first principles.** Coarse-graining generally hides variables that contribute memory and stochastic forcing. A deterministic local law can fit mean tendencies while giving the wrong fluctuation amplitude or persistence. Warming also changes the distribution of inputs. Conservation and numerical stability constrain the model but do not specify its invariant measure, especially its tails.

### 3.6. Identifiability and observation design

For a locally adequate Gaussian inverse model, observations with Jacobian \(G\) and error covariance \(\Gamma\) update a prior covariance \(C_0\) through

\[
C_{\mathrm{post}}\approx
\left(C_0^{-1}+G^\mathsf T\Gamma^{-1}G\right)^{-1},
\qquad
\operatorname{Var}(q)\approx
q_c^\mathsf T C_{\mathrm{post}}q_c.
\]

The design target is uncertainty in a specified prediction. Sensitivity magnitude, numerical Jacobian rank, and practical identifiability are different quantities.

#### 26. Local observation design

**What it is.** Select immediate observations for the uncertain control combinations they reveal and the prediction uncertainty they remove.

**Prior art and questions already addressed.** Can a temperature or salinity observation matter for transport even when it is remote from the target section? [Kalmikov and Heimbach (2014)][kalmikov2014] propagated observational constraints into Drake Passage transport uncertainty. [Loose and Heimbach (2021)][loose2021] showed how shared dynamical controls, complementarity, and redundancy determine observing-system value within ECCO.

**Stretch question.** At a January analysis time, would one additional temperature–salinity profile to 2000 m in the Labrador Sea or one in the Irminger Sea reduce uncertainty in overturning two years later more, when initial tracer errors and surface-flux errors are both admitted?

**Practical difficulties from first principles.** An observation helps only along control directions to which both it and the prediction respond. Density-compensated temperature and salinity errors can be weakly visible to circulation but important to later mixing. Existing observations may already constrain the apparently most sensitive direction. The comparison therefore depends on a stated prior, existing network, measurement error, and future target.

#### 27. Trajectory observation design

**What it is.** Choose measurement locations and times to constrain a later prediction through their finite-time dynamical connection.

**Prior art and questions already addressed.** [Moore et al. (2011)][moore2011] quantified observation impact and sensitivity in a California Current assimilation system. [Lozier et al. (2019)][lozier2019] showed from the initial OSNAP record that eastern subpolar transformation was central to the observed overturning variability, challenging a Labrador-centered view. These establish both a design methodology and a reason to test competing observing regions.

**Stretch question.** With a budget of twelve full-depth temperature–salinity profiles over one year, should measurements follow the Labrador winter-to-spring transition or sample the eastern subpolar basins to minimize uncertainty in overturning at 26°N in year three, when deep mixing and wind amplitude are uncertain?

**Practical difficulties from first principles.** A region of strong local transformation need not be the best predictor of a remote section at a chosen lag. Advection and waves transmit different information, while correlated measurements can repeat the same constraint. Local covariance approximations can fail over finite uncertainty. A high-resolution observation operator and nonlinear prediction tests are needed to compare the proposed deployments fairly.

#### 28. Equilibrium observation design

**What it is.** Select observations that constrain adjusted transport or distinguish admissible steady solutions.

**Prior art and questions already addressed.** Transport-targeted uncertainty propagation has been demonstrated by [Kalmikov and Heimbach (2014)][kalmikov2014] and [Loose and Heimbach (2021)][loose2021]. [Dijkstra and Weijer (2005)][dijkstra2005] establishes why steady ocean inference may also contain discrete branch ambiguity. A covariance around one solution addresses only the local part of that problem.

**Stretch question.** If two adjusted oceans fit northern basin-mean profiles within 0.05 K and 0.02 g kg\(^{-1}\) but differ in overturning by 3 Sv, can two additional full-depth profiles at the eastern and western ends of 26°N distinguish them at those same error levels?

**Practical difficulties from first principles.** Basin means remove east–west density contrasts that help determine thermal-wind shear. Even complete density profiles leave a reference-velocity ambiguity. Separate branches can also remain observationally plausible while lying outside a single local Gaussian approximation. A design must therefore propagate uncertainty within branches and compare between them, without equating a small local covariance with unique circulation recovery.

#### 29. Seasonal observation design

**What it is.** Choose calendar phase as well as location and depth to exploit changing parameter sensitivities around an annual cycle.

**Prior art and questions already addressed.** [Loose and Heimbach (2021)][loose2021] explains why complementary sensitivity directions matter. The upper-ocean physics represented by [Large et al. (1994)][large1994] supplies a concrete source of seasonal changes in those directions. These do not imply that sampling the largest seasonal anomaly is optimal for a particular transport prediction.

**Stretch question.** To distinguish a 20% error in winter Labrador Sea heat loss from a factor-of-two entrainment-coefficient error, is it better to spend four profile occupations in February–March or spread them across October, February, April, and August, if the target is uncertainty in the next March's mixed-layer depth?

**Practical difficulties from first principles.** Observing the winter maximum can constrain a combination of cooling and entrainment, while observations during formation and decay may separate them. Weather introduces correlated sampling error, and a small timing error can move an observation across a rapid transition. Sensitivities must include annual-state adjustment and the uncertainty in sampling phase.

#### 30. Statistical observation design

**What it is.** Design a record that constrains uncertain climate statistics, including the probability or persistence of a circulation regime.

**Prior art and questions already addressed.** [Loose and Heimbach (2021)][loose2021] demonstrates prediction-targeted climate observing design. [Sévellec and Fedorov (2013)][sevellec2013] shows how slowly damped ocean modes can organize low-frequency variability, while [Lohmann et al. (2024)][lohmann2024] demonstrates distinct circulation attractors with different variability in a primitive-equation model. These motivate targets beyond a mean transport.

**Stretch question.** Given an existing twenty-year monthly hydrographic record, would one additional twenty-year full-depth mooring in the Irminger Sea or at the western boundary of 26°N more reduce posterior uncertainty in the frequency of five-year episodes with overturning below 80% of its baseline mean?

**Practical difficulties from first principles.** A long record contains few independent samples of a persistent rare event. Instrument error, internal variability, and uncertain model physics enter the inference differently. Several regimes may share a mean but have different persistence. The design target must separate uncertainty about the event probability from the irreducible randomness of whether a particular future event occurs.

### 3.7. Geometry and discretization design

Bathymetry changes the physical problem. Grid placement changes its approximation. A useful geometry experiment must keep those two interpretations distinct, including how state inventories and observation operators change.

#### 31. Local geometry

**What it is.** Differentiate immediate exchange or numerical error with respect to cell geometry and vertical placement.

**Prior art and questions already addressed.** Does representing the bottom with partial cells improve a height-coordinate ocean model? [Adcroft et al. (1997)][adcroft1997] demonstrated improvements over staircase topography in controlled problems. Can transport be sensitive to geographically localized bottom changes? [Losch and Heimbach (2007)][losch2007] computed such adjoint sensitivities. These address representation and response through different experiments.

**Stretch question.** For a fixed incoming Denmark Strait state, what fraction of the next-step exchange change caused by a 50-m sill deepening comes from the increased section area, and what fraction comes from the resulting pressure and velocity adjustment?

**Practical difficulties from first principles.** Differentiating transport gives both \(u\,\delta A\) and \(A\,\delta u\). Holding concentrations fixed while changing cell volume adds tracer inventory unless a remapping convention compensates. Pressure balance, face apertures, and transport integration must use the same geometry. The passage also needs enough horizontal resolution to represent its controlling width and flow structure. At a wet/dry transition, a conventional smooth derivative may not exist.

#### 32. Trajectory geometry

**What it is.** Test how a continuous bathymetric design alters finite-time exchange, then evaluate a physically and numerically explicit discrete realization.

**Prior art and questions already addressed.** Partial-cell geometry provides a conservative alternative to staircase bottoms ([Adcroft et al., 1997][adcroft1997]). Bathymetric adjoints identify transport-sensitive regions ([Losch and Heimbach, 2007][losch2007]). These establish useful local controls, while opening a previously blocked passage introduces a distinct connectivity change.

**Stretch question.** In an idealized Drake Passage blocked by a ridge, can a continuously optimized gap no deeper than 300 m produce at least 5 Sv of exchange after one year, and retain that transport when the gap is realized using discrete wet cells with the same excavated volume?

**Practical difficulties from first principles.** Connectivity changes alter the available pressure and mass-transport pathways. A relaxed cell can leak through an aperture that disappears on a discrete grid. Newly connected water masses also require an inventory-preserving initialization, and their adjustment is part of the response. Equal excavated volume does not imply equal hydraulic resistance or equivalent transport.

#### 33. Equilibrium geometry

**What it is.** Differentiate and optimize physical basin geometry after complete circulation adjustment, or adjust grid placement against a fixed-physics reference.

**Prior art and questions already addressed.** [Whitehead (1998)][whitehead1998] synthesized how deep-passage exchange is controlled by sill geometry and upstream stratification. [Losch and Heimbach (2007)][losch2007] found sensitivity of overturning to North Atlantic bathymetry, including the Scotland–Iceland ridge region. These show why sill uncertainty can matter beyond the immediate overflow.

**Stretch question.** Can bathymetric corrections bounded by ±50 m over the Greenland–Scotland ridge change adjusted overturning by more than 1 Sv while basin-mean northern temperature and salinity remain within 0.05 K and 0.02 g kg\(^{-1}\) of their original values?

**Practical difficulties from first principles.** Sill depth and upstream density jointly set exchange. Changing the sill also changes the adjusted upstream reservoir, so a local hydraulic derivative omits part of the equilibrium response. Multiple equilibria and changed connectivity complicate branch comparison. The bathymetric bounds must represent stated mapping uncertainty, and profile agreement alone does not guarantee an unchanged water-mass budget.

#### 34. Seasonal geometry

**What it is.** Allocate a fixed number of vertical levels to minimize error through an adjusted annual cycle, or test a bathymetric change under seasonal stratification.

**Prior art and questions already addressed.** [Adcroft et al. (1997)][adcroft1997] showed the importance of bottom representation. [Griffies et al. (2000)][griffies2000] quantified spurious diapycnal mixing associated with numerical advection. Together they establish that geometry choices can change both resolved gradients and unintended tracer transport.

**Stretch question.** With fifteen vertical levels and fixed total depth, can optimizing their placement reduce the largest monthly Labrador Sea profile error against a refined reference by half, without making either the 50-m summer mixed layer or the 1500-m winter mixed layer less accurate than on the original grid?

**Practical difficulties from first principles.** Refining one depth range coarsens another. Thin summer structure and deep winter mixing therefore compete for the same levels. Moving levels changes cell volumes, numerical diffusion, and the representation of gradients used by the closure. Conservative remapping and a comparison on common physical depths are necessary to distinguish genuine accuracy from a changed measurement of error.

#### 35. Statistical geometry

**What it is.** Assess how physical geometry changes climate distributions, or optimize a discretization for statistical accuracy rather than a particular trajectory.

**Prior art and questions already addressed.** [Losch and Heimbach (2007)][losch2007] establishes transport sensitivity to bathymetry. [Griffies et al. (2000)][griffies2000] connects discretization to effective mixing, and [Lohmann et al. (2024)][lohmann2024] illustrates that circulation statistics can differ between coexisting attractors. Their combination makes mean-transport agreement an incomplete geometry test.

**Stretch question.** Can two bathymetric realizations differing by no more than 50 m over the Kerguelen Plateau agree in mean Drake Passage transport within 1 Sv yet differ by a factor of two in its annual-mean variance, after independent stationarity and sampling checks?

**Practical difficulties from first principles.** Form stress and eddy pathways depend on topography, while grid-dependent mixing changes stratification. Either can alter variance without a large mean response. Rare regime changes complicate invariant derivatives, and a wet/dry change can make the parameter-to-statistic map nonsmooth. Independent forward climates must distinguish those effects from inadequate adjustment and sampling.

### 3.8. Cross-cutting holy grail questions

The matrix describes operations on specified response problems. Some important questions concern whether the response, uncertain model family, observational constraints, and coupled feedbacks can be established together. The following three targets require composition across cells and, ultimately, across ocean, atmosphere, sea ice, and other Earth-system components.

#### A. Can observations distinguish an ocean that recovers from one that does not?

**What prior work has established.** ECCO demonstrates dynamically consistent observational constraints on an evolving ocean ([Forget et al., 2015][forget2015]). Primitive-equation bifurcation and long-integration studies establish model-dependent multiple circulation states and protocol-dependent transitions ([Dijkstra and Weijer, 2005][dijkstra2005]; [Lohmann et al., 2024][lohmann2024]). These are substantial pieces of the problem. They do not by themselves determine which recovery behavior is consistent with the observed Earth.

**Holy grail question.** Can two coupled models that both fit 1993–2020 hydrography, sea level, heat uptake, and available transport records within stated errors respond oppositely to the same experiment: CO\(_2\) doubles over 70 years, returns to its starting concentration over the next 70, and is then held fixed for 100 years? Specifically, can one recover to at least 80% of its initial overturning while the other remains below 50%, judged by the final 30-year mean, and which additional feasible measurement would distinguish them before the forcing ramp?

**Why it crosses the framework.** The task requires finding observation-consistent families, searching for divergent nonlinear futures, identifying mechanisms, and designing a discriminating observation. It combines inverse estimation, calibration, constrained search, closure uncertainty, and observing design. A branch-local gradient is only one ingredient.

**First-principles obstacle.** Historical observations constrain visited states, whereas recovery depends on feedbacks and basin boundaries that may never have been sampled. Different parameterizations can compensate historically while changing those boundaries. Atmospheric and sea-ice feedbacks alter the perturbation actually experienced by the ocean. A constructive pair would demonstrate conditional ambiguity, while failure to find a pair would require search-coverage evidence before supporting a narrow resilience range.

#### B. Can one learned physical law survive a change of grid and climate?

**What prior work has established.** Learned ocean mixing can preserve a physical parent scheme and improve tested simulations ([Sane et al., 2023][sane2023]). Online learning can stabilize idealized turbulent oceans ([Frezat et al., 2022][frezat2022]; [Maddison, 2026][maddison2026]). Hybrid atmospheric models provide another component-level precedent ([Kochkov et al., 2024][kochkov2024]). These successes concern particular training distributions and numerical formulations.

**Holy grail question.** Can a common, explicitly grid-aware ocean closure trained from resolved turbulence and present-day observations run without retuning at 1/4°, 1°, and 4°, and predict both overturning and the vertical distribution of heat uptake under an abrupt fourfold CO\(_2\) increase, within independently quantified reference uncertainty, while closing the coupled model's energy and tracer budgets?

**Why it crosses the framework.** This asks whether closure learning, parameter inference, discretization, climate response, and coupling describe a consistent physical model across scales. It requires more than using the same neural-network weights on arrays of different sizes.

**First-principles obstacle.** Filtering nonlinear dynamics produces unresolved fluxes that depend on the filter scale, hidden state, and history. Processes explicitly resolved at 1/4° may be entirely parameterized at 4°. Warming changes stratification and the distribution of unresolved fluctuations. A transferable law must represent those changes, including appropriate memory or stochasticity, while maintaining conservation and avoiding double counting with resolved transport.

#### C. Can we trace an ocean mixing uncertainty all the way to global warming?

**What prior work has established.** Ocean heat-uptake efficacy affects transient warming ([Winton et al., 2010][winton2010]). Regional feedbacks and warming patterns change effective climate sensitivity ([Armour et al., 2013][armour2013]). In idealized atmospheric experiments, equal integrated heat sinks at different latitudes produced different warming and cloud responses ([Rose et al., 2014][rose2014]). Differentiable Earth-system components now provide computational building blocks ([Moses et al., 2026][moses2026]). The remaining ambition is a constrained, quantitatively closed chain through an interactive coupled system.

**Holy grail question.** Under abrupt fourfold CO\(_2\), can observationally admissible changes in Southern Ocean mixing shift the coupled model's global-mean warming in years 41–50 by at least 0.5 K while changing its cumulative global ocean heat uptake over years 1–50 by less than 5%, and can the difference be traced quantitatively through uptake location, SST patterns, and top-of-atmosphere cloud feedback?

**Why it crosses the framework.** The objective belongs to the whole coupled Earth system. Ocean parameter calibration must be combined with atmospheric feedback, sea-ice adjustment, statistical response, observational uncertainty, and numerical-resolution tests. The desired result is a testable causal chain with uncertainty, rather than an isolated gradient map.

**First-principles obstacle.** Conservation constrains the sum of energy stores and boundary fluxes, but does not fix surface-temperature patterns or their radiative consequences. The atmosphere changes the ocean forcing as the ocean changes the atmosphere, so assigning a feedback to one component depends on the intervention specified. Chaotic weather, slow ocean adjustment, cloud thresholds, and uncertain closures make the coupled response difficult to estimate. Independent coupled perturbation ensembles and explicit energy accounting must test any derivative-based attribution.

## 4. Key methods

The 35 cells share a smaller set of computational challenges. The response column determines how perturbations propagate, while the task row determines how those responses enter an inverse problem, a constrained search, or a comparison with data. A usable method must address both. Automatic differentiation supplies derivative operations, but adjustment, statistical estimation, physical constraints, and uncertainty require additional numerical methods.

Table 2 groups these requirements across the matrix. We distinguish established algorithms from capabilities demonstrated in ocean applications and from research gaps in their generality or practical use. A method demonstrated in a reduced model can be a valuable starting point without supplying a mature capability for a global primitive-equation ocean. Gap assessments below refer to the demonstrated scope of the cited methods and ocean applications.

| Recurring challenge | Principal cells | Methods required | Maturity and remaining limitation |
| --- | --- | --- | --- |
| Differentiate the implemented physics consistently | All 35 | Tangent and adjoint products, derivatives of implicit solves, admissible control maps, treatment of nonsmooth updates | Ocean adjoints are established. Thresholds and changes of active physics require explicit derivative conventions and physical validation. |
| Make long integrations affordable | All finite-trajectory cells, and integrations inside adjusted and statistical methods | Checkpointing, recomputation, streamed tangents, distributed derivative operations | Established methods address storage and execution cost. Sensitivity amplification remains a separate conditioning problem. |
| Differentiate fully adjusted states | 3–4, 8–9, 13–14, 18–19, 23–24, 28–29, 33–34 | Newton–Krylov adjustment, preconditioning, implicit differentiation, continuation, stability analysis | Ocean precedents exist. Efficient treatment of slow modes and branch changes remains configuration dependent. |
| Differentiate invariant statistics | 5, 10, 15, 20, 25, 30, 35 | Stationary sampling, full linear-response estimators, uncertainty and rare-event methods | Algorithms and research implementations exist. Their assumptions and cost remain obstacles to general use in turbulent global oceans. |
| Solve constrained inverse and perturbation problems | 6–25, with constrained design also in 31–35 | Regularized least squares, matrix-free curvature, constrained optimization, feasible parameterizations | Solver families are mature. Nonconvexity and uncertain physics limit recovery and optimality claims. |
| Identify informative controls and observations | 26–30, supporting 6–25 | Whitened sensitivity spectra, Hessian uncertainty propagation, prediction-targeted design | Demonstrated in ocean inference. Multimodal, structural, and long-memory uncertainties exceed a single local covariance. |
| Learn a physically adequate unresolved law | 21–25 | Conservative coarse-graining, representability tests, online learning, energy constraints, memory or stochastic models where needed | Ocean demonstrations establish important components. Transfer across resolutions and climates remains a broader research target. |
| Differentiate geometry and grid changes | 31–35, and reference comparisons in 21–25 | Shape derivatives, conservative remapping, geometry-dependent observations, discrete design evaluation | Bathymetric adjoints and conservative remapping are established. Connectivity changes require methods beyond a smooth derivative on fixed topology. |

### 4.1. Derivative operators for constrained, partly nonsmooth physics

The shared numerical interface is an action of the response Jacobian on a perturbation and an action of its transpose on an observation weight. Forward products are economical for a few control directions, while reverse products make scalar objectives accessible with large control spaces. Both should include forcing application, physical parameterizations, diagnostic integration, and any initialization that the response definition makes control dependent. Established MITgcm adjoints and more recent compiler-based Earth-system differentiation demonstrate different routes to these operators ([Heimbach et al., 2005][heimbach2005]; [Moses et al., 2026][moses2026]).

Pressure projections and implicit diffusion require particular care. For a solve \(A(c)u=b(c)\), its tangent satisfies \(A\,\delta u=\delta b-(\delta A)u\), and its adjoint requires a transpose solve. Differentiating the converged equation avoids storing every solver iteration. The primal and derivative solves must still resolve the effect of interest. General software already supports this construction, for example through [implicitly differentiated matrix-free linear solves in JAX][jaxsolve]. Geometry dependence in \(A\) is part of the derivative.

Convective switches, flux limiters, positivity corrections, and wet/dry decisions can make the map only piecewise smooth or discontinuous. Within a fixed active set, conventional derivatives may be appropriate. Near a switch, directional or generalized derivatives and active-set or semismooth methods are candidates whose applicability depends on the formulation. Smooth approximations offer another route, but their width changes the physical model and must be tested. The recurring gap is a physically defensible treatment of these transitions across regimes. A software-generated gradient alone cannot establish it.

### 4.2. Memory-bounded integration and long-horizon conditioning

An adjoint of a finite integration needs the forward states at which local derivatives are evaluated. Multilevel checkpointing trades their storage for recomputation, with schedules that can use both memory and disk. Streamed tangents avoid a reverse trajectory when the control dimension is small, and grouped products can reuse work across directions. These are established techniques in ocean adjoints and general numerical libraries ([Heimbach et al., 2005][heimbach2005]; [PETSc trajectory checkpointing][petscts]). Their practical cost includes live model fields, compiler workspaces, communication, and data transfer as well as stored checkpoints. Replay must reconstruct the same forcing, histories, and stochastic realization when one is prescribed.

Sensitivity amplification is a different obstacle. A finite-time derivative remains the requested mathematical object even when its norm becomes large, but resolving it may require tighter solves and greater arithmetic accuracy. Multiple shooting can reduce the conditioning burden of long inverse problems by treating segment boundary states as unknowns with continuity constraints. Shorter assimilation windows can also help, although they change the estimation problem unless their coupling preserves the original objective. Gradient clipping and truncated differentiation alter the derivative used by the optimizer and need their own justification. None of these choices converts a trajectory derivative into an invariant statistical response.

### 4.3. Adjusted-state solves, continuation, and stability

Equilibrium and seasonal cells require a selected root of \(R(x,c)=x-P_c(x)=0\), where \(P_c\) is the steady or annual map. Long spin-up is one way to approach that root. Newton–Krylov methods instead use residual evaluations and Jacobian products, with line searches or trust regions to control nonlinear steps. Preconditioners must address the widely separated adjustment timescales. Newton–Krylov spin-up has ocean precedents, including steady and seasonal quasi-geostrophic calculations ([Khatiwala, 2008][khatiwala2008]). General nonlinear-solver implementations are available in [PETSc][petscsnes].

For a scalar diagnostic \(\ell(x^*,c)\), implicit differentiation gives

\[
R_x^\mathsf T\lambda=\ell_x^\mathsf T,
\qquad
\frac{\mathrm d\ell}{\mathrm dc}
=\ell_c-\lambda^\mathsf T R_c.
\]

This replaces differentiation through the spin-up history with a linear solve at the adjusted state. Conserved inventories and pressure gauges require constraints or a reduced state space. Eigenvalue or Floquet analysis establishes stability, while conditioning estimates assess sensitivity accuracy. An externally imposed seasonal phase fixes the annual section. An autonomous periodic orbit additionally needs a phase condition to remove its time-translation freedom.

Continuation tracks a branch as controls change, and pseudo-arclength continuation can pass folds where parameter continuation fails. Ocean bifurcation studies already use branch-based reasoning ([Dijkstra and Weijer, 2005][dijkstra2005]). The remaining challenge is to combine efficient adjustment, derivative solves, and stability tracking with the full physics and resolution required by the question. Near a fold, the branch-local derivative can become singular. Beyond it, a different attractor may require a separate response problem rather than a better linear solver.

### 4.4. Full statistical response, sampling, and rare events

Statistical cells need the response of a stationary distribution, including changes in both the observable and its sampling measure. Stable periodic climates permit phase-weighted averages differentiated through their annual-state solve. Chaotic climates require another construction. NILSS and NILSAS control growing perturbations through shadowing and unstable-subspace calculations ([Ni and Wang, 2017][ni2017]; [Ni and Talnikar, 2019][ni2019]). However, shadowing alone can omit an unstable contribution to invariant response ([Ni, 2021][ni2021]).

Methods that address the full response do exist. Space-split sensitivity separates contributions so that unstable growth can be regularized, with algorithms for multidimensional unstable manifolds ([Śliwiak and Wang, 2022][sliwiak2022]). Fast adjoint response combines shadowing with the unstable contribution under hyperbolicity assumptions ([Ni, 2023][ni2023]). Both publications provide research implementations. Their existence makes the central question one of applicability and scale. Unstable-subspace size, higher derivative products, neutral directions, correlation decay, and nonhyperbolic transitions determine whether these approaches are practical and valid for a particular ocean. The cited studies do not establish a general full-response capability for a turbulent global primitive-equation model. Recent differentiable Earth-system demonstrations also explicitly leave long-horizon chaotic sensitivity outside their scope ([Moses et al., 2026][moses2026]).

Independent perturbed climates remain essential comparisons and can be the primary response method for a small control set. With standard mixing assumptions, uncertainty in a finite-difference derivative scales roughly as \(1/(\epsilon\sqrt{N_{\mathrm{eff}}})\), where \(\epsilon\) is perturbation size and \(N_{\mathrm{eff}}\) counts effectively independent samples. Reducing perturbation bias therefore increases sampling cost. Block-based uncertainty estimates, replicated climates, and changed adjustment windows help separate these errors.

Rare-event objectives add a scarcity of informative samples. Smooth indicators require a width study, while importance sampling or splitting methods require reweighting consistent with the target distribution. Large-deviation sampling already has climate-model demonstrations for atmospheric heat extremes ([Ragone et al., 2018][ragone2018]). Combining such sampling with validated parameter derivatives and affordable ocean-scale optimization remains a further research target. At a transition where the invariant derivative does not exist, finite changes, transition probabilities, or branch-conditioned comparisons are more appropriate targets.

### 4.5. Regularized inversion and physically constrained optimization

State estimation, parameter calibration, closure learning, and perturbation design repeatedly solve large inverse or optimization problems. Regularized Gauss–Newton, limited-memory quasi-Newton, and trust-region methods use derivative products without requiring a dense state Jacobian. Variational ocean state estimation provides a mature application of these ideas ([Forget et al., 2015][forget2015]). Bounds, equality constraints, and nonlinear response constraints call for projected, sequential quadratic programming, augmented-Lagrangian, or interior-point methods. General implementations are available, including [PETSc/TAO][petsctao]. Solver availability is not the main methodological gap in these cells.

Physical admissibility should enter the control map or explicit constraints. Null-space parameterizations can enforce zero-integral fluxes, positive coordinates can enforce positive coefficients, and spatial penalties can exclude grid-scale forcing patterns. Energy constraints require additional accounting because positive diffusivity alone does not bound mixing power. State constraints must be checked throughout an integration when endpoint feasibility is insufficient. Control scaling and volume- or area-weighted inner products define the perturbation cost and the associated gradient. Linear optimal perturbations can use projected gradients or weighted singular-vector methods, followed by nonlinear constrained search at finite amplitude.

Nonconvexity creates a persistent limitation. Multistart search, continuation in target amplitude, and second-order tests can strengthen evidence for a local optimum. Feasibility and first-order stationarity do not establish a global minimum. Likewise, regularization resolves numerical ambiguity by imposing assumptions rather than adding observational information. The difficult frontier is credible inference or optimization across competing branches and physical model families, especially when each evaluation needs adjustment or statistical sampling.

### 4.6. Identifiability, uncertainty, and observing-system design

Observation design requires finding which uncertain directions affect both measurements and a prediction. For positive-definite prior and error covariances on the admitted spaces, the singular values of

\[
\widetilde G=\Gamma^{-1/2}G C_0^{1/2}
\]

measure sensitivity relative to observational noise and prior uncertainty. Small singular values expose poorly constrained combinations even when an unscaled Jacobian has full numerical rank. Matrix-free Hessian products, Lanczos methods, and low-rank approximations make local covariance propagation feasible in large control spaces. Ocean demonstrations connect this machinery to transport uncertainty and complementary observing networks ([Kalmikov and Heimbach, 2014][kalmikov2014]; [Loose and Heimbach, 2021][loose2021]).

The design objective can then minimize a prediction variance or maximize an information criterion under deployment costs. Correlated errors and uncertain nuisance controls must enter the calculation. Fixing uncertain forcing or closure parameters can make an observation appear more informative than it is after those uncertainties are marginalized. Statistical summaries additionally require sampling covariances that include temporal correlation and cross-correlation among summaries.

Local Gaussian methods have substantial ocean precedent. Their limitation is the approximation itself when uncertainty spans nonlinear responses, alternative attractors, or structural model error. Ensemble prediction, profile likelihoods, and posterior sampling can test those effects, at the cost of many forward evaluations. Designing a practical network that distinguishes different recovery outcomes across observation-consistent model families remains a broader task than shrinking a covariance around one fitted ocean.

### 4.7. Conservative closure learning and transfer

Closure learning first needs a well-defined target. Coarse-grained reference fluxes or tendencies must use compatible domains, forcing, filters, and integration measures. A representability test asks whether any admissible member of the proposed family can match that target. For a shared positive diffusivity, flux signs and relative heat and salt responses are restricted before any weights are fitted. Enlarging a neural network cannot remove those restrictions.

Conservative flux-divergence architectures enforce tracer budgets, while energetic structure can couple transports to a prognostic energy reservoir and constrain dissipation. Nonlocal fluxes, additional state variables, memory, or stochastic forcing may be needed when the filtered dynamics cannot be represented by an instantaneous local law. Ocean studies provide concrete precedents for learned mixing within physical schemes and for online training through an evolving model ([Sane et al., 2023][sane2023]; [Frezat et al., 2022][frezat2022]).

Online losses expose feedbacks that offline tendency fitting misses, but their horizon matters. Short windows can miss destabilizing errors, while long trajectory losses can reward excessive damping or become poorly conditioned. Learned gyre experiments illustrate this training-window tradeoff ([Maddison, 2026][maddison2026]). Adjusted-state or statistical losses require the corresponding response methods above. The broader gap is a law whose physical constraints, embedded stability, distributional accuracy, and transfer across grids and climates are demonstrated together. Such transfer should remain an experimental claim with withheld regimes, rather than an expected consequence of differentiability.

### 4.8. Geometry, conservative remapping, and topology

Geometry controls enter cell volumes, face areas, pressure operators, transport diagnostics, and state initialization. Bathymetric adjoints already establish sensitivity on an admissible geometry family ([Losch and Heimbach, 2007][losch2007]). Conservative remapping is also established, with general implementations such as [ESMF][esmfremap]. Geometry optimization requires derivatives of the remapping weights and integration measures when they change with the control. Reusing weights computed on the original grid omits those dependencies.

Physical basin design and numerical grid design need different comparisons. Basin changes require an inventory convention and an account of newly connected water. Grid optimization needs a common physical reference and observations evaluated on common coordinates so that moving levels cannot improve the reported error simply by moving its measurement. Minimum layer thickness, mesh quality, and consistent tracer and energy transfers constrain the admissible family.

Opening a closed passage changes topology. Shape derivatives on a fixed wet-cell pattern cannot describe that discrete change. Continuous apertures or wet fractions provide a relaxation, while mixed discrete and continuous search, topology enumeration, or an outer discrete search with inner shape optimization are possible formulations. Each relaxed design must be realized and evaluated with the intended discrete geometry. The research gap is reliable optimization across connectivity changes with conservation, hydraulic fidelity, and adjusted or statistical response preserved. Existing smooth bathymetric sensitivity does not by itself demonstrate this composition.

The coupled questions in section 3.8 require these method families across component boundaries as well. Conservative coupling and differentiable exchange operators must connect ocean, atmosphere, and sea ice, with consistent budgets and uncertainty. Component-level derivative demonstrations supply building blocks ([Moses et al., 2026][moses2026]). They leave the response definition, conditioning, and physical validation of the complete coupled experiment to be established.

## 5. A proposed evaluation protocol for matrix experiments

We propose the following protocol for experiments that investigate a cell of the differentiable-ocean matrix. Its purpose is to establish what conclusion an experiment supports, including when an optimizer misses its target. The matrix row determines the scientific task and the column determines the response being evaluated. Every study specifies an experiment, verifies that response and its derivatives, evaluates the task-specific result, and reports the outcome with its scope.

The existing acceptance programs instantiate parts of this protocol with particular configurations, tolerances, and scientific targets. The protocol also applies to the stretch questions in section 3, which require their own experimental specifications. A threshold such as 10% overturning reduction defines one scientific question. Numerical tolerances must instead be chosen so that calculation error cannot plausibly account for the effect being claimed.

### 5.1. Specify the experiment before fitting or optimization

An experiment should begin with a specification that another group could use to reproduce the question. Table 3 gives the required fields. Preserving this specification prevents a different horizon, control budget, or diagnostic from silently replacing the intended experiment when a calculation becomes difficult.

| Field | What to specify |
| --- | --- |
| Question and matrix cell | One testable question, its task row, and its response column. State what result would support or contradict the proposed explanation. |
| Physical and numerical configuration | Domain, grid, timestep, enabled physics, boundary conditions, forcing, model version, and any deviations from the baseline formulation. |
| Controls and admissibility | Adjustable fields or coefficients, units, normalization, bounds, spatial and temporal resolution, and conservation or energy constraints. Define what a perturbation cost means. |
| Response and observations | Preparation, differentiated and fixed quantities, integration horizon or adjustment problem, seasonal phase, observation operator, and any event threshold and smoothing width. |
| Data and comparison | Calibration data or reference simulations, their errors, the baseline, and observations or regimes reserved for independent evaluation. Distinguish a synthetic recovery test from inference about the observed ocean. |
| Decision criteria | Scientific targets, scaled numerical tolerances, solver stopping rules, and required sampling precision. State how failed or unresolved checks limit the conclusion. |

Observation errors and numerical tolerances serve different purposes. For example, a 0.05 PW observational tolerance on heat transport does not justify a derivative calculation whose error permits an optimizer to cross that entire interval. Numerical error must be assessed relative to the diagnostic changes and decisions the experiment uses.

### 5.2. Verify the response required by the matrix column

First establish that the forward calculation produces the response specified in section 2. Table 4 lists the additional evidence for each column. These checks apply at the baseline and at any fitted or optimized state used in the conclusion.

| Response column | Required evidence |
| --- | --- |
| Local | Record the incoming state, forcing phase, and diagnostic timing. Hold the declared preparation fixed during differentiation. Verify that the chosen control enters the update being observed and distinguish an actual zero pathway from an omitted dependency. |
| Finite trajectory | Evaluate the entire declared horizon with the intended forcing and observation times. Check tracer and relevant energy budgets, numerical stability, and checkpoint replay when it is used. Assess timestep and spatial-resolution error to the extent needed for the claimed response. A short rollout cannot validate a longer one. |
| Stable equilibrium | Report a scaled full-state residual, including required timestepping histories. State the inventory and gauge constraints and demonstrate stability on the admissible tangent space. Check observations and sensitivities with tighter solve tolerances and changed starting states within the selected basin of attraction. Identify the branch being followed. |
| Adjusted seasonal cycle | Verify closure of the complete annual map at a fixed phase, its stability, and convergence of phase-resolved observations and sensitivities. Change preparation and increase the cycle-solve budget. Periodic forcing alone is insufficient evidence for an attracting annual cycle. |
| Climate statistics | Specify the stationary regime and calendar conditioning. Examine drift, changed initial states and phases, longer adjustment, and longer or larger samples. Report autocorrelation-aware uncertainty, effective sample size, and sensitivity to sampling choices. For multiple attractors, state whether results are conditional on one attractor or use specified occupancy weights. |

Budget checks include the forcing actually applied and the inventories actually represented by the numerical grid. Prescribed zero-integral fluxes do not establish conservation if a mask, remapping operation, or boundary treatment changes their application. Likewise, a small equilibrium residual does not establish sensitivity accuracy when the adjustment operator is poorly conditioned.

### 5.3. Verify the derivatives used to answer the question

Derivative validation should exercise the same control map, forward calculation, and observation operator used in the scientific experiment. Let \(G\) be its observation Jacobian, \(v\) an admissible control direction, and \(w\) an observation-space weight. Forward and reverse products should satisfy

\[
w^\mathsf T(Gv)=v^\mathsf T(G^\mathsf T w).
\]

Report the discrepancy and the normalization used to assess it. Choose directions that exercise every control family, including geometry or closure weights when present. A scalar objective should also be checked against ordinary forward perturbations,

\[
\nabla J(c)^\mathsf T v
\;\approx\;
\frac{J(c+\epsilon v)-J(c-\epsilon v)}{2\epsilon}.
\]

Use several perturbation sizes and require agreement at at least two resolved scales. For a smooth deterministic response, also examine whether the first-order Taylor remainder decreases quadratically over a resolved range. Use feasible one-sided tests at control boundaries. Record solver and floating-point error floors so that an unresolved comparison is not interpreted as either agreement or a disproved derivative.

Transpose agreement and forward differences test different properties. Two internally consistent derivative implementations can share an omitted dependency. Conversely, finite differences can be overwhelmed by solver error or sampling variability. Both forms of evidence are needed. Repeat the checks at the final candidate and at representative intermediate states when its physics or geometry changes. Test finite changes of the size actually used to establish that the local derivatives remain useful for the proposed update.

For climate statistics, ordinary forward comparisons must use independently evaluated perturbed climates, with uncertainty on their difference and a check of finite-perturbation bias. Increase sampling if the derivative signal is unresolved. Deterministic Taylor-order tests do not apply to noisy estimates. Agreement of a shadowing tangent and adjoint establishes their internal consistency, while agreement with a resolved full statistical response is a separate requirement.

### 5.4. Evaluate the scientific task required by the matrix row

After response and derivative verification, assess the result against the row-specific requirements in Table 5. Report solver convergence separately from the scientific target. A solver can converge to a solution that fits the data poorly, fails to transfer, or cannot meet a response constraint.

| Task row | Evidence needed for the scientific conclusion |
| --- | --- |
| Sensitivity and mechanisms | Express sensitivities in physical units and show the response to finite perturbations. Test a proposed mechanism through the relevant budgets or controlled forward experiments. A gradient map alone establishes neither a causal pathway nor the range of linear behavior. |
| State and forcing estimation | Report fit residuals relative to assumed errors, constrained and null control combinations, and the influence of priors. Test withheld observations, times, or starting seasons. Assess alternative solutions when uniqueness or recovery is claimed. |
| Physical-parameter calibration | Show the tradeoff among fitted diagnostics, physical admissibility, and performance on withheld circulation or hydrography. Examine whether the inferred coefficients compensate for forcing or discretization errors. A synthetic parameter recovery supports a narrower claim than calibration against independent observations. |
| Optimal perturbations | Report feasibility, constraint violations, cost, stationarity, and complementarity where applicable. First-order optimality conditions alone do not prove a local minimum. State the evidence for any local or global optimality claim, and test recovery after forcing removal if persistence is claimed. |
| Learning parameterizations | Use a reference calculated independently of the fitted law, with consistent forcing and conservative projection. Separate tendency fit, embedded-model stability, budget closure, and withheld response accuracy. If transfer without refitting is the question, preserve the fitted weights during evaluation. |
| Identifiability and observation design | Specify the prior, observation errors and correlations, candidate measurements, and sampling costs. Compare predicted uncertainty reduction with nonlinear forward or posterior calculations where warranted by the claim. Include redundancy and compare with the existing network or an explicit alternative design. |
| Geometry and discretization | Separate physical basin changes from numerical grid changes. Verify remapped inventories and geometry-dependent operators, and compare accuracy on common physical coordinates against an independent refined reference. Evaluate the realized discrete geometry forward when the design uses continuous openings or wet fractions. |

“Independent” refers to the source of the validation evidence. A withheld interval from the same model tests temporal transfer. A refined version of that model tests a numerical reference problem. Neither alone establishes robustness to a different physical formulation or agreement with the real ocean. The experiment should state which of these claims its evaluation addresses.

### 5.5. Worked example: mixing calibration over one year

Consider case 12, with the goal of removing a 0.5 K thermocline bias while keeping heat transport at 26°N within 0.05 PW of an independent target. The controls are log isopycnal diffusivity and wind amplitude, with the GM coefficient fixed.

The experiment first specifies the initial state, annual forcing, profile locations and depths, observational errors, and control bounds. It reserves the heat-transport target and profiles from another season for evaluation rather than using them to select the fit. The original model provides the baseline. The full-year forward calculation is then checked for the declared budgets and adequate numerical resolution.

Before fitting, tangent and adjoint products and forward perturbations are compared for both controls. The inverse solve reports profile misfit and convergence within the allowed control space. The same derivative checks are repeated at the selected fit. Finally, ordinary forward integrations evaluate the reserved transport and profiles. If fit selection is revised using those results, a new independent evaluation set is needed.

Several outcomes now have distinct meanings. A verified fit that fixes the profile but spoils heat transport reveals a calibration tradeoff. A fit that improves both while leaving the controls strongly correlated supports prediction more clearly than unique parameter recovery. Failure of the final derivative check leaves the gradient-based calibration claim unverified, even if its forward run looks plausible. This reporting follows the question rather than collapsing all three outcomes into a single pass or fail.

### 5.6. Report verification, convergence, and scientific outcome separately

Every experiment should publish a compact result record with three assessments.

1. **Response and derivative verification.** Which checks pass, fail, or remain unresolved, and over what configurations, control directions, horizons, and perturbation scales?
2. **Solve convergence.** Did adjustment, inversion, optimization, or sampling meet its declared stopping criteria? Include residuals and the cost of reaching them. A timeout or resource stop identifies an unfinished calculation at a stated budget.
3. **Scientific outcome.** Was the stated target met, not met by the evaluated candidates, excluded by a valid bound, or left undecided by uncertainty? State the strongest conclusion supported by that distinction.

A search that misses a 10% overturning target has not proved it unattainable. A bound over the entire admissible family can support that stronger statement, provided the bound and its assumptions are verified. Similarly, failure of an observation-design target can expose insufficient information under a specified prior and error model, while remaining conditional on that model.

Archive the experiment specification, code and input versions, initial and final controls, baseline and validation outputs, check values and tolerances, uncertainty estimates, and computational costs. Preserve failed and unresolved checks alongside successful ones. Any revised formulation or tolerance should be identified as a new specification with its reason recorded.

For the coupled questions in section 3.8, apply the protocol to the contributing matrix experiments and to the final coupled response. Verified ocean and atmosphere components do not automatically verify their composition. Claims about observational ambiguity or feedback attribution require the corresponding coupled counterfactual experiments and an explicit account of the model family searched.

## References

- Abernathey, R., Marshall, J., and Ferreira, D. (2011). [The dependence of Southern Ocean meridional overturning on wind stress][abernathey2011]. *Journal of Physical Oceanography*, 41, 2261–2278.
- Adcroft, A., Hill, C., and Marshall, J. (1997). [Representation of topography by shaved cells in a height coordinate ocean model][adcroft1997]. *Monthly Weather Review*, 125, 2293–2315.
- Armour, K. C., Bitz, C. M., and Roe, G. H. (2013). [Time-varying climate sensitivity from regional feedbacks][armour2013]. *Journal of Climate*, 26, 4518–4534.
- Bolton, T., and Zanna, L. (2019). [Applications of deep learning to ocean data inference and subgrid parameterization][bolton2019]. *Journal of Advances in Modeling Earth Systems*, 11, 376–399.
- Dijkstra, H. A., and Weijer, W. (2005). [Stability of the global ocean circulation: basic bifurcation diagrams][dijkstra2005]. *Journal of Physical Oceanography*, 35, 933–948.
- Forget, G., et al. (2015). [ECCO version 4: an integrated framework for non-linear inverse modeling and global ocean state estimation][forget2015]. *Geoscientific Model Development*, 8, 3071–3104.
- Forget, G., Ferreira, D., and Liang, X. (2015). [On the observability of turbulent transport rates by Argo: supporting evidence from an inversion experiment][forgetmix2015]. *Ocean Science*, 11, 839–853.
- Frezat, H., et al. (2022). [A posteriori learning for quasi-geostrophic turbulence parametrization][frezat2022]. *Journal of Advances in Modeling Earth Systems*, 14, e2022MS003124.
- Gent, P. R., and McWilliams, J. C. (1990). [Isopycnal mixing in ocean circulation models][gent1990]. *Journal of Physical Oceanography*, 20, 150–155.
- Gnanadesikan, A. (1999). [A simple predictive model for the structure of the oceanic pycnocline][gnanadesikan1999]. *Science*, 283, 2077–2079.
- Griffies, S. M., Pacanowski, R. C., and Hallberg, R. W. (2000). [Spurious diapycnal mixing associated with advection in a z-coordinate ocean model][griffies2000]. *Monthly Weather Review*, 128, 538–564.
- Groeskamp, S., Sloyan, B. M., Zika, J. D., and McDougall, T. J. (2017). [Mixing inferred from an ocean climatology and surface fluxes][groeskamp2017]. *Journal of Physical Oceanography*, 47, 667–687.
- Häfner, D., et al. (2018). [Veros v0.1: a fast and versatile ocean simulator in pure Python][hafner2018]. *Geoscientific Model Development*, 11, 3299–3312.
- Heimbach, P., Hill, C., and Giering, R. (2005). [An efficient exact adjoint of the parallel MIT General Circulation Model, generated via automatic differentiation][heimbach2005]. *Future Generation Computer Systems*, 21, 1356–1371.
- Jayne, S. R., and Marotzke, J. (2001). [The dynamics of ocean heat transport variability][jayne2001]. *Reviews of Geophysics*, 39, 385–411.
- Johnson, H. L., and Marshall, D. P. (2002). [A theory for the surface Atlantic response to thermohaline variability][johnson2002]. *Journal of Physical Oceanography*, 32, 1121–1132.
- Kalmikov, A. G., and Heimbach, P. (2014). [A Hessian-based method for uncertainty quantification in global ocean state estimation][kalmikov2014]. *SIAM Journal on Scientific Computing*, 36, S267–S295.
- Khatiwala, S. (2008). [Fast dynamical spin-up of ocean general circulation models using Newton–Krylov methods][khatiwala2008]. *Ocean Modelling*, 21, 97–105.
- Kochkov, D., et al. (2024). [Neural general circulation models for weather and climate][kochkov2024]. *Nature*, 632, 1060–1066.
- Large, W. G., McWilliams, J. C., and Doney, S. C. (1994). [Oceanic vertical mixing: a review and a model with a nonlocal boundary layer parameterization][large1994]. *Reviews of Geophysics*, 32, 363–403.
- Lea, D. J., Allen, M. R., and Haine, T. W. N. (2000). [Sensitivity analysis of the climate of a chaotic system][lea2000]. *Tellus A*, 52, 523–532.
- Lohmann, J., et al. (2024). [Multistability and intermediate tipping of the Atlantic Ocean circulation][lohmann2024]. *Science Advances*, 10, eadi4253.
- Loose, N., and Heimbach, P. (2021). [Leveraging uncertainty quantification to design ocean climate observing systems][loose2021]. *Journal of Advances in Modeling Earth Systems*, 13, e2020MS002386.
- Losch, M., and Heimbach, P. (2007). [Adjoint sensitivity of an ocean general circulation model to bottom topography][losch2007]. *Journal of Physical Oceanography*, 37, 377–393.
- Lozier, M. S., et al. (2019). [A sea change in our view of overturning in the subpolar North Atlantic][lozier2019]. *Science*, 363, 516–521.
- Maddison, J. R. (2026). [Online learning in idealized ocean gyres][maddison2026]. *Journal of Advances in Modeling Earth Systems*, 18, e2024MS004883.
- Marotzke, J., et al. (1999). [Construction of the adjoint MIT ocean general circulation model and application to Atlantic heat transport sensitivity][marotzke1999]. *Journal of Geophysical Research: Oceans*, 104, 29529–29547.
- Meunier, E., Ouala, S., Frezat, H., Le Sommer, J., and Fablet, R. (2025). [Towards fully differentiable neural ocean model with Veros][meunier2025]. Workshop paper and arXiv:2511.17427.
- Moore, A. M., et al. (2011). [The Regional Ocean Modeling System (ROMS) 4-dimensional variational data assimilation systems. Part III: observation impact and observation sensitivity in the California Current System][moore2011]. *Progress in Oceanography*, 91, 74–94.
- Moses, W. S., et al. (2026). [DJ4Earth: differentiable, and performance-portable Earth system modeling via program transformations][moses2026]. *Journal of Advances in Modeling Earth Systems*, 18, e2025MS005615.
- Mu, M., Sun, L., and Dijkstra, H. A. (2004). [The sensitivity and stability of the ocean's thermohaline circulation to finite-amplitude perturbations][mu2004]. *Journal of Physical Oceanography*, 34, 2305–2315.
- Ni, A. (2021). [Approximating linear response by nonintrusive shadowing algorithms][ni2021]. *SIAM Journal on Numerical Analysis*, 59, 2843–2865.
- Ni, A. (2023). [Fast adjoint algorithm for linear responses of hyperbolic chaos][ni2023]. *SIAM Journal on Applied Dynamical Systems*, 22, 2792–2824.
- Ni, A., and Talnikar, C. (2019). [Adjoint sensitivity analysis on chaotic dynamical systems by Non-Intrusive Least Squares Adjoint Shadowing (NILSAS)][ni2019]. *Journal of Computational Physics*, 395, 690–709.
- Ni, A., and Wang, Q. (2017). [Sensitivity analysis on chaotic dynamical systems by Non-Intrusive Least Squares Shadowing (NILSS)][ni2017]. *Journal of Computational Physics*, 347, 56–77.
- Ragone, F., Wouters, J., and Bouchet, F. (2018). [Computation of extreme heat waves in climate models using a large deviation algorithm][ragone2018]. *Proceedings of the National Academy of Sciences*, 115, 24–29.
- Redi, M. H. (1982). [Oceanic isopycnal mixing by coordinate rotation][redi1982]. *Journal of Physical Oceanography*, 12, 1154–1158.
- Rose, B. E. J., et al. (2014). [The dependence of transient climate sensitivity and radiative feedbacks on the spatial pattern of ocean heat uptake][rose2014]. *Geophysical Research Letters*, 41, 1071–1078.
- Sane, A., Reichl, B. G., Adcroft, A., and Zanna, L. (2023). [Parameterizing vertical mixing coefficients in the ocean surface boundary layer using neural networks][sane2023]. *Journal of Advances in Modeling Earth Systems*, 15, e2023MS003890.
- Schneider, T., Lan, S., Stuart, A., and Teixeira, J. (2017). [Earth system modeling 2.0: a blueprint for models that learn from observations and targeted high-resolution simulations][schneider2017]. *Geophysical Research Letters*, 44, 12396–12417.
- Śliwiak, A. A., and Wang, Q. (2022). [Space-split algorithm for sensitivity analysis of discrete chaotic systems with multidimensional unstable manifolds][sliwiak2022]. *SIAM Journal on Scientific Computing*, 44, A3290–A3316.
- Sévellec, F., and Fedorov, A. V. (2013). [The leading, interdecadal eigenmode of the Atlantic meridional overturning circulation in a realistic ocean model][sevellec2013]. *Journal of Climate*, 26, 2160–2183.
- Stammer, D., et al. (2004). [Estimating air–sea fluxes of heat, freshwater, and momentum through global ocean data assimilation][stammer2004]. *Journal of Geophysical Research: Oceans*, 109, C05023.
- Wagner, G. L., et al. (2025). [Formulation and calibration of CATKE, a one-equation parameterization for microscale ocean mixing][wagner2025]. *Journal of Advances in Modeling Earth Systems*, 17, e2024MS004522.
- Waterhouse, A. F., et al. (2014). [Global patterns of diapycnal mixing from measurements of the turbulent dissipation rate][waterhouse2014]. *Journal of Physical Oceanography*, 44, 1854–1872.
- Whitehead, J. A. (1998). [Topographic control of oceanic flows in deep passages and straits][whitehead1998]. *Reviews of Geophysics*, 36, 423–440.
- Winton, M., Takahashi, K., and Held, I. M. (2010). [Importance of ocean heat uptake efficacy to transient climate change][winton2010]. *Journal of Climate*, 23, 2333–2344.
- Zanna, L., Heimbach, P., Moore, A. M., and Tziperman, E. (2010). [The role of ocean dynamics in the optimal growth of tropical SST anomalies][zanna2010]. *Journal of Physical Oceanography*, 40, 983–1003.
- Zanna, L., Heimbach, P., Moore, A. M., and Tziperman, E. (2011). [Optimal excitation of interannual Atlantic meridional overturning circulation variability][zanna2011]. *Journal of Climate*, 24, 413–427.

[abernathey2011]: https://doi.org/10.1175/JPO-D-11-023.1
[adcroft1997]: https://doi.org/10.1175/1520-0493%281997%29125%3C2293%3AROTBSC%3E2.0.CO%3B2
[armour2013]: https://doi.org/10.1175/JCLI-D-12-00544.1
[bolton2019]: https://doi.org/10.1029/2018MS001472
[dijkstra2005]: https://doi.org/10.1175/JPO2726.1
[esmfremap]: https://earthsystemmodeling.org/regrid/
[forget2015]: https://doi.org/10.5194/gmd-8-3071-2015
[forgetmix2015]: https://doi.org/10.5194/os-11-839-2015
[frezat2022]: https://doi.org/10.1029/2022MS003124
[gent1990]: https://doi.org/10.1175/1520-0485%281990%29020%3C0150%3AIMIOCM%3E2.0.CO%3B2
[gnanadesikan1999]: https://doi.org/10.1126/science.283.5410.2077
[griffies2000]: https://doi.org/10.1175/1520-0493%282000%29128%3C0538%3ASDMAWA%3E2.0.CO%3B2
[groeskamp2017]: https://doi.org/10.1175/JPO-D-16-0125.1
[hafner2018]: https://doi.org/10.5194/gmd-11-3299-2018
[heimbach2005]: https://doi.org/10.1016/j.future.2004.11.010
[jayne2001]: https://doi.org/10.1029/2000RG000084
[jaxsolve]: https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html
[johnson2002]: https://doi.org/10.1175/1520-0485%282002%29032%3C1121%3AATFTSA%3E2.0.CO%3B2
[kalmikov2014]: https://doi.org/10.1137/130925311
[khatiwala2008]: https://doi.org/10.1016/j.ocemod.2007.12.001
[kochkov2024]: https://doi.org/10.1038/s41586-024-07744-y
[large1994]: https://doi.org/10.1029/94RG01872
[lea2000]: https://doi.org/10.1034/j.1600-0870.2000.01137.x
[lohmann2024]: https://doi.org/10.1126/sciadv.adi4253
[loose2021]: https://doi.org/10.1029/2020MS002386
[losch2007]: https://doi.org/10.1175/JPO3017.1
[lozier2019]: https://doi.org/10.1126/science.aau6592
[maddison2026]: https://doi.org/10.1029/2024MS004883
[marotzke1999]: https://doi.org/10.1029/1999JC900236
[meunier2025]: https://arxiv.org/abs/2511.17427
[moore2011]: https://doi.org/10.1016/j.pocean.2011.05.005
[moses2026]: https://doi.org/10.1029/2025MS005615
[mu2004]: https://doi.org/10.1175/1520-0485%282004%29034%3C2305%3ATSASOT%3E2.0.CO%3B2
[ni2017]: https://doi.org/10.1016/j.jcp.2017.06.033
[ni2019]: https://doi.org/10.1016/j.jcp.2019.06.035
[ni2021]: https://doi.org/10.1137/20M1388255
[ni2023]: https://doi.org/10.1137/22M1522383
[petscsnes]: https://petsc.org/release/manual/snes/
[petsctao]: https://petsc.org/release/manual/tao/
[petscts]: https://petsc.org/release/manual/ts/
[ragone2018]: https://doi.org/10.1073/pnas.1712645115
[redi1982]: https://doi.org/10.1175/1520-0485%281982%29012%3C1154%3AOIMBCR%3E2.0.CO%3B2
[rose2014]: https://doi.org/10.1002/2013GL058955
[sane2023]: https://doi.org/10.1029/2023MS003890
[schneider2017]: https://doi.org/10.1002/2017GL076101
[sliwiak2022]: https://doi.org/10.1137/21M1452135
[sevellec2013]: https://doi.org/10.1175/JCLI-D-11-00023.1
[stammer2004]: https://doi.org/10.1029/2003JC002082
[wagner2025]: https://doi.org/10.1029/2024MS004522
[waterhouse2014]: https://doi.org/10.1175/JPO-D-13-0104.1
[whitehead1998]: https://doi.org/10.1029/98RG01014
[winton2010]: https://doi.org/10.1175/2009JCLI3139.1
[zanna2010]: https://doi.org/10.1175/2009JPO4196.1
[zanna2011]: https://doi.org/10.1175/2010JCLI3610.1
