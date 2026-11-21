* Fit the Bernoulli ("superexponential") diffusion of Roodman (2020), "Modeling the Human Trajectory", to exp(frontier ECI)
* Run from the project root (freqci/): do "src/frontier_feller.do"
* Requires asdf (net install asdf, from(https://raw.github.com/droodman/asdf/v0.1.2))
*
* Model: Y = X^gamma with X a Feller diffusion; equivalently dY = (s Y^(1+B) + delta Y) dt + sigma Y^(1+B/2) dW.
* With z = ln Y:  dz = [(s - sigma^2/2) e^(Bz) + delta] dt + sigma e^(Bz/2) dW
*   B = 0 (the limit gamma -> +/-infinity): dz = (alpha + beta z) dt + sigma dW; with beta = 0, Brownian motion with drift (asdf's "gbm" model for Y)
*   B < 0: variance falls as z rises, and the drift tends to delta
*   B > 0: drift and variance rise with the level of z; z reaches infinity in finite time ("take-off")
* An affine change of the ECI scale, ECI -> c + d*ECI, maps the model into itself (B -> B/d), so the scale convention does not matter.
*
* Data points: the frontier models of data/frontier_models.csv (OpenAI, Anthropic, Google) that are in Epoch's sample.
* Each one's predecessor is the same company's previous frontier model; each company's first model serves only as a starting value.
* When a company released two frontier models on one day, the higher-scoring is kept (the model needs a positive time gap).
*
* Two samples: all such links, and the reasoning era (links that start on or after 12 Sep 2024, the break date of o1_break.py).
* Standard errors: from ML, and with the uncertainty of the ECI estimates added (see Analyze below).
*
* Input:  output/betabinom/model_tbl_betabinom.csv (eci_flf = floored fractional logit ECI, model level, Epoch's sample)
*         output/betabinom/eci_flf_cov.csv (joint covariance of those ECIs; both written by "My ECI betabinom.py")
*         data/frontier_models.csv (the frontier marker, and each model's maker)
* Output: output/feller/frontier_series.csv, feller_estimates.csv, frontier_feller.log;
*         output/figures/feller_frontier.png, feller_paths_<company>.png, feller_paths_era_<company>.png, feller_median_next_year.png

clear all
cap mkdir "output/feller"
cap log close
log using "output/feller/frontier_feller.log", replace text
set seed 902381476

scalar ECI0 = 100  // z = (ECI - ECI0) / ECIscale; any choice gives the same fit
scalar ECIscale = 10

*
* Fit the Bernoulli diffusion to Y over time variable year, from several starting points; keep the best converged fit, stored as `name'.
* Then fit Brownian motion with drift in ln Y (B = 0), stored as `name'_bm.
* asdf takes each observation's starting value from the previous row, whether or not that row is in the sample. So the data must be
* sorted by company and date, and the if clause must exclude each company's first observation.
*
cap program drop FitFeller
program define FitFeller
  syntax [if], name(string)
  tempname ll init
  scalar `ll' = .
  * Starts with gamma < 0 (B > 0) and gamma > 0 (B < 0): the optimizer cannot cross between them, since B = 0 is gamma = +/-infinity.
  * And both boundary types for X: absorbing (reflect(0), which requires nu <= 0) and reflecting (reflect(1), nu > -1; with nu >= 0, X never reaches 0)
  forvalues reflect=0/1 {
    if `reflect' local starts -3,0,1,-3 -3,0,5,3 -7.5,-.1,80,-40
            else local starts 0,0,-1,-1 -5,-.4,-3,-1.6 -6,0,-2,-1 -4,.5,-50,4 -5.5,.5,-120,6 -8,.3,-900,16
    foreach start in `starts' {
      mat `init' = `start'
      cap asdf Y year `if', model(bernoudiff) reflect(`reflect') from(`init') iter(150) nolog
      if !_rc & e(converged)==1 & (e(ll) > `ll' | `ll'==.) {
        scalar `ll' = e(ll)
        est store `name'
      }
    }
  }
  if `ll'==. {
    di as err "`name': the Bernoulli diffusion did not converge from any starting point"
    exit 430
  }
  qui asdf Y year `if', model(gbm) reflect(0) nolog
  est store `name'_bm
  est restore `name'
  asdf
  di "reflect = " e(reflect)
end

*
* Derived quantities, in units of ECI points and years, from stored estimates `name'; stored as `name'_derived
*
cap program drop Derived
program define Derived
  syntax, name(string)
  est restore `name'
  tempname zf
  scalar `zf' = ln(e(depvarf))  // highest level in the sample
  local driftz exp([/lna])*[/gamma]*[/nu] * exp(-(@)/[/gamma]) + [/b]*[/gamma]  // drift of z at z = @: (s - sigma^2/2) e^(Bz) + delta
  local sdz sqrt(2)*exp([/lna]/2)*abs([/gamma]) * exp(-(@)/(2*[/gamma]))         // SD of z per sqrt(year) at z = @
  foreach eci in 125 150 `=ECI0+ECIscale*`zf'' {
    local z = (`eci' - ECI0) / ECIscale
    local e = round(`eci')
    local nl `nl' (drift`e': ECIscale * (`=subinstr("`driftz'", "@", "`z'", .)')) (sd`e': ECIscale * (`=subinstr("`sdz'", "@", "`z'", .)'))
  }
  * the model in ECI units:  drift(ECI) = delta + k exp(B (ECI - ECI0)),  SD(ECI) = sd0 exp(B (ECI - ECI0) / 2)
  local k ECIscale * exp([/lna])*[/gamma]*[/nu]
  local delta [/b] * [/gamma] * ECIscale
  if [/b] * [/nu] < 0 local nl `nl' (zerodrift: ECI0 - ECIscale * [/gamma] * ln(-[/b] / (exp([/lna]) * [/nu])))  // delta and k of opposite sign: the ECI at which drift is 0
  qui nlcom (B: -1 / [/gamma] / ECIscale) (delta: `delta') (k: `k') (sd0: ECIscale * sqrt(2)*exp([/lna]/2)*abs([/gamma])) `nl', post
  est store `name'_derived
end

*
* Median take-off date for each company, from its latest frontier model: the date by which z has reached infinity with probability 1/2
* (formula from asdfSuperNL.ado). Defined only when B > 0 and X can reach 0 (gamma < 0, nu <= 0). Stored as `name'_takeoff.
*
cap program drop Takeoff
program define Takeoff
  syntax, name(string)
  est restore `name'
  cap est drop `name'_takeoff
  if !([/gamma] < 0 & [/nu] <= 0) exit
  foreach company in OpenAI Anthropic Google {
    sum year if company=="`company'", meanonly
    local t = r(max)
    sum z if company=="`company'" & year==r(max), meanonly
    local T0 exp(`=r(mean)'/[/gamma]) / exp([/lna]) / invgammap(-[/nu], .5)
    local nl `nl' (takeoff_`company': `t' + cond([/b], -ln1m([/b] * `T0') / [/b], `T0'))
  }
  qui nlcom `nl', post
  est store `name'_takeoff
end

* replace e(V) of the active estimates with matrix `1'
cap program drop RepostV
program define RepostV, eclass
  tempname V
  mat `V' = `1'
  local names: colfullnames e(V)
  mat colnames `V' = `names'
  mat rownames `V' = `names'
  ereturn repost V = `V'
end

*
* Fit and report for the observations marked by `sample' (1 = a frontier model whose predecessor, the previous row, starts its link).
* Standard errors are reported twice: from ML, and with the uncertainty of the ECI estimates added.
*   The fit takes the ECIs as data. To first order, estimation error in them with covariance V adds J V J' to the covariance of the
*   estimates, where J = d(estimates)/d(ECIs) is found by central differences: each ECI is moved +/-h and the model refitted.
*     covariance = ML covariance + J V J'
*   This is conservative. The ML covariance is computed as if every observed change between releases were a move of the diffusion, so it
*   already reflects some of the ECI error. In the two-stage fit of o1_break.py that part is exactly the diagonal of V, and only the
*   off-diagonal of V is added. That does not carry over: here J (V - diag V) J' is negative (the errors of successive models are
*   positively correlated and largely cancel in the changes) and larger than the ML variances of b and gamma, which gives negative
*   variances. So the ML covariance does not contain J diag(V) J', and the whole of J V J' is added instead. The pieces are printed.
* Stores `name' (ML), `name'_cov (same estimates, augmented covariance), `name'_bm, `name'_B0, and _derived and _takeoff versions.
*
cap program drop Analyze
program define Analyze
  syntax, name(string) sample(varname) post(string)
  di _n as res "{hline}" _n "Sample: `name'" _n "{hline}"
  FitFeller if `sample', name(`name')
  tempname ll ll_bm ll_B0 b0 V0 J Vaug bp bm
  scalar `ll' = e(ll)
  local reflect = e(reflect)
  mat `b0' = e(b)
  mat `V0' = e(V)

  * J: one column per row of the data; zero for models that are neither in the sample nor the predecessor of one that is
  tempvar involved
  gen byte `involved' = `sample' | (`sample'[_n+1]==1 & company==company[_n+1])
  local h .1  // ECI points
  mat `J' = J(4, _N, 0)
  forvalues i=1/`=_N' {
    if `involved'[`i'] {
      foreach s in p m {
        qui replace Y = exp((eci `=cond("`s'"=="p", "+", "-")' `h' - ECI0) / ECIscale) in `i'
        qui asdf Y year if `sample', model(bernoudiff) reflect(`reflect') from(`b0') iter(100) nolog tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-10)
        if e(converged) != 1 di as err "refit for the derivative with respect to the ECI of " model[`i'] " did not converge"
        mat `b`s'' = e(b)
      }
      qui replace Y = exp(z) in `i'
      mat `J'[1, `i'] = (`bp' - `bm')' / (2 * `h')
    }
  }
  mata: st_matrix("`Vaug'", makesymmetric(st_matrix("`V0'") + st_matrix("`J'") * ECIcov * st_matrix("`J'")'))
  * sizes of the pieces, as standard errors of lna, b, nu, gamma
  mat `name'_J = `J'
  mata: J = st_matrix("`J'"); D = diag(diagonal(ECIcov))
  mata: printf("SEs of lna, b, nu, gamma, from ML:"); sqrt(diagonal(st_matrix("`V0'")))'
  mata: printf("from ECI error alone, J V J':"); sqrt(diagonal(J * ECIcov * J'))'
  mata: printf("from ECI error if independent across models, J diag(V) J':"); sqrt(diagonal(J * D * J'))'
  mata: printf("diagonal of J (V - diag V) J' (variances, can be negative):"); diagonal(J * (ECIcov - D) * J')'
  mata: st_matrix("`name'_Jse", J :* sqrt(diagonal(ECIcov))')  // change in each parameter from a 1-SE rise in each model's ECI
  est restore `name'
  RepostV `Vaug'
  est store `name'_cov

  * the B = 0 member of the family: as gamma -> +/-infinity with b fixed, the model tends to dz = (alpha + beta z) dt + sigma dW, with beta = b.
  * Brownian motion with drift is the case beta = 0. Fitted by ML from its Gaussian transition density; "- z" makes it the log likelihood of Y.
  qui mlexp (lnnormalden(z, z0*exp({beta}*dt) + {alpha}/{beta}*(exp({beta}*dt)-1), exp({lnsig})*sqrt((exp(2*{beta}*dt)-1)/(2*{beta}))) - z) if `sample', from(beta=.2 alpha=.3 lnsig=-1) nolog
  est store `name'_B0
  scalar `ll_B0' = e(ll)
  est restore `name'_bm
  scalar `ll_bm' = e(ll)

  foreach v in "" _cov {
    Derived, name(`name'`v')
    Takeoff, name(`name'`v')
  }

  * report
  est restore `name'
  di _n "`name': " e(N) " links; log likelihood: diffusion " %9.4f `ll' ", B = 0 " %9.4f `ll_B0' ", Brownian motion with drift " %9.4f `ll_bm'
  di "LR test of B = 0 (1 d.f.): chi2 = " %6.3f 2*(`ll'-`ll_B0') ", p = " %6.4f chi2tail(1, 2*(`ll'-`ll_B0'))
  di "LR test of beta = 0 within B = 0 (1 d.f.): chi2 = " %6.3f 2*(`ll_B0'-`ll_bm') ", p = " %6.4f chi2tail(1, 2*(`ll_B0'-`ll_bm'))
  di "LR test of Brownian motion with drift (2 d.f.): chi2 = " %6.3f 2*(`ll'-`ll_bm') ", p = " %6.4f chi2tail(2, 2*(`ll'-`ll_bm'))
  di _n "Standard errors: from ML, and with the uncertainty of the ECI estimates added (ML + J V J')"
  di %-20s "" %12s "estimate" %12s "SE, ML" %12s "SE, + ECI"
  foreach set in "" _derived _takeoff {
    cap est restore `name'`set'
    if !_rc {
      if "`set'"=="" local params lna b nu gamma
                else local params: colnames e(b)
      local eq = cond("`set'"=="", "/", "")  // the four estimated parameters are equations: _b[/lna], ...
      foreach p of local params {
        est restore `name'`set'
        local est = _b[`eq'`p']
        local se = _se[`eq'`p']
        est restore `name'_cov`set'
        di %-20s "`p'" %12.4f `est' %12.4f `se' %12.4f _se[`eq'`p']
        post `post' ("`name'") ("`p'") (`est') (`se') (_se[`eq'`p'])
      }
    }
  }
  cap est restore `name'_takeoff
  if _rc di "No take-off: B <= 0 or X cannot reach 0"
  else {
    foreach company in OpenAI Anthropic Google {
      sum year if company=="`company'", meanonly
      qui levelsof model if company=="`company'" & year==r(max), local(latest) clean
      di "Median take-off, `company', from `latest': " %td td(1jan2023) + (_b[takeoff_`company'] - 2023) * 365.25
    }
  }
  est restore `name'
  post `post' ("`name'") ("N") (e(N)) (.) (.)
  post `post' ("`name'") ("ll") (`ll') (.) (.)
  post `post' ("`name'") ("ll_B0") (`ll_B0') (.) (.)
  post `post' ("`name'") ("ll_bm") (`ll_bm') (.) (.)
  est restore `name'_B0
  post `post' ("`name'") ("beta_B0") (_b[/beta]) (_se[/beta]) (.)
  est restore `name'
end

*
* Data
*
import delimited "data/frontier_models.csv", clear varnames(1)
gen company = cond(strpos(maker, "Google"), "Google", maker)
keep model company
tempfile frontier
save `frontier'

import delimited "output/betabinom/model_tbl_betabinom.csv", clear varnames(1) asdouble  // (without asdouble the ECIs are stored in single precision)
merge 1:1 model using `frontier', keep(match using)
list model if _merge==2, noobs  // frontier models not in Epoch's sample
keep if _merge==3
gen t = date(releasedate, "YMD")
format %td t
gsort company t -eci_flf
by company t: keep if _n==1  // one model per company per day: the highest-scoring
keep model company t eci_flf se_flf n_benchmarks
ren (eci_flf se_flf) (eci se)
gen double year = 2023 + (t - td(1jan2023)) / 365.25
gen double z = (eci - ECI0) / ECIscale
gen double Y = exp(z)

sort company year
by company: gen byte first = _n==1  // no predecessor: starting value only
by company: gen predecessor = model[_n-1]
by company: gen gap_days = t - t[_n-1]
by company: gen eci_gain = eci - eci[_n-1]
list company model t eci se predecessor gap_days eci_gain, sepby(company) noobs
export delimited company model t eci se n_benchmarks predecessor gap_days eci_gain using "output/feller/frontier_series.csv", replace datafmt

by company: gen double z0 = z[_n-1]
by company: gen double dt = year - year[_n-1]

* samples. All: every frontier model with a predecessor. Reasoning era: models released from BREAK, the break date of o1_break.py
* (o1-preview, 12 Sep 2024); each company's first model from that date serves only as a starting value
scalar BREAK = td(12sep2024)
gen byte all = !first
by company: gen byte era = t >= BREAK & t[_n-1] >= BREAK & _n > 1
tab company all
tab company era

* covariance of the ECI estimates, for the models in memory, in their order here
frame create cov
frame cov {
  import delimited "output/betabinom/eci_flf_cov.csv", clear varnames(1)
  gen long pos = _n
  mata: ECIcovall = st_data(., 2..(st_nvar()-1))
  keep model pos
}
frlink 1:1 model, frame(cov)
frget pos, from(cov)
assert pos < .
mata: pos = st_data(., "pos"); ECIcov = ECIcovall[pos, pos]
mata: assert(max(abs(sqrt(diagonal(ECIcov)) - st_data(., "se"))) < 1e-6)  // agrees with the standard errors in model_tbl_betabinom.csv
frame drop cov
drop cov pos

*
* Fits
*
tempname post
postfile `post' str12 sample str20 param double(est se se_eci) using "output/feller/feller_estimates", replace
Analyze, name(main) sample(all) post(`post')
Analyze, name(era) sample(era) post(`post')
postclose `post'
preserve
use "output/feller/feller_estimates", clear
export delimited using "output/feller/feller_estimates.csv", replace
restore
erase "output/feller/feller_estimates.dta"

* check invariance to the ECI scale (all-sample fit): same data with z' = (ECI - 130) / 20. B per ECI point should not change;
* log likelihoods should differ only by the Jacobian of Y -> Y': sum of ln(dY'/dY) = sum of (z' - z) - N ln 2
preserve
gen double dz = (eci - 130) / 20 - z
sum dz if all, meanonly
scalar sumdz = r(sum)
replace Y = exp((eci - 130) / 20)
est restore main
di "All-sample fit: B per ECI point = " -1/[/gamma]/ECIscale ", log likelihood = " e(ll)
mat init = [/lna] - (130 - ECI0) / ECIscale / [/gamma], [/b], [/nu], [/gamma] * ECIscale / 20  // the main estimates, mapped to the new scale
qui asdf Y year if all, model(bernoudiff) reflect(`=e(reflect)') from(init) iter(300) nolog
di "Rescaled:       B per ECI point = " -1/[/gamma]/20 ", adjusted log likelihood = " e(ll) + sumdz - e(N)*ln(20/ECIscale)
restore

*
* Figure: median path over the next year from the latest frontier model, under the all-links and the reasoning-era fits
* (medians of 20,000 simulated paths at the point estimates; a median that has reached infinity is not drawn)
*
sum year, meanonly
local t0 = r(max)
sum Y if year==r(max), meanonly
local Y0 = r(mean)
sum eci if year==`t0', meanonly
local eci0 = r(mean)
qui levelsof model if year==`t0', local(latest) clean
foreach fit in main era {
  est restore `fit'
  mata sim = asdfSimPaths(1, 122, 10, 20000, `Y0', `t0', 2, 0, 0, asdfSimbernoudiff(), 0)  // 1 year, 122 points kept, 10 steps per point
  mata simt = *sim[1]; med_`fit' = st_numscalar("ECI0") :+ st_numscalar("ECIscale") * ln(*sim[4])
}
frame create nextyear
frame nextyear {
  getmata year=simt med_main med_era
  foreach fit in main era {
    gen long n = _n if med_`fit' < .
    sum n, meanonly
    gen lab_`fit' = cond("`fit'"=="main", "All links", "Reasoning era") if _n==r(max)
    drop n
  }
  list year med_main med_era if inlist(_n, 1, 31, 62, 92, 123), noobs clean
  cap graph set window fontface "LM Roman 10"
  twoway line med_main year, lcolor(stc1) || line med_era year, lcolor(stc2) ///
      || scatter med_main year if lab_main != "", msymbol(none) mlabel(lab_main) mlabcolor(stc1) mlabpos(3) ///
      || scatter med_era year if lab_era != "", msymbol(none) mlabel(lab_era) mlabcolor(stc2) mlabpos(3) ///
      || scatteri `eci0' `t0' "`latest'", mcolor(gs4) msize(small) mlabcolor(gs4) mlabpos(6) mlabsize(small) ///
      xlabel(2027 "Jan 2027" 2027.25 "Apr 2027" 2027.5 "Jul 2027" 2027.75 "Oct 2027") xscale(range(`=`t0'-.03' `=`t0'+1.2')) ///
      ylabel(, angle(hor)) xtitle("") ytitle("ECI (floored fractional logit)") legend(off) ///
      title("Median path from `latest' under the two fits", size(medium)) xsize(9) ysize(5.5) name(feller_median_next_year, replace)
  graph export "output/figures/feller_median_next_year.png", width(2700) replace
}
frame drop nextyear

*
* Figures, one per company, for fit `fit' and its sample: each frontier model that is in a link of the sample, and the median and
* 5th-95th percentile range of paths of the fitted diffusion from it to the release date of the company's next one
* (quantiles of 20,000 simulated paths at the point estimates, sampled every 3 days or less).
* Points: models. Line: median path. Shading: 5th-95th percentiles. (No legend on the figures.)
* Files: output/figures/feller_paths`suffix'_<company>.png
*
cap program drop PathFigures
program define PathFigures
  syntax, fit(string) sample(varname) [suffix(string) note(string)]
  est restore `fit'
  frame copy default bycompany, replace
  frame change bycompany
  by company: gen byte starts = `sample'[_n+1]==1  // this model starts a link of the sample
  keep if `sample' | starts
  by company: gen double gap = year[_n+1] - year if starts
  by company: gen byte pos = cond(_n > 1 & _n < _N & eci > eci[_n-1] & eci > eci[_n+1], 10, 4)  // labels run down and to the right from each point; at a local peak, the label ends at the point instead
  gen long id = _n
  mata P = J(0, 5, .)
  forvalues i=1/`=_N' {
    if gap[`i'] < . {
      local n = max(2, ceil(gap[`i'] * 365.25 / 3))
      mata sim = asdfSimPaths(`=gap[`i']', `n', 6, 20000, `=Y[`i']', `=year[`i']', 20, 0, 0, asdfSimbernoudiff(), 0)  // time span, points kept, steps per point, paths, Y0, t0, quantiles (20: 5th, 10th, ..., 95th percentiles)
      mata P = P \ (J(`n'+1, 1, `i'), *sim[1], st_numscalar("ECI0") :+ st_numscalar("ECIscale") * ln((*sim[4])[, (1,10,19)])) \ (`i', ., ., ., .)  // 5th percentile, median, 95th; missing row: break in the plotted line
    }
  }
  frame create paths
  frame paths {
    getmata (id year eci_lo eci_med eci_hi) = P
    frlink m:1 id, frame(bycompany)
    frget company, from(bycompany)
    tempfile paths
    save `paths'
  }
  frame drop paths
  append using `paths', gen(path)
  cap graph set window fontface "LM Roman 10"
  foreach company in OpenAI Anthropic Google {
    twoway rarea eci_lo eci_hi year if path & company=="`company'", cmissing(n) color(stc1%20) lwidth(none) ///
        || line eci_med year if path & company=="`company'", cmissing(n) lcolor(stc1) lwidth(medthin) ///
        || scatter eci year if !path & company=="`company'", mcolor(stc2) msize(small) mlabel(model) mlabvposition(pos) mlabangle(-40) mlabsize(vsmall) mlabcolor(gs4) mlabgap(*.5) ///
        xlabel(2023(1)2027) xscale(range(`=cond("`company'"=="Google", 2024.2, 2023.1)' 2027.4)) ylabel(100(10)190, angle(hor)) yscale(range(100 190)) xtitle("") ytitle("ECI (floored fractional logit)") ///
        title("`company'`note'", size(medium)) legend(off) ///
        xsize(10) ysize(6.5) name(feller_paths`suffix'_`company', replace)
    graph export "output/figures/feller_paths`suffix'_`company'.png", width(3000) replace
  }
  frame change default
end
PathFigures, fit(main) sample(all)
PathFigures, fit(era) sample(era) suffix(_era) note(": reasoning-era fit")

*
* Figure: frontier models by company, with quantiles of paths simulated from the first and latest models at the point estimates
* (the Wald distribution of gamma spans 0, where B = -1/gamma is infinite, so parameter draws are not used)
*
est restore main
scalar tend = 2028
sum year, meanonly
scalar ti = r(min)
scalar tfin = r(max)
sum Y if year==ti, meanonly
scalar Yi = r(mean)
sum Y if year==tfin, meanonly
scalar Yf = r(mean)
local cap 200  // top of the plotted ECI range
foreach if in i f {
  local t0 = cond("`if'"=="i", ti, tfin)
  mata sim = asdfSimPaths(`=tend-`t0'', 400, 25, 10000, `=Y`if'', `t0', 20, 0, 0, asdfSimbernoudiff(), 0)  // what asdfSim calls: time span, points kept, steps per point, paths, Y0, t0, quantiles; V = 0: no parameter draws
  mata simt = *sim[1]; eciq = st_numscalar("ECI0") :+ st_numscalar("ECIscale") * ln((*sim[4])[, (1,5,10,15,19)])  // 5th, 25th, 50th, 75th, 95th percentiles
  mata _editmissing(eciq, `cap'); eciq = eciq :* (eciq :< `cap') + `cap' * (eciq :>= `cap')        // paths that have reached infinity are missing
  getmata year`if'=simt (q`if'*)=eciq, double force replace
}
cap graph set window fontface "LM Roman 10"
twoway rarea qi1 qi5 yeari, color(gs14) lwidth(none) || rarea qi2 qi4 yeari, color(gs11) lwidth(none) || line qi3 yeari, lcolor(gs6) ///
    || rarea qf1 qf5 yearf, color(stc1%25) lwidth(none) || rarea qf2 qf4 yearf, color(stc1%45) lwidth(none) || line qf3 yearf, lcolor(stc1) ///
    || connected eci year if company=="OpenAI"   , lcolor(stc5) mcolor(stc5) msize(small) lwidth(thin) ///
    || connected eci year if company=="Anthropic", lcolor(stc2) mcolor(stc2) msize(small) lwidth(thin) ///
    || connected eci year if company=="Google"   , lcolor(stc3) mcolor(stc3) msize(small) lwidth(thin) ///
    xlabel(2023(1)2028) ylabel(120(20)`cap', angle(hor)) yscale(range(120 `cap')) xtitle("") ytitle("ECI (floored fractional logit)") ///
    legend(order(7 "OpenAI" 8 "Anthropic" 9 "Google" 3 "Median, from GPT-4 (Mar 2023)" 2 "25th-75th percentiles" 1 "5th-95th percentiles" 6 "Median, from GPT-6.2 Astra (Nov 2026)") pos(11) ring(0) cols(1) size(small) region(lstyle(none) fcolor(none))) ///
    note("Frontier models, each linked to the same company's previous frontier model. Bernoulli diffusion fitted to exp(ECI) over those links;" "10,000 simulated paths per fan, at the point estimates (no parameter uncertainty). Values above `cap' are plotted at `cap'.", size(vsmall)) ///
    name(feller_frontier, replace)
graph export "output/figures/feller_frontier.png", width(2400) replace
log close
