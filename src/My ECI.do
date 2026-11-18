cwf default
import delimited "https://epoch.ai/data/eci_benchmarks.csv", clear

egen _model_id = group(model), label  // make numeric IDs
egen _benchmark_id = group(benchmark), label

gen releasedate = date(date,"YMD")  // convert strings to dates
format %td releasedate

gen byte reasoning = releasedate > td(27feb2025) | inlist(model,"o1-preview","o1-mini","o1","DeepSeek-R1","Gemini 2.0 Flash Thinking (Jan 2025)","o3-mini","Claude 3.7 Sonnet")  // https://github.com/epoch-research/epoch-website-astro/blob/main/src/data/data-insights/2026-09-01-eci-frontier-trend/index.mdx#methodology

// fracreg probit performance i.(_model_id _benchmark_id), het(i._benchmark_id)
constraint 1 [performance]`="Claude 3.5 Sonnet":_model_id'._model_id = 1  // values 1, 2 are arbitrary because results will be rescaled
constraint 2 [performance]`=            "GPT-5":_model_id'._model_id = 2  //   they mesh with fracreg's default starting values, easing estimation
fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons collinear

* show that changing anchors doesn't affect cross-model comparisons [or it does?!]
test `="Claude Fable 5.1":_model_id'._model_id = `="Claude Fable 5":_model_id'._model_id
constraint 1 [performance]`="Claude Haiku 4.5":_model_id'._model_id = 1  // values 1, 2 are arbitrary because results will be rescaled
qui fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons coll tolerance(1e-12)
test `="Claude Fable 5.1":_model_id'._model_id = `="Claude Fable 5":_model_id'._model_id

* extract results
sum _model_id, meanonly
scalar N_models = r(max)
sum _benchmark_id, meanonly
scalar N_benchmarks = r(max)

mata z = -invnormal((1-.90)/2)  // 1.6448536

mat myeci   =         e(b)[1,"performance:1._model_id".."performance:`=N_models'._model_id"]'
mat myeci_V = vecdiag(e(V)[  "performance:1._model_id".."performance:`=N_models'._model_id", "performance:1._model_id".."performance:`=N_models'._model_id"])'
mata st_matrix("myeci_lo", st_matrix("myeci") - z * sqrt(st_matrix("myeci_V")))
mata st_matrix("myeci_hi", st_matrix("myeci") + z * sqrt(st_matrix("myeci_V")))

mat myedi = -e(b)[1,"performance:1._benchmark_id".."performance:`=N_benchmarks'._benchmark_id"]'  // (negate difficulties to follow sign convention)
mat myedi_V = vecdiag(e(V)["performance:1._benchmark_id".."performance:`=N_benchmarks'._benchmark_id", "performance:1._benchmark_id".."performance:`=N_benchmarks'._benchmark_id"])'
mata st_matrix("myedi_lo", st_matrix("myedi") - z * sqrt(st_matrix("myedi_V")))
mata st_matrix("myedi_hi", st_matrix("myedi") + z * sqrt(st_matrix("myedi_V")))

mat myslope = e(b)[1,"lnsigma:"]'
mata st_matrix("myslope", exp(-st_matrix("myslope")))  // fracreg divides by slope parameters rather than multiplying as in the standard IRT 2PL; and parameterizes them in logs

* rescale
scalar lower_anchor = [performance]_b[`="Claude 3.5 Sonnet":_model_id'._model_id]
scalar upper_anchor = [performance]_b[`=            "GPT-5":_model_id'._model_id]
mata S = (150 - 130) / (`=upper_anchor - lower_anchor')
di "Lower anchor = ", lower_anchor, "Upper anchor = ", upper_anchor
di "Rescale by multiplying by ", (150 - 130) / (upper_anchor - lower_anchor), "and adding"  (150 - 130) / (upper_anchor - lower_anchor)*lower_anchor+130

mata st_matrix("myeci"   , (st_matrix("myeci"   ) :- `=lower_anchor') * S :+ 130)
mata st_matrix("myeci_lo", (st_matrix("myeci_lo") :- `=lower_anchor') * S :+ 130)
mata st_matrix("myeci_hi", (st_matrix("myeci_hi") :- `=lower_anchor') * S :+ 130)
// mata st_matrix("myedi"   , (st_matrix("myedi"   ) :- `=lower_anchor') * S :+ 130)
mata st_matrix("myslope" ,  st_matrix("myslope" )                     / S       )

// * se's that factor in uncertainty of rescaling using delta method
// sum _model_id, meanonly
// mat myeci_se_rescale = J(r(max),1,.)
// forvalues m=2/`r(max)' {
//   testnl (_b[`m'._model_id] - _b[`="Claude 3.5 Sonnet":_model_id'._model_id]) / (_b[`="GPT-5":_model_id'._model_id] - _b[`="Claude 3.5 Sonnet":_model_id'._model_id]) * (150 - 130) + 130 = 0
//   mat myeci_se_rescale[`m',1] = r(R)[1,1]/sqrt(r(chi2))
// }


* scatters of Epoch and fracreg results
cap frame create official_eci
// frame official_eci: import delimited "https://epoch.ai/data/eci_scores.csv", clear
frame official_eci: import delimited "D:\OneDrive\Documents\Work\Clients & prospects\EpochAI\ECI\freqci\data\eci_scores.csv", clear  // the Bayesian ECI
cap frame create official_edi
// frame official_edi: import delimited "https://epoch.ai/data/edi_scores.csv", clear
frame official_edi: import delimited "D:\OneDrive\Documents\Work\Clients & prospects\EpochAI\ECI\freqci\data\edi_scores.csv", clear
frame official_edi: cap ren benchmark benchmark_name

frame copy default models, replace
frame models {
  collapse (first) releasedate model_id model, by(_model_id)
  svmat myeci
  svmat myeci_lo
  svmat myeci_hi
  frlink 1:1 model, frame(official_eci)
  frget eci*, from(official_eci)
  gen ciwidth = eci_ci_high - eci_ci_low
  gen myciwidth = myeci_hi1 - myeci_lo1
  scatter myeci1 releasedate, name(eci_vs_releasedate, replace)
  scatter myeci1 eci, aspect(1) xscale(range(0 160)) xlab(0(10)160) ylab(0(10)160) name(eci_check, replace)
  twoway scatteri 0 0 180 180, recast(line) lcolor(gs14) || pcspike myeci1 eci_ci_high myeci1 eci_ci_low, lcolor(stc3) || rspike myeci_hi1 myeci_lo1 eci, lcolor(stc1) || scatter myeci1 eci, msize(vsmall) mcolor(stc3) ///
    aspect(1) xscale(range(0 180)) yscale(range(0 180)) xlab(0(20)180) ylab(0(20)180) xtitle(ECI) ytitle(my ECI) legend(off) name(eci_check, replace)
  scatter myciwidth ciwidth, aspect(1) xlab(0(10)60) ylab(0(10)60) name(eci_ci_check, replace)
}

frame copy default benchmarks, replace
frame benchmarks {
  frame benchmarks: collapse (first) benchmark_name=benchmark benchmark_id, by(_benchmark_id)
  svmat myedi
  svmat myedi_lo
  svmat myedi_hi
  svmat myslope
  gen myciwidth = myedi_hi1 - myedi_lo1
  frlink 1:1 benchmark_name, frame(official_edi)
  frget edi estimated_slope_scaled, from(official_edi)
  scatter myedi1 edi, aspect(1) xlab(0(50)200) ylab(0(50)200) name(edi_check, replace)
  scatter myslope1 estimated_slope_scaled, aspect(1) xlab(0(.1).3) ylab(0(.1).3, tick) name(myslope_check, replace)
}


* fit while constraining all benchmark-specific parameters to their fitted values
eststo full: fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(1 2) nocons collinear
local constraints
forvalues i=1/`=N_benchmarks' {
  foreach eq in performance lnsigma {
    constraint free
    local constraints `constraints' `r(free)'
    constraint `r(free)' [`eq']`i'._benchmark_id = `=[`eq']`i'._benchmark_id'
  }
}
eststo constrained: fracreg probit performance ibn._*_id, het(ibn._benchmark_id) constr(`constraints') nocons collinear from(e(b))
constraint drop `constraints'
coefplot full constrained, keep(performance:*_model_id) cionly sort legend(pos(6) rows(1) on lab(1 "Full 90% CIs") lab(2 Removing uncertainty from normalization)) scale(.75) xtitle (ECI) ///
                           transform(* = "(@ - `=lower_anchor') * (150 - 130) / (`=upper_anchor - lower_anchor') + 130") graphregion(margin(0 1 1 0))

                          
----
di exp(-[lnsigma]_b[`="GPQA diamond":_benchmark_id'._benchmark_id]), ///
   exp(-[lnsigma]_b[`="Chess Puzzles":_benchmark_id'._benchmark_id]), ///
   exp(-[lnsigma]_b[`="OTIS Mock AIME 2024-2025":_benchmark_id'._benchmark_id]), ///
   exp(-[lnsigma]_b[`="FrontierMath-Tiers-1-3-v2-Private":_benchmark_id'._benchmark_id])

