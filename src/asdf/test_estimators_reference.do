* Reference values for the Julia transliteration of asdf's estimators (test_estimators.jl), from the live asdf.mata and asdf.ado.
* Run from this folder in a Stata session in which the live asdf.mata has been compiled into memory (a copy without its final
* "mata mlib ..." lines, so that the installed library is not replaced). The live asdf.ado is put ahead of the installed one here.
* Reads testdata/links_43.csv (transitions: year0, eci0 -> year, eci; era marks the reasoning-era subsample).
* Writes testdata/estimators_reference_points.csv (log likelihood, scores and Hessian terms of each transition at given parameters)
* and testdata/estimators_reference_fits.csv (estimates, covariance matrix and log likelihood of three fits).

adopath ++ "D:\OneDrive\Documents\Macros\asdf"

import delimited "testdata/links_43.csv", clear asdouble varnames(1)
gen double dt = year - year0
gen double Y0 = exp((eci0 - 100) / 10)
gen double Y  = exp((eci  - 100) / 10)

mata
// lnf, the four scores and the ten distinct second derivatives of each transition
real matrix evalpoint(real colvector dt, real colvector Y0, real colvector Y, real scalar reflect, real rowvector p) {
  class asdfEstbernoudiff scalar S
  real colvector lnf; real matrix g, R; struct smatrix matrix h; real scalar i, j
  pragma unset lnf; pragma unset g; pragma unset h
  S.setData(dt, Y0, Y)
  S.setFixedParam("reflect", reflect)
  S.lnPDF(p, lnf, 2, g, h)
  R = lnf, g
  for (i=1; i<=4; i++)
    for (j=i; j<=4; j++)
      R = R, h[i,j].M
  return(R)
}
real matrix evalgbm(real colvector dt, real colvector Y0, real colvector Y, real rowvector p) {
  class asdfEstgbm scalar S
  real colvector lnf; real matrix g; struct smatrix matrix h
  pragma unset lnf; pragma unset g; pragma unset h
  S.setData(dt, Y0, Y)
  S.lnPDF(p, lnf, 2, g, h)
  return((lnf, g, h[1,1].M, h[1,2].M, h[2,2].M, J(rows(lnf), 9, .)))
}
void writemat(string scalar fn, string scalar header, real matrix R) {
  real scalar fh, i, j; string scalar line
  unlink(fn)
  fh = fopen(fn, "w")
  fput(fh, header)
  for (i=1; i<=rows(R); i++) {
    line = strtrim(strofreal(R[i,1], "%24.17g"))
    for (j=2; j<=cols(R); j++) line = line + "," + strtrim(strofreal(R[i,j], "%24.17g"))
    fput(fh, line)
  }
  fclose(fh)
}

st_view(D=., ., "dt Y0 Y")
// reflect, lna, b, nu, gamma.  The first of each boundary type is near the optimum of a fit below
P = (0, -4.9048, -.5449,  -2.4478, -2.1316) \
    (0, -5,      -.4,     -3,      -1.6   ) \
    (0, -6,       0,      -2,      -1     ) \
    (0, -4,       .5,     -50,      4     ) \
    (0, -7.43,    .067,   -209.4,  -15.74 ) \
    (0, -3,       .2,      0,      -3     ) \
    (1, -5.2253, -1.6688,  2.5875, -1.5622) \
    (1, -3,       0,       1,      -3     ) \
    (1, -3,       0,       5,       3     ) \
    (1, -7.5,    -.1,      80,     -40    ) \
    (1, -8.32,   -.217,    513.6,  -27.67 ) \
    (1, -4,      -.3,     -.6,     -2     )
R = J(0, 17, .)
for (k=1; k<=rows(P); k++)
  R = R \ (J(rows(D), 1, k), (1::rows(D)), evalpoint(D[,1], D[,2], D[,3], P[k,1], P[k,2..5]))
Pg = (-2.3, 1.57) \ (-1, .5)
for (k=1; k<=rows(Pg); k++)
  R = R \ (J(rows(D), 1, rows(P)+k), (1::rows(D)), evalgbm(D[,1], D[,2], D[,3], Pg[k,]))
writemat("testdata/estimators_reference_points.csv", "point,obs,lnf,g1,g2,g3,g4,h11,h12,h13,h14,h22,h23,h24,h33,h34,h44", R)
end

* fits with the live asdf.ado, which takes each observation's starting value from the previous row
cap program drop RowLayout
program define RowLayout
  syntax [if]
  if `"`if'"' != "" keep `if'
  bysort company (year): gen byte isstart = _n==1
  expand 2 if isstart, gen(startrow)
  replace year = year0 if startrow
  replace Y = Y0 if startrow
  sort company year
end

mata: F = J(0, 22, .)
local k 0
foreach fit in "all 0 -5,-.4,-3,-1.6" "era 1 -3,0,1,-3" "all gbm" {
  local ++k
  tokenize "`fit'"  // (quoted: the commas would otherwise start options)
  preserve
  if "`1'"=="era" RowLayout if era
             else RowLayout
  if "`2'"=="gbm" {
    asdf Y year if !startrow, model(gbm) reflect(0) nolog
    mata: F = F \ (`k', st_numscalar("e(N)"), st_numscalar("e(ll)"), st_numscalar("e(converged)"), st_matrix("e(b)"), J(1,2,.), vech(st_matrix("e(V)"))', J(1,7,.), J(1,4,.))
  }
  else {
    mat init = `3'
    asdf Y year if !startrow, model(bernoudiff) reflect(`2') from(init) nolog
    mata: F = F \ (`k', st_numscalar("e(N)"), st_numscalar("e(ll)"), st_numscalar("e(converged)"), st_matrix("e(b)"), vech(st_matrix("e(V)"))', st_matrix("e(gradient)"))
  }
  restore
}
mata: writemat("testdata/estimators_reference_fits.csv", "fit,N,ll,converged,b1,b2,b3,b4,V11,V21,V31,V41,V22,V32,V42,V33,V43,V44,g1,g2,g3,g4", F)
