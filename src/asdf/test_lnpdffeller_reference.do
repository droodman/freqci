* Reference values of lnPDFFeller() from asdf.mata, for checking the Julia transliteration (test_lnpdffeller.jl).
* Run from this folder after the live asdf.mata has been compiled into memory in the same Stata session, e.g. by running a copy
* of asdf.mata with its final "mata mlib ..." lines removed, so that the installed library is not replaced.
* Reads testdata/lnpdffeller_grid.csv; writes testdata/lnpdffeller_reference.csv and testdata/lnpdffeller_reference_vector.csv.

import delimited "testdata/lnpdffeller_grid.csv", clear asdouble varnames(1)

mata
st_view(G=., ., "reflect nu lnlambda lnx")
R = J(rows(G), 11, .)
for (i=1; i<=rows(G); i++) {
  // each point is passed twice, as a 2-vector
  lnl = G[i,3] \ G[i,3]; lnx = G[i,4] \ G[i,4]
  lnf = lnPDFFeller(G[i,2], lnl, lnx, G[i,1], 2, dnu=., dll=., dlx=., d2nu2=., d2nulnl=., d2nulnx=., d2lnl2=., d2lnllnx=., d2lnx2=.)
  lnf0 = lnPDFFeller(G[i,2], lnl, lnx, G[i,1], 0)
  R[i,] = lnf[1], dnu[1], dll[1], dlx[1], d2nu2[1], d2nulnl[1], d2nulnx[1], d2lnl2[1], d2lnllnx[1], d2lnx2[1], lnf0[1]
}

void writecsv(string scalar fn, string scalar header, real matrix R) {
  real scalar fh, i, j; string scalar line
  unlink(fn)
  fh = fopen(fn, "w")
  fput(fh, header)
  for (i=1; i<=rows(R); i++) {
    line = strofreal(i)
    for (j=1; j<=cols(R); j++) line = line + "," + strtrim(strofreal(R[i,j], "%24.17g"))
    fput(fh, line)
  }
  fclose(fh)
}
header = "id,lnf,dnu,dlnlambda,dlnx,d2nu2,d2nulnlambda,d2nulnx,d2lnlambda2,d2lnlambdalnx,d2lnx2,lnf_todo0"
writecsv("testdata/lnpdffeller_reference.csv", header, R)

// one call with a vector that mixes large-argument, diffuse, ordinary and x = 0 observations, for each boundary type:
// some formulas for every observation depend on whether any observation uses an asymptotic series
lnl = 26 \ 3.5 \ 14 \ 0 \ 7 \ 3.5
lnx = 26.25 \ 4 \ 14 \ -.75 \ 7.5 \ .
V = J(0, 11, .)
for (r=1; r>=0; r--) {
  nu = r? 2.59 : -2.31
  lnf = lnPDFFeller(nu, lnl, lnx, r, 2, dnu=., dll=., dlx=., d2nu2=., d2nulnl=., d2nulnx=., d2lnl2=., d2lnllnx=., d2lnx2=.)
  lnf0 = lnPDFFeller(nu, lnl, lnx, r, 0)
  V = V \ (lnf, dnu, dll, dlx, d2nu2, d2nulnl, d2nulnx, d2lnl2, d2lnllnx, d2lnx2, lnf0)
}
// the same with a lambda = 0 observation next to a large-argument one
lnl = . \ 26 \ 3.5
lnx = .5 \ 26.25 \ 4
for (r=1; r>=0; r--) {
  nu = r? .5 : 0
  lnf = lnPDFFeller(nu, lnl, lnx, r, 2, dnu=., dll=., dlx=., d2nu2=., d2nulnl=., d2nulnx=., d2lnl2=., d2lnllnx=., d2lnx2=.)
  lnf0 = lnPDFFeller(nu, lnl, lnx, r, 0)
  V = V \ (lnf, dnu, dll, dlx, d2nu2, d2nulnl, d2nulnx, d2lnl2, d2lnllnx, d2lnx2, lnf0)
}
writecsv("testdata/lnpdffeller_reference_vector.csv", header, V)

// Mata functions whose definitions the transliteration relies on
printf("epsilon(1)=%21x epsilon(.1)=%21x epsilon(3)=%21x epsilon(0)=%21x epsilon(-2.5)=%21x\n", epsilon(1), epsilon(.1), epsilon(3), epsilon(0), epsilon(-2.5))
printf("abs(invnormal(epsilon(.1)))=%24.17g\n", abs(invnormal(epsilon(.1))))
printf("dgammapda(2.31,3)=%24.17g dgammapdada(2.31,3)=%24.17g dgammapdadx(2.31,3)=%24.17g dgammapdx(2.31,3)=%24.17g dgammapdxdx(2.31,3)=%24.17g gammaptail(2.31,3)=%24.17g\n", dgammapda(2.31,3), dgammapdada(2.31,3), dgammapdadx(2.31,3), dgammapdx(2.31,3), dgammapdxdx(2.31,3), gammaptail(2.31,3))
printf("dgammapda(30,33.1)=%24.17g dgammapdada(30,33.1)=%24.17g dgammapda(.3,1e-3)=%24.17g dgammapdada(.3,1e-3)=%24.17g\n", dgammapda(30,33.1), dgammapdada(30,33.1), dgammapda(.3,1e-3), dgammapdada(.3,1e-3))
end
