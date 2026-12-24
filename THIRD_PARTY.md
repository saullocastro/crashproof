# Third-party files

The crashproof code is licensed under the 3-clause BSD license (`LICENSE`). The files listed here
are not: they keep their own licenses, stated in each file's header, and are not covered by
`LICENSE`.

## OpenRadioss QA models (CC BY-NC 4.0)

These input decks are models from the OpenRadioss QA suite, used here unchanged or with the
changes named below, only to compare crashproof with OpenRadioss. Each keeps its original header:

    Copyright (C) 2026 SISW Siemens Industry Software Inc. ("Holder")
    Model is licensed by Holder under CC BY-NC 4.0
    (https://creativecommons.org/licenses/by-nc/4.0/legalcode)

The license does not allow commercial use of these models. They are not needed to use crashproof;
remove the folders below if that restriction matters to you.

| Files | Source model | Changes |
|---|---|---|
| `verif/crash/ams/runs/boxbeam/{ams,noams}/BOXBEAM_000[01].rad` | `BOXBEAM` | `noams`: `/AMS` removed |
| `verif/crash/failure/runs/elem_samp/1ELEM_SAMP_000[01].rad`, `.../twin/1ELEM_SAMP_0000.rad` | `1ELEM_SAMP` | `twin`: the tabulated material `/MAT/PLAS_TAB` replaced by `/MAT/PLAS_JOHNS` |
| `verif/crash/shell3/runs/{ct3a,ct3a_iplas1,ct3a_ish3n2}/CT3AV4_000[01].rad` | `CT3AV4` | `iplas1`: plane-stress plasticity flag `Iplas` 1; `ish3n2`: triangle formulation `Ish3n` 2 |

The decks `BOXBEAM`, `1ELEM_SAMP` and `CT3AV4` include a file `qadiags.inc` of the OpenRadioss QA
suite. It has no input data, only the license header of OpenRadioss (GNU AGPL, version 3 or later):

- `verif/crash/ams/runs/boxbeam/{ams,noams}/qadiags.inc`
- `verif/crash/failure/runs/elem_samp/qadiags.inc`
- `verif/crash/shell3/runs/{ct3a,ct3a_iplas1,ct3a_ish3n2}/qadiags.inc`

## Crash tube (CC BY 4.0)

`tests/data/radioss/tube_reduced_0000.rad` and `tube_reduced_0001.rad` are reduced from the crash tube
model of the dataset by Tom van der Wee, Raluca-Ioana Ciobotia and Saullo G. P. Castro
(https://doi.org/10.5281/zenodo.24188756), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Change: each part is cut down to 40 shells.

## Other decks

All other `.rad` and `.inp` files in this repository were written by the crashproof authors (by hand
or by the scripts next to them) and are covered by `LICENSE`. In `tests/data/radioss/` these are
`AL_MEMBRANE`, `SANDWTHICK2` and `features` (with `features_inc.inc`); the `T01.csv` files there are
results of OpenRadioss runs of the first two.

## Trademarks

OpenRadioss, Radioss, Abaqus and the other product names mentioned in this repository are
trademarks of their owners. crashproof is not affiliated with or endorsed by them. It reads their
input formats and compares results with them, and does not include their source files.

## How the OpenRadioss conventions were found

crashproof reproduces OpenRadioss results on its decks. The conventions behind them are now
documented from the Radioss Reference Guide and Theory Manual, from published papers and from
black-box runs of the OpenRadioss binary (`verif/crash/conventions`). In early development some
conventions were also checked against the OpenRadioss source code, as the git history shows. Two
routines whose form may follow that code closely, the QEPH shell plasticity and hourglass terms
and the Tsai-Wu shell update, are being rewritten from the published equations.
