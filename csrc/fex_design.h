// =======================================================================================
// fex_design.h: time increments per design in a block or contact that several designs of a batch share
// (crashproof/explicit/batch_models.py).
//
// The rows of the arrays of a block belong to one model, or to several designs with a time increment
// each. The device-time mode passes the increment and the coefficients that follow from it in a
// table dtv of NC columns: one row for one model, a row per design in a batch. DesignRows, a base of
// the array structures, holds the row of every element (secondary entity) in this table.
// =======================================================================================
#pragma once
#include <cstdint>

#ifndef FEX_HD
#if defined(__CUDACC__)
#define FEX_HD __host__ __device__
#else
#define FEX_HD
#endif
#endif

namespace fexb {
struct DesignRows {
    const int32_t* des = nullptr;   // design (row of dtv) of each element; null: one model, row 0
    const double* dtv = nullptr;    // CPU loops: the table of the call; null: the values of the call
};
// inc_of: column c of the increment table for the element e.
// Parameters:
//   R    the arrays of the block (DesignRows)
//   dtv  the table (n rows, NC columns), or null: the value x of the call for every element
// Notes: with one model this is dtv[c], the operation without a batch.
// References: none (indexing).
template <int NC>
FEX_HD inline double inc_of(const DesignRows& R, const double* dtv, int e, int c, double x) {
    return dtv ? dtv[(R.des ? NC * R.des[e] : 0) + c] : x;
}
// TableOfCall: the CPU loops of a call read the table t; reset at the end of the call.
struct TableOfCall {
    DesignRows& R;
    TableOfCall(DesignRows& r, const double* t) : R(r) { R.dtv = R.des ? t : nullptr; }
    ~TableOfCall() { R.dtv = nullptr; }
};
}  // namespace fexb
