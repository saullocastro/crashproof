// fex_shell_loops.inc: element loop of one LAY (FEX_LAY) of the shell blocks, see fex_shell_loops.h
#include "fex_shell_loops.h"

namespace fexs {
template <int LAY>
void loop_shell(const ShellParams& P, const ShellArrays& S, double dt, double alpha) {
    if constexpr (LAY == 0) if (P.kind == 0 && pts_vector(P, S)) {      // the points of several elements together
#pragma omp parallel for schedule(static)
        for (int b = 0; b < (P.ne + PTS_GROUP - 1) / PTS_GROUP; b++) {
            const int e = b * PTS_GROUP;
            bt_group(P, S, e, P.ne - e < PTS_GROUP ? P.ne - e : PTS_GROUP, dt, alpha);
        }
        return;
    }
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) 
        shell_element<LAY>(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
template void loop_shell<FEX_LAY>(const ShellParams&, const ShellArrays&, double, double);
}  // namespace fexs
