// fex_shell_tloops.inc: element loop of one LAY (FEX_LAY) of the three-node shell, see fex_shell_loops.h
#include "fex_shell_loops.h"
#include "fex_shell_tri.h"

namespace fexs {
template <int LAY>
void loop_tri(const ShellParams& P, const ShellArrays& S, double dt, double alpha) {
#pragma omp parallel for schedule(static)
    for (int e = 0; e < P.ne; e++) 
        tri_element<LAY>(P, S, e, fexb::inc_of<2>(S, S.dtv, e, 0, dt), fexb::inc_of<2>(S, S.dtv, e, 1, alpha));
}
template void loop_tri<FEX_LAY>(const ShellParams&, const ShellArrays&, double, double);
}  // namespace fexs
