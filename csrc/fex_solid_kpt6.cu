// fex_solid_kpt6.cu: CUDA kernels of the point solid with 6 nodes and 6 points (see fex_solid_kpt.cuh)
#define FEX_PT_NEN 6
#define FEX_PT_NG 6
#define FEX_PT_LAUNCH launch_pt6
#define FEX_PT_LAUNCH_DT launch_pt6_dt
#include "fex_solid_kpt.cuh"
