// fex_solid_kpt10.cu: CUDA kernels of the point solid with 10 nodes and 4 points (see fex_solid_kpt.cuh)
#define FEX_PT_NEN 10
#define FEX_PT_NG 4
#define FEX_PT_LAUNCH launch_pt10
#define FEX_PT_LAUNCH_DT launch_pt10_dt
#include "fex_solid_kpt.cuh"
