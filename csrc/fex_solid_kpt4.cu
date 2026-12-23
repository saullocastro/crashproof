// fex_solid_kpt4.cu: CUDA kernels of the point solid with 4 nodes and 1 points (see fex_solid_kpt.cuh)
#define FEX_PT_NEN 4
#define FEX_PT_NG 1
#define FEX_PT_LAUNCH launch_pt4
#define FEX_PT_LAUNCH_DT launch_pt4_dt
#include "fex_solid_kpt.cuh"
