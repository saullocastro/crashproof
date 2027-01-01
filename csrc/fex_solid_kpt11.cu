// fex_solid_kpt11.cu: CUDA kernels of the point solid with 11 nodes (C3D10M) and 4 points (see fex_solid_kpt.cuh)
#define FEX_PT_NEN 11
#define FEX_PT_NG 4
#define FEX_PT_LAUNCH launch_pt11
#define FEX_PT_LAUNCH_DT launch_pt11_dt
#include "fex_solid_kpt.cuh"
