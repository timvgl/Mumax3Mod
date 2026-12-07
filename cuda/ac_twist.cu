#include <stdint.h>
#include "float3.h"
#include "stencil.h"

// =====================================================================================
//  AC spiral gauge twist:  dst(r) = R_n( phi(r) ) src(r),  phi(r) = s * k_AC . r
//
//  Derivation : ac_v6_AC_effect_DERIVATION.md, section 9
//  Numerics   : ac_v6_AC_effect_NUMERICS.md, section 4
//
//  WHY THIS EXISTS -----------------------------------------------------------------
//  The Aharonov-Casher connection A_a = xi*(gamma/c^2)*(e_a x E) enters the EXCHANGE
//  energy by minimal coupling (see aharonov_casher.cu). That is the whole content of
//  the effect that follows from a local energy functional, and it shifts the exchange
//  branch of the magnon dispersion to k = k_AC while leaving the magnetostatic branch
//  where it is.
//
//  Basso et al. (Physica B 671 (2023) 415422, Eq. (1)) make a stronger assumption:
//  that the same connection acts on EVERY spin-wave branch, so that the complete
//  dispersion relation - the magnetostatic (Damon-Eshbach) part included - is rigidly
//  shifted, q -> q + k_AC. That assumption is implemented by gauging the remaining,
//  non-U(1)-invariant sector of the energy: the magnetostatic self-interaction.
//
//  For a connection projected on a fixed axis n (the magnon quantization axis) the
//  gauge group is U(1) = rotations about n, the connection is Abelian and curl-free,
//  and the finite gauge transformation that removes it is the rigid spiral
//
//      m(r) = R_n(+k_AC . r) mtilde(r).
//
//  Gauging the dipolar energy therefore means evaluating it on the untwisted field:
//
//      U_dip^AC[m] = U_dip[ R_n(-k_AC . r) m ],
//      B_dip^AC[m] = R_n(+k_AC . r) B_dip[ R_n(-k_AC . r) m ]
//
//  (the second line is the exact variational derivative of the first, because R is
//  orthogonal). This kernel performs the two rotations; the convolution in between is
//  mumax's unmodified demag. The result is conservative and Hermitian, and the uniform
//  state m || n is a fixed point of R_n, so the static demag field is untouched.
//
//  CONVENTION ----------------------------------------------------------------------
//  phi is accumulated from the CELL INDEX, phi = s*(px*(ix-ox) + py*(iy-oy) + pz*(iz-oz))
//  with p_a = k_AC,a * cellsize_a the phase advance per cell. With periodic boundary
//  conditions p_a * N_a must be a multiple of 2*pi or the spiral has a seam; the engine
//  checks this and warns.
// =====================================================================================

// dst = R_n(phi) src, with R_n the right-handed rotation about the unit vector n.
// dst may alias src (each thread touches only its own cell).
extern "C" __global__ void
acspiraltwist(float *__restrict__ dstx, float *__restrict__ dsty, float *__restrict__ dstz,
              float *__restrict__ srcx, float *__restrict__ srcy, float *__restrict__ srcz,
              float nx, float ny, float nz,
              float px, float py, float pz,
              float ox, float oy, float oz,
              int Nx, int Ny, int Nz) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int I = idx(ix, iy, iz);

    float phi = px * ((float)ix - ox) + py * ((float)iy - oy) + pz * ((float)iz - oz);

    float s, c;
    sincosf(phi, &s, &c);

    float3 n = make_float3(nx, ny, nz);
    float3 v = make_float3(srcx[I], srcy[I], srcz[I]);

    // Rodrigues, exact for any phi.
    float3 r = c * v + s * cross(n, v) + ((1.0f - c) * dot(n, v)) * n;

    dstx[I] = r.x;
    dsty[I] = r.y;
    dstz[I] = r.z;
}
