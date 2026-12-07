#include <stdint.h>
#include <stdio.h>
#include "amul.h"
#include "float3.h"

// Add magneto-elastic coupling field to B.
// H = - δUmel / δM, 
// where Umel is magneto-elastic energy denstiy given by the eq. (12.18) of Gurevich&Melkov "Magnetization Oscillations and Waves", CRC Press, 1996
extern "C" __global__ void
addmagnetoelasticfield(float* __restrict__  Bx, float* __restrict__  By, float* __restrict__  Bz,
                      float* __restrict__  mx, float* __restrict__  my, float* __restrict__  mz,
					  float* __restrict__ exx, float* __restrict__ eyy, float* __restrict__ ezz,
                 	  float* __restrict__ exy, float* __restrict__ eyz, float* __restrict__ exz,	
					  float* __restrict__ B1_, float B1_mul, 
					  float* __restrict__ B2_, float B2_mul,
					  float* __restrict__ Ms_, float Ms_mul,
                      float* __restrict__ c1x_, float c1x_mul,
                      float* __restrict__ c1y_, float c1y_mul,
                      float* __restrict__ c1z_, float c1z_mul,
                      float* __restrict__ c2x_, float c2x_mul,
                      float* __restrict__ c2y_, float c2y_mul,
                      float* __restrict__ c2z_, float c2z_mul,
                      int N) {

	int I =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;

	if (I < N) {

	    float Exx = exx[I];
	    float Eyy = eyy[I];
	    float Ezz = ezz[I];
	    
	    float Exy = exy[I];
	    float Eyx = Exy;

	    float Exz = exz[I];
	    float Ezx = Exz;

	    float Eyz = eyz[I];
	    float Ezy = Eyz;

		float invMs = inv_Msat(Ms_, Ms_mul, I);

		float B1 = amul(B1_, B1_mul, I) * invMs;
	    float B2 = amul(B2_, B2_mul, I) * invMs;

	    float3 m  = make_float3(mx[I], my[I], mz[I]);
		float3 c1 = normalized(make_float3(amul(c1x_, c1x_mul, I), amul(c1y_, c1y_mul, I), amul(c1z_, c1z_mul, I)));
		float3 c2 = make_float3(amul(c2x_, c2x_mul, I), amul(c2y_, c2y_mul, I), amul(c2z_, c2z_mul, I));
		c2 = normalized(c2 - dot(c2, c1) * c1);              // Gram-Schmidt
		float3 c3 = cross(c1, c2);
		#define EPS_DOT(v) make_float3(Exx*(v).x + Exy*(v).y + Exz*(v).z, \
									Exy*(v).x + Eyy*(v).y + Eyz*(v).z, \
									Exz*(v).x + Eyz*(v).y + Ezz*(v).z)
		float3 H = B2 * EPS_DOT(m);                          // B2 eps m
		float3 c[3] = {c1, c2, c3};
		for (int i = 0; i < 3; i++)
			H += (B1 - B2) * dot(c[i], EPS_DOT(c[i])) * dot(c[i], m) * c[i];
		Bx[I] += -2.0f*H.x;  By[I] += -2.0f*H.y;  Bz[I] += -2.0f*H.z;
	}
}


