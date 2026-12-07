package cuda

import (
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// ACSpiralTwist stores in dst the field src rotated, cell by cell, about the unit
// vector axis by the position-dependent angle
//
//	phi(r) = phasePerCell . (index - origin)
//
// i.e. dst(r) = R_axis(phi(r)) src(r). dst may alias src.
//
// This is the finite U(1) gauge transformation of the Aharonov-Casher connection
// projected on the magnon quantization axis. Applying it with -k_AC before the demag
// convolution and with +k_AC afterwards gauges the magnetostatic sector, which is what
// makes the FULL magnon dispersion - not only its exchange part - shift rigidly by
// k_AC, as assumed in Basso et al., Physica B 671 (2023) 415422, Eq. (1).
//
// phasePerCell[a] = k_AC[a] * cellsize[a], in radians. origin is in cell-index units;
// it only sets a global phase and does not affect any observable.
//
// see ac_twist.cu
func ACSpiralTwist(dst, src *data.Slice, axis, phasePerCell, origin [3]float64) {
	util.Argument(dst.NComp() == 3 && src.NComp() == 3)
	util.Argument(dst.Len() == src.Len())

	N := src.Size()
	cfg := make3DConf(N)

	k_acspiraltwist_async(
		dst.DevPtr(X), dst.DevPtr(Y), dst.DevPtr(Z),
		src.DevPtr(X), src.DevPtr(Y), src.DevPtr(Z),
		float32(axis[X]), float32(axis[Y]), float32(axis[Z]),
		float32(phasePerCell[X]), float32(phasePerCell[Y]), float32(phasePerCell[Z]),
		float32(origin[X]), float32(origin[Y]), float32(origin[Z]),
		N[X], N[Y], N[Z], cfg)
}
