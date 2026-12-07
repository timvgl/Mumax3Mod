package engine

// Aharonov-Casher (AC) effect: a general micromagnetic contribution to the effective
// field of the LLG equation.
//
// Derivation : ac_v6_AC_effect_DERIVATION.md
// Numerics   : ac_v6_AC_effect_NUMERICS.md
// Reference  : V. Basso, P. Ansalone, A. Di Pietro, Physica B 671 (2023) 415422.
//
// A magnetic moment transported through an electric field precesses in the motional
// field B' = -(v x E)/c^2 at a rate that is independent of |v| per unit length. That
// fixed rotation-per-length is an SO(3) gauge connection
//
//	A_alpha = ACxi * (GammaLL/c^2) * (e_alpha x E)      [1/m]
//
// and minimal coupling d_alpha m -> d_alpha m + A_alpha x m produces the effective
// field implemented here.
//
// TWO SECTORS, TWO SWITCHES ---------------------------------------------------------
//
//  1. ACxi != 0 gauges the EXCHANGE energy (kernel cuda/aharonov_casher.cu). This is
//     the part that follows from a local energy functional: it is exactly Basso
//     Eq. (5)/(6), it is structurally an interfacial DMI with axis E and strength
//     D_AC = -2*Aex*ACxi*(GammaLL/c^2)*|E|, it adds a hard axis along E at O(E^2), and
//     it makes the EXCHANGE branch omega(k) = omega_0(k + k_AC). On a dipole-
//     dominated Damon-Eshbach branch it shows up as a nonreciprocal tilt
//     dv_g = 2*D_ex*k_AC, not as a displaced cusp (Basso Eq. (7), Fig. 3).
//
//  2. ACGaugeDipolar = true additionally gauges the MAGNETOSTATIC energy, by
//     evaluating the demag convolution in the untwisted frame (kernel
//     cuda/ac_twist.cu). This implements Basso Eq. (1) - the assumption that the AC
//     phase is acquired by every spin wave, magnetostatic ones included - and it is
//     what makes the COMPLETE dispersion shift rigidly, q -> q + k_AC, cusp and all
//     (Basso Fig. 2). It does not follow from the magnetization-current Lagrangian,
//     which only knows about the exchange spin current; see DERIVATION sections 6-9.
//     Off by default. Needs quantizationAxisMagnon.
//
// The term is ADDITIVE: it does not replace the exchange kernel, so it composes with
// Dind, Dbulk and inter-region exchange. It costs nothing while ACxi == 0.
//
// See also cuda/aharonov_casher.cu, cuda/ac_twist.cu. Superseeds ACExchange.

import (
	"math"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// Speed of light in vacuum, m/s (CODATA, exact).
const cLight = 299792458.0

var (
	// Dimensionless screening / enhancement of the electric field seen by the spins.
	// 0 disables the term. 1 is the bare relativistic AC coupling. Basso et al. fit
	// alpha ~ 1.2e-2 for the AC effect in YIG and beta ~ 1e4 for the electric-field
	// induced DMI -- the same operator, so both are reachable from this one knob.
	// Region-wise: ACxi.SetRegion(r, ...) works, and so does E.SetRegion(r, ...).
	ACxi = NewScalarParam("ACxi", "", "Aharonov-Casher coupling: dimensionless screening/enhancement of E (0 = off)")
	E    = NewExcitation("E", "V/m", "Electric field")

	// If true, keep only the component of the gauge connection along
	// quantizationAxisMagnon, i.e. the U(1) linear-spin-wave form with
	// k_AC = ACxi*(GammaLL/c^2)*(q x E). The default (false) uses the full SO(3)
	// connection, which needs no axis and is valid for arbitrary textures.
	// Implied by ACGaugeDipolar, which is a U(1) construction.
	ACProjectOnAxis = false

	// If true, also gauge the magnetostatic (demag) energy, so that the whole
	// dispersion - not only its exchange part - is shifted by k_AC. See the header.
	ACGaugeDipolar = false

	B_AC     = NewVectorField("B_AC", "T", "Aharonov-Casher effective field", AddAharonovCasherField)
	Edens_AC = NewScalarField("Edens_AC", "J/m3", "Aharonov-Casher energy density", AddAharonovCasherEnergyDensity)
	E_AC     = NewScalarValue("E_AC", "J", "Total Aharonov-Casher energy", GetAharonovCasherEnergy)

	acPBCWarned = false
)

// u_AC is homogeneous of degree 2 in m, so the standard exchange-type accounting
// eps = -1/2 M.B is exact (see DERIVATION section 5.4).
var AddAharonovCasherEnergyDensity = makeEdensAdder(&B_AC, -0.5)

func init() {
	registerEnergy(GetAharonovCasherEnergy, AddAharonovCasherEnergyDensity)
	DeclVar("ACProjectOnAxis", &ACProjectOnAxis,
		"Aharonov-Casher: project the gauge connection on quantizationAxisMagnon (default=false, full SO(3))")
	DeclVar("ACGaugeDipolar", &ACGaugeDipolar,
		"Aharonov-Casher: also gauge the magnetostatic energy, so the FULL dispersion shifts by k_AC (Basso Eq. 1; default=false)")
	DeclFunc("ext_ACWavevector", ACWavevector,
		"Aharonov-Casher wavevector k_AC = ACxi*(GammaLL/c^2)*(q x E) in rad/m, for the given quantization axis")
	DeclFunc("ext_ACdmi", ACdmi,
		"Aharonov-Casher equivalent interfacial DMI strength D_AC = -2*Aex*ACxi*(GammaLL/c^2)*|E| in J/m2 (region 0)")
	DeclFunc("ext_ACGroupVelocityShift", ACGroupVelocityShift,
		"Aharonov-Casher nonreciprocal group-velocity shift 2*D_ex*|k_AC| in m/s, for the given quantization axis (region 0)")
}

// acConst returns gamma/c^2 = 1.9577e-6 m^-1 per V/m.
func acConst() float32 {
	return float32(GammaLL / (cLight * cLight))
}

// acEnabled reports whether the AC term contributes at all.
func acEnabled() bool {
	if !ACxi.nonZero() {
		return false
	}
	if ACExchange {
		util.Fatal("ACExchange = true and ACxi != 0 both add an Aharonov-Casher term, " +
			"which would double count. ACExchange (the old exchange-replacing kernel) is " +
			"superseded by ACxi: set ACExchange = false.")
	}
	return true
}

// acProjectOnAxis reports whether the connection is reduced to its U(1) part.
// ACGaugeDipolar is a U(1) construction and forces the exchange sector to use the same
// connection: gauging the two sectors differently would leave a residual tilt on top of
// the rigid shift.
func acProjectOnAxis() bool {
	return ACProjectOnAxis || ACGaugeDipolar
}

// acDipolarGauge reports whether the demag convolution must be evaluated in the
// untwisted frame.
func acDipolarGauge() bool {
	return ACGaugeDipolar && acEnabled() && !E.isZero()
}

// acSpiralAxis returns the normalized magnon quantization axis, region 0.
func acSpiralAxis() data.Vector {
	n := quantizationAxisMagnon.GetRegion(0)
	v := data.Vector{n[X], n[Y], n[Z]}
	l := v.Len()
	if l == 0 {
		util.Fatal("Aharonov-Casher: quantizationAxisMagnon must be set (to the equilibrium " +
			"magnetization direction) when ACProjectOnAxis or ACGaugeDipolar is used.")
	}
	return v.Div(l)
}

// acGlobalWavevector returns k_AC built from the SPATIAL AVERAGES of ACxi and E.
// The spiral gauge transformation only exists for a uniform connection (a non-uniform
// one has curvature and cannot be removed by any twist), so a warning is issued if
// either field varies in space.
func acGlobalWavevector() data.Vector {
	if !ACxi.IsUniform() || !E.IsUniform() {
		LogOut("WARNING: ACGaugeDipolar uses the spatial average of ACxi*E, but ACxi or E " +
			"is not uniform. A non-uniform connection has non-zero curvature and cannot be " +
			"gauged away by a rigid spiral; the dipolar twist is then only approximate.")
	}
	n := acSpiralAxis()
	e := E.Average()
	pref := ACxi.Average() * GammaLL / (cLight * cLight)
	return data.Vector{
		pref * (n[Y]*e[Z] - n[Z]*e[Y]),
		pref * (n[Z]*e[X] - n[X]*e[Z]),
		pref * (n[X]*e[Y] - n[Y]*e[X]),
	}
}

// acTwist applies dst = R_n(sign * k_AC . r) src. sign = -1 maps m into the untwisted
// frame in which the dipolar energy is evaluated, sign = +1 maps the resulting field
// back. dst may alias src.
func acTwist(dst, src *data.Slice, sign float64) {
	mesh := Mesh()
	c := mesh.CellSize()
	N := mesh.Size()
	k := acGlobalWavevector()
	axis := acSpiralAxis()

	phase := [3]float64{sign * k[X] * c[X], sign * k[Y] * c[Y], sign * k[Z] * c[Z]}
	origin := [3]float64{float64(N[X]-1) / 2, float64(N[Y]-1) / 2, float64(N[Z]-1) / 2}

	acCheckPBCCommensurate(phase, N, mesh)

	cuda.ACSpiralTwist(dst, src, [3]float64{axis[X], axis[Y], axis[Z]}, phase, origin)
}

// acCheckPBCCommensurate warns once if the spiral does not close on itself across a
// periodic boundary, which would leave a seam in the twisted magnetization.
func acCheckPBCCommensurate(phase [3]float64, N [3]int, mesh *data.Mesh) {
	if acPBCWarned {
		return
	}
	pbc := mesh.PBC()
	for a := 0; a < 3; a++ {
		if pbc[a] == 0 || phase[a] == 0 {
			continue
		}
		turns := phase[a] * float64(N[a]) / (2 * math.Pi)
		if math.Abs(turns-math.Round(turns)) > 1e-3 {
			LogOut("WARNING: ACGaugeDipolar: the AC spiral is incommensurate with the periodic " +
				"box; k_AC*L must be a multiple of 2*pi. Choose ACxi*E so that k_AC is an " +
				"integer multiple of 2*pi/L (which is also the FFT bin spacing).")
			acPBCWarned = true
			return
		}
	}
}

// ACWavevector returns k_AC = ACxi*(GammaLL/c^2)*(q x E) in rad/m, using region-0
// ACxi and the average E. This is Basso Eq. (1)'s shift vector: the dispersion becomes
// omega(k) = omega_0(k + k_AC), so the branch minimum sits at k = -k_AC.
func ACWavevector(q data.Vector) data.Vector {
	e := E.average()
	xi := ACxi.GetRegion(0)
	pref := xi * GammaLL / (cLight * cLight)
	qn := q.Div(q.Len())
	return data.Vector{
		pref * (qn[Y]*e[Z] - qn[Z]*e[Y]),
		pref * (qn[Z]*e[X] - qn[X]*e[Z]),
		pref * (qn[X]*e[Y] - qn[Y]*e[X]),
	}
}

// ACdmi returns the interfacial-DMI strength the AC term is equivalent to,
// D_AC = -2*Aex*ACxi*(GammaLL/c^2)*|E| in J/m2, from region-0 parameters. Setting
// Dind = ext_ACdmi() with the DMI axis along E reproduces the linear part of B_AC.
func ACdmi() float64 {
	e := E.average()
	eLen := math.Sqrt(e[X]*e[X] + e[Y]*e[Y] + e[Z]*e[Z])
	return -2 * Aex.GetRegion(0) * ACxi.GetRegion(0) * (GammaLL / (cLight * cLight)) * eLen
}

// ACGroupVelocityShift returns the nonreciprocal group-velocity change of the magnon
// branch, dv_g = 2*D_ex*|k_AC| with D_ex = 2*Aex*GammaLL/Msat, in m/s. This is the
// observable of the AC term on a dipole-dominated (Damon-Eshbach) branch; it equals
// Basso Eq. (7) mu0*gamma_e*Ms*2*l_EX^2*D_x.
func ACGroupVelocityShift(q data.Vector) float64 {
	k := ACWavevector(q)
	Dex := 2 * Aex.GetRegion(0) * GammaLL / Msat.GetRegion(0)
	return 2 * Dex * k.Len()
}

// AddAharonovCasherField adds the AC effective field to dst.
func AddAharonovCasherField(dst *data.Slice) {
	if !acEnabled() {
		return
	}
	checkACAxis()

	ms := Msat.MSlice()
	defer ms.Recycle()
	xi := ACxi.MSlice()
	defer xi.Recycle()
	q := quantizationAxisMagnon.MSlice()
	defer q.Recycle()
	eField, _ := E.Slice()
	defer cuda.Recycle(eField)

	cuda.AddAharonovCasherField(dst, M.Buffer(), eField, xi, q, ms, lex2.Gpu(),
		regions.Gpu(), M.Mesh(), acConst(), acProjectOnAxis(), OpenBC)
}

// AddAharonovCasherFieldRegion adds the AC effective field to a cropped region.
func AddAharonovCasherFieldRegion(dst, m *data.Slice, useFullSample bool) {
	if !acEnabled() {
		return
	}
	if useFullSample {
		B := cuda.Buffer(M.NComp(), M.Buffer().Size())
		defer cuda.Recycle(B)
		cuda.Zero(B)
		AddAharonovCasherField(B)
		BCropped := cuda.Buffer(dst.NComp(), dst.Size())
		defer cuda.Recycle(BCropped)
		cuda.Crop(BCropped, B, dst.StartX, dst.StartY, dst.StartZ)
		cuda.Add(dst, dst, BCropped)
		return
	}
	checkACAxis()

	size := dst.RegionSize()
	ms := Msat.MSliceRegion(size, dst.StartX, dst.StartY, dst.StartZ)
	defer ms.Recycle()
	xi := ACxi.MSliceRegion(size, dst.StartX, dst.StartY, dst.StartZ)
	defer xi.Recycle()
	q := quantizationAxisMagnon.MSliceRegion(size, dst.StartX, dst.StartY, dst.StartZ)
	defer q.Recycle()
	eField, _ := E.SliceRegion(size, dst.StartX, dst.StartY, dst.StartZ)
	defer cuda.Recycle(eField)

	mesh := Crop(&M.varVectorField, dst.StartX, dst.EndX, dst.StartY, dst.EndY, dst.StartZ, dst.EndZ).Mesh()
	cuda.AddAharonovCasherField(dst, m, eField, xi, q, ms, lex2.Gpu(),
		regions.Gpu(), mesh, acConst(), acProjectOnAxis(), OpenBC)
}

// GetAharonovCasherEnergy returns the total AC energy in joules.
func GetAharonovCasherEnergy() float64 {
	if !acEnabled() {
		return 0
	}
	buf := cuda.Buffer(1, Mesh().Size())
	defer cuda.Recycle(buf)
	cuda.Zero(buf)
	AddAharonovCasherEnergyDensity(buf)
	return cellVolume() * float64(cuda.Sum(buf))
}

// checkACAxis guards the projected modes against an unset quantization axis, which
// would silently zero the whole term.
func checkACAxis() {
	if !acProjectOnAxis() {
		return
	}
	v := quantizationAxisMagnon.GetRegion(0)
	if math.Abs(v[X])+math.Abs(v[Y])+math.Abs(v[Z]) == 0 {
		util.Fatal("ACProjectOnAxis = true (or ACGaugeDipolar = true) requires a non-zero " +
			"quantizationAxisMagnon (set it to the equilibrium magnetization direction), or " +
			"use the default ACProjectOnAxis = false for the axis-free SO(3) coupling.")
	}
}
