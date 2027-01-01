//! Light curve computation for eclipsing binaries.

use lcurve_roche::{lobes::rlobe_eggleton, Star};
use crate::geometry::{build_mesh, build_overcontact_mesh, build_overcontact_mesh_marching, StarMesh};
use crate::flux::{line_of_sight, star_flux};
use crate::passband::{SBTable, Passband, BandMode};
use crate::{EBParams, EBType, PhoebeError};

/// Result of light curve computation.
#[derive(Debug)]
pub struct LightCurve {
    pub phases: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux1: Vec<f64>,
    pub flux2: Vec<f64>,
}

/// Compute a synthetic eclipsing binary light curve.

/// The LSST band treatment, from PHOEBE_RS_BAND_MODE if it is set.
///
/// Defaults to one Planck evaluation at each band's pivot wavelength, which is
/// what the model did before the tables were added. Set the variable to
/// "integrated" to integrate Planck against the tabulated throughput instead.
fn band_mode() -> BandMode {
    std::env::var("PHOEBE_RS_BAND_MODE").ok()
        .and_then(|v| BandMode::from_str(&v))
        .unwrap_or_default()
}

/// Volume radii of both stars in units of the separation.
///
/// The halves of a contact binary are open at the neck, so those take the Roche lobe radius.
fn stellar_radii(
    params: &EBParams,
    mesh1: &StarMesh,
    mesh2: &StarMesh,
) -> Result<(f64, f64), PhoebeError> {
    Ok(match params.eb_type {
        EBType::Contact => (rlobe_eggleton(1.0 / params.q)?, rlobe_eggleton(params.q)?),
        _ => (mesh1.volume_radius(), mesh2.volume_radius()),
    })
}

pub fn compute_lightcurve(
    params: &EBParams,
    phases: &[f64],
) -> Result<LightCurve, PhoebeError> {
    params.validate()?;

    let q = params.q;
    let incl_rad = params.inclination.to_radians();

    // Build meshes depending on system type
    let (mesh1, mesh2) = match params.eb_type {
        EBType::Contact => {
            let oc_fillout = params.fillout1;
            // Use lat-lon grid with increased resolution (2x) for overcontact
            // to ensure good neck coverage
            build_overcontact_mesh(q, oc_fillout, params.n_grid * 2)?
        },
        _ => {
            // Detached or semi-detached: separate meshes
            let m1 = build_mesh(q, Star::Primary, params.fillout1, params.n_grid)?;
            let m2 = build_mesh(q, Star::Secondary, params.fillout2, params.n_grid)?;
            (m1, m2)
        },
    };

    let gd_exp = if params.t_eff1 > 7500.0 { 0.25 } else { 0.08 };
    let albedo = if params.t_eff1 > 7500.0 { 1.0 } else { 0.5 };
    let (r1, r2) = stellar_radii(params, &mesh1, &mesh2)?;

    // Build passband surface brightness lookup table
    let sb_table = SBTable::with_mode(params.passband, band_mode());

    let mut flux_arr = Vec::with_capacity(phases.len());
    let mut flux1_arr = Vec::with_capacity(phases.len());
    let mut flux2_arr = Vec::with_capacity(phases.len());

    // Normalisation at quadrature
    let los_quad = line_of_sight(0.25, incl_rad);

    // For eclipse checking, use the other star's filling factor
    let ff1 = match params.eb_type {
        EBType::Contact => 1.0,  // Roche-filling for eclipse check
        _ => params.fillout1,
    };
    let ff2 = match params.eb_type {
        EBType::Contact => 1.0,
        _ => params.fillout2,
    };

    let f1_quad = star_flux(&mesh1, &los_quad, q, Star::Secondary, ff2,
                            params.t_eff1, params.t_eff2, r2, params.ld1, params.ld2, gd_exp, albedo, &sb_table);
    let f2_quad = star_flux(&mesh2, &los_quad, q, Star::Primary, ff1,
                            params.t_eff2, params.t_eff1, r1, params.ld2, params.ld1, gd_exp, albedo, &sb_table);
    let f_norm = f1_quad + f2_quad;

    if f_norm <= 0.0 {
        return Err(PhoebeError::InvalidParams("zero flux at quadrature".to_string()));
    }

    for &phase in phases {
        let ph = phase + params.phi0;
        let los = line_of_sight(ph, incl_rad);

        let f1 = star_flux(&mesh1, &los, q, Star::Secondary, ff2,
                           params.t_eff1, params.t_eff2, r2, params.ld1, params.ld2, gd_exp, albedo, &sb_table);
        let f2 = star_flux(&mesh2, &los, q, Star::Primary, ff1,
                           params.t_eff2, params.t_eff1, r1, params.ld2, params.ld1, gd_exp, albedo, &sb_table);

        let total = (f1 + f2) / f_norm;
        let total_with_l3 = total * (1.0 - params.l3) + params.l3;

        flux_arr.push(total_with_l3);
        flux1_arr.push(f1 / f_norm);
        flux2_arr.push(f2 / f_norm);
    }

    Ok(LightCurve {
        phases: phases.to_vec(),
        flux: flux_arr,
        flux1: flux1_arr,
        flux2: flux2_arr,
    })
}

/// Compute light curves in several passbands at once.
///
/// The Roche mesh depends only on `q`, the filling factors and `n_grid`, so it is
/// built once and reused for every band. Only the surface-brightness table and the
/// limb-darkening coefficient vary between bands.
pub fn compute_lightcurve_multiband(
    params: &EBParams,
    phases: &[f64],
    bands: &[Passband],
) -> Result<Vec<LightCurve>, PhoebeError> {
    params.validate()?;

    let q = params.q;
    let incl_rad = params.inclination.to_radians();

    let (mesh1, mesh2) = match params.eb_type {
        EBType::Contact => {
            build_overcontact_mesh(q, params.fillout1, params.n_grid * 2)?
        },
        _ => {
            let m1 = build_mesh(q, Star::Primary, params.fillout1, params.n_grid)?;
            let m2 = build_mesh(q, Star::Secondary, params.fillout2, params.n_grid)?;
            (m1, m2)
        },
    };

    let gd_exp = if params.t_eff1 > 7500.0 { 0.25 } else { 0.08 };
    let albedo = if params.t_eff1 > 7500.0 { 1.0 } else { 0.5 };
    let (r1, r2) = stellar_radii(params, &mesh1, &mesh2)?;

    let ff1 = match params.eb_type { EBType::Contact => 1.0, _ => params.fillout1 };
    let ff2 = match params.eb_type { EBType::Contact => 1.0, _ => params.fillout2 };

    let los_quad = line_of_sight(0.25, incl_rad);
    let mut out = Vec::with_capacity(bands.len());

    for &pb in bands {
        let sb_table = SBTable::with_mode(pb, band_mode());
        let ld = pb.default_ld();

        let f1_quad = star_flux(&mesh1, &los_quad, q, Star::Secondary, ff2,
                                params.t_eff1, params.t_eff2, r2, ld, ld, gd_exp, albedo, &sb_table);
        let f2_quad = star_flux(&mesh2, &los_quad, q, Star::Primary, ff1,
                                params.t_eff2, params.t_eff1, r1, ld, ld, gd_exp, albedo, &sb_table);
        let f_norm = f1_quad + f2_quad;
        if f_norm <= 0.0 {
            return Err(PhoebeError::InvalidParams("zero flux at quadrature".to_string()));
        }

        let mut flux_arr = Vec::with_capacity(phases.len());
        let mut flux1_arr = Vec::with_capacity(phases.len());
        let mut flux2_arr = Vec::with_capacity(phases.len());

        for &phase in phases {
            let ph = phase + params.phi0;
            let los = line_of_sight(ph, incl_rad);
            let f1 = star_flux(&mesh1, &los, q, Star::Secondary, ff2,
                               params.t_eff1, params.t_eff2, r2, ld, ld, gd_exp, albedo, &sb_table);
            let f2 = star_flux(&mesh2, &los, q, Star::Primary, ff1,
                               params.t_eff2, params.t_eff1, r1, ld, ld, gd_exp, albedo, &sb_table);
            let total = (f1 + f2) / f_norm;
            flux_arr.push(total * (1.0 - params.l3) + params.l3);
            flux1_arr.push(f1 / f_norm);
            flux2_arr.push(f2 / f_norm);
        }

        out.push(LightCurve {
            phases: phases.to_vec(),
            flux: flux_arr,
            flux1: flux1_arr,
            flux2: flux2_arr,
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Filling factor and mesh of a star whose volume radius is `r`.
    fn star_of_radius(q: f64, star: Star, r: f64) -> (f64, StarMesh) {
        let (mut lo, mut hi) = (0.01, 0.999);
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if build_mesh(q, star, mid, 20).unwrap().volume_radius() < r { lo = mid } else { hi = mid }
        }
        (lo, build_mesh(q, star, lo, 20).unwrap())
    }

    /// Light added by reflection at quadrature, from PHOEBE 2.4 with Wilson irradiation
    /// (T = 6000 and 5700 K, u = 0.5, albedo 0.5, inclination 60 degrees).
    #[test]
    fn test_reflection_matches_phoebe() {
        let (t1, t2, u, beta) = (6000.0, 5700.0, 0.5, 0.08);
        let los = line_of_sight(0.25, 60f64.to_radians());
        let table = SBTable::with_mode(Passband::Bolometric, BandMode::default());
        for (q, r1, r2, phoebe) in [
            (1.0, 0.10, 0.10, 0.0009),
            (1.0, 0.20, 0.20, 0.0035),
            (0.5, 0.30, 0.22, 0.0051),
        ] {
            let (ff1, m1) = star_of_radius(q, Star::Primary, r1);
            let (ff2, m2) = star_of_radius(q, Star::Secondary, r2);
            let params = EBParams::detached(q, 60.0, ff1, ff2);
            let (r1, r2) = stellar_radii(&params, &m1, &m2).unwrap();
            let total = |albedo| {
                star_flux(&m1, &los, q, Star::Secondary, ff2, t1, t2, r2, u, u, beta, albedo, &table)
                    + star_flux(&m2, &los, q, Star::Primary, ff1, t2, t1, r1, u, u, beta, albedo, &table)
            };
            let extra = total(0.5) / total(0.0) - 1.0;
            assert!((extra / phoebe - 1.0).abs() < 0.12,
                    "q={q}, r1={r1:.2}: reflection adds {extra:.5}, PHOEBE gives {phoebe:.5}");
        }
    }
}
