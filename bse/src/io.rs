//! Reading the vertices from `vertices.h5`: each fused tensor train (local dimension 8) is stored as `{name}/count`
//! and, per site, `{name}/NNN/{shape,data_re,data_im}` with column-major data.

use anyhow::{anyhow, bail, Context, Result};
use hdf5_metno::{File, H5Type};
use num_complex::Complex64;
use tensor4all_simplett::SimpleTensorTrain;
use tensor4all_simplett::{tensor3_from_data, AbstractTensorTrain};

const FUSED_DIM: usize = 8;

fn checked_dim(value: i64, path: &str) -> Result<usize> {
    if value <= 0 {
        bail!("{path} must be positive, got {value}");
    }
    usize::try_from(value).map_err(|_| anyhow!("{path}={value} does not fit usize"))
}

/// Read one fused tensor train (local dimension 8, any length) from the group
/// `prefix` of an exchange-format file: `{prefix}/count` and, per site,
/// `{prefix}/NNN/{shape,data_re,data_im}` with column-major data.
pub fn read_fused_train(file: &File, prefix: &str) -> Result<SimpleTensorTrain<Complex64>> {
    let count = read_usize_scalar(file, &format!("{prefix}/count"))?;
    if count == 0 {
        bail!("{prefix}: empty fused train");
    }

    let mut cores = Vec::with_capacity(count);
    let mut previous_right = None;
    for site in 0..count {
        let group_name = format!("{prefix}/{site:03}");
        let shape: Vec<i64> = read_1d(file, &format!("{group_name}/shape"))?;
        if shape.len() != 3 {
            bail!("{group_name}/shape must contain three dimensions");
        }
        let dims = [
            checked_dim(shape[0], &format!("{group_name}/shape[0]"))?,
            checked_dim(shape[1], &format!("{group_name}/shape[1]"))?,
            checked_dim(shape[2], &format!("{group_name}/shape[2]"))?,
        ];
        if dims[1] != FUSED_DIM {
            bail!("{group_name} physical dimension is {}, expected 8", dims[1]);
        }
        if site == 0 && dims[0] != 1 {
            bail!("first core left bond is {}, expected 1", dims[0]);
        }
        if site + 1 == count && dims[2] != 1 {
            bail!("last core right bond is {}, expected 1", dims[2]);
        }
        if let Some(right) = previous_right {
            if right != dims[0] {
                bail!(
                    "bond mismatch before site {site}: previous right {right}, current left {}",
                    dims[0]
                );
            }
        }

        let re: Vec<f64> = read_1d(file, &format!("{group_name}/data_re"))?;
        let im: Vec<f64> = read_1d(file, &format!("{group_name}/data_im"))?;
        let expected = dims[0]
            .checked_mul(dims[1])
            .and_then(|n| n.checked_mul(dims[2]))
            .ok_or_else(|| anyhow!("core {site} element count overflow"))?;
        if re.len() != expected || im.len() != expected {
            bail!(
                "core {site} data lengths are re={}, im={}, expected {expected}",
                re.len(),
                im.len()
            );
        }
        let data: Vec<Complex64> = re
            .into_iter()
            .zip(im)
            .map(|(re, im)| Complex64::new(re, im))
            .collect();
        cores.push(
            tensor3_from_data(data, dims[0], dims[1], dims[2])
                .with_context(|| format!("building simplett core {site}"))?,
        );
        previous_right = Some(dims[2]);
    }

    SimpleTensorTrain::new(cores).context("building fused simplett")
}

/// As [`read_fused_train`], for a train whose stored imaginary parts are all
/// zero (the half-filled SIAM, whose vertices are real): returns the real train,
/// so every later contraction and factorization runs in real arithmetic.
/// Fails if any imaginary part is nonzero.
pub fn read_fused_train_real(file: &File, prefix: &str) -> Result<SimpleTensorTrain<f64>> {
    let complex = read_fused_train(file, prefix)?;
    let links = complex.link_dims();
    let n = complex.len();
    let mut cores = Vec::with_capacity(n);
    for (site, core) in complex.site_tensors().iter().enumerate() {
        let left = if site == 0 { 1 } else { links[site - 1] };
        let right = if site + 1 == n { 1 } else { links[site] };
        let values = core.to_col_major_vec();
        if let Some(bad) = values.iter().find(|value| value.im != 0.0) {
            bail!("{prefix}: core {site} has a nonzero imaginary part ({bad}); not a real train");
        }
        let data: Vec<f64> = values.iter().map(|value| value.re).collect();
        cores.push(
            tensor3_from_data(data, left, FUSED_DIM, right)
                .with_context(|| format!("building real simplett core {site}"))?,
        );
    }
    SimpleTensorTrain::new(cores).context("building real fused simplett")
}

fn read_scalar<T: H5Type>(file: &File, path: &str) -> Result<T> {
    file.dataset(path)?
        .as_reader()
        .read_scalar()
        .with_context(|| format!("reading scalar dataset {path}"))
}

fn read_usize_scalar(file: &File, path: &str) -> Result<usize> {
    let value: i64 = read_scalar(file, path)?;
    checked_dim(value, path)
}

fn read_1d<T: H5Type + Clone>(file: &File, path: &str) -> Result<Vec<T>> {
    Ok(file
        .dataset(path)?
        .as_reader()
        .read_1d()
        .with_context(|| format!("reading dataset {path}"))?
        .to_vec())
}
