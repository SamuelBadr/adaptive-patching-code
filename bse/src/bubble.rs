//! The bubble χ0(ω, k) as a quantics tensor train, by cross interpolation of its values on the grid.

use anyhow::{anyhow, bail, Context, Result};
use quanticsgrids::UnfoldingScheme;
use tensor4all_core::index::Index as DefaultIndex;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_itensorlike::TensorTrain;
#[allow(deprecated)] // the per-point interface the results were computed with
use tensor4all_quanticstci::{quanticscrossinterpolate_discrete, QtciOptions};
use tensor4all_simplett::AbstractTensorTrain;
use tensor4all_treetn::TreeTN;

/// Options of the cross interpolation of the bubble.
#[derive(Clone, Debug)]
pub struct BubbleOptions {
    pub tolerance: f64,
    pub max_bond_dim: usize,
    pub max_iter: usize,
}

/// The bubble as a two-leg tree from its values on the grid, `value(omega_index, nbar_index)` for indices in `0..2^r`
/// (bits most significant first). Returns `(tree, omega_axes, nbar_axes)`, the layout [`crate::bse::weight_left`]
/// expects.
pub fn grid_bubble_tree<F>(
    r: usize,
    options: &BubbleOptions,
    value: F,
) -> Result<(TreeTN<IdxTensor, usize>, Vec<DynIndex>, Vec<DynIndex>)>
where
    F: Fn(usize, usize) -> f64 + 'static,
{
    let tt = build_grid_bubble_qtt(r, options, value)?;
    let site_indices = tt.site_indices();
    if site_indices.len() != r || site_indices.iter().any(|indices| indices.len() != 2) {
        bail!("bubble must have two physical legs on each of {r} sites");
    }
    let omega = site_indices
        .iter()
        .map(|indices| indices[0].clone())
        .collect();
    let nbar = site_indices
        .iter()
        .map(|indices| indices[1].clone())
        .collect();
    Ok((tt.into_treetn(), omega, nbar))
}

#[allow(deprecated)]
fn build_grid_bubble_qtt<F>(r: usize, options: &BubbleOptions, value: F) -> Result<TensorTrain>
where
    F: Fn(usize, usize) -> f64 + 'static,
{
    if r == 0 || r >= usize::BITS as usize {
        bail!("bubble requires 0 < R < {}", usize::BITS);
    }
    let n = 1usize << r;
    let f = move |grid_index: &[usize]| -> f64 { value(grid_index[0], grid_index[1]) };
    let qtt_options = QtciOptions::default()
        .with_tolerance(options.tolerance)
        .with_max_bond_dim(options.max_bond_dim)
        .with_maxiter(options.max_iter)
        .with_nrandominitpivot(0)
        .with_unfoldingscheme(UnfoldingScheme::Fused)
        .with_verbosity(0);
    let pivots = vec![
        vec![0, 0],
        vec![0, n - 1],
        vec![n - 1, 0],
        vec![n - 1, n - 1],
        vec![n / 2, n / 2],
    ];
    let (qtt, _, _) =
        quanticscrossinterpolate_discrete::<f64, _>(&[n, n], f, Some(pivots), qtt_options)
            .context("building bubble QTT")?;
    let tt = qtt.tensor_train();
    fused_two_variable_to_named(&tt)
}

/// Convert a fused two-variable simplett QTT into named `(omega, nbar)` legs.
fn fused_two_variable_to_named(
    qtt: &tensor4all_simplett::SimpleTensorTrain<f64>,
) -> Result<TensorTrain> {
    if qtt.is_empty() || qtt.site_dims().iter().any(|&dim| dim != 4) {
        bail!("expected a non-empty two-variable fused QTT with local dimension four");
    }
    let sites: Vec<[DynIndex; 2]> = (0..qtt.len())
        .map(|site| {
            Ok([
                tagged_index(2, &format!("bubble_omega_{site}"))?,
                tagged_index(2, &format!("bubble_nbar_{site}"))?,
            ])
        })
        .collect::<Result<_>>()?;
    let link_dims = qtt.link_dims();
    let links: Vec<DynIndex> = link_dims
        .iter()
        .enumerate()
        .map(|(site, &dim)| tagged_index(dim, &format!("bubble_link_{site}")))
        .collect::<Result<_>>()?;

    let cores = qtt.site_tensors();
    let mut tensors = Vec::with_capacity(qtt.len());
    for site in 0..qtt.len() {
        let left = if site == 0 { 1 } else { link_dims[site - 1] };
        let right = if site + 1 == qtt.len() {
            1
        } else {
            link_dims[site]
        };
        let old = cores[site].to_col_major_vec();
        let mut data = vec![0.0_f64; left * 2 * 2 * right];
        for right_link in 0..right {
            for nbar in 0..2 {
                for omega in 0..2 {
                    let state = omega + 2 * nbar;
                    for left_link in 0..left {
                        let old_index = left_link + left * (state + 4 * right_link);
                        let new_index = left_link + left * (omega + 2 * (nbar + 2 * right_link));
                        data[new_index] = old[old_index];
                    }
                }
            }
        }
        let mut indices =
            Vec::with_capacity(2 + usize::from(site > 0) + usize::from(site + 1 < qtt.len()));
        if site > 0 {
            indices.push(links[site - 1].clone());
        }
        indices.extend([sites[site][0].clone(), sites[site][1].clone()]);
        if site + 1 < qtt.len() {
            indices.push(links[site].clone());
        }
        tensors.push(IdxTensor::from_dense(indices, data)?);
    }
    Ok(TensorTrain::new(tensors)?)
}

fn tagged_index(dim: usize, tag: &str) -> Result<DynIndex> {
    DefaultIndex::new_dyn_with_tag(dim, tag).map_err(|error| anyhow!(error.to_string()))
}
