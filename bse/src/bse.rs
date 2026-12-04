//! The operations of one BSE contraction on named tensor trains: unfusing the vertex sites into (ω, ν, ν') legs,
//! relabeling, the weighting `B = Γ χ0` and the join `Σ B F`.

use anyhow::{anyhow, bail, Result};
use tensor4all_core::index::DefaultIndex;
use tensor4all_core::{DynIndex, IdxTensor, IndexLike, LinearizationOrder, TensorIndex};
use tensor4all_treetn::contraction::{ContractionMethod, ContractionOptions};
use tensor4all_treetn::{hadamard, partial_contract, PartialContractionSpec, TreeTN};

pub type NamedTree = TreeTN<IdxTensor, usize>;

#[derive(Clone, Debug)]
pub struct VertexAxes {
    pub omega: Vec<DynIndex>,
    pub nu: Vec<DynIndex>,
    pub nup: Vec<DynIndex>,
}

impl VertexAxes {
    pub fn new(prefix: &str, nsites: usize) -> Result<Self> {
        Ok(Self {
            omega: leg_series(&format!("{prefix}_omega"), nsites)?,
            nu: leg_series(&format!("{prefix}_nu"), nsites)?,
            nup: leg_series(&format!("{prefix}_nup"), nsites)?,
        })
    }

    pub fn site_indices(&self, site: usize) -> [DynIndex; 3] {
        [
            self.omega[site].clone(),
            self.nu[site].clone(),
            self.nup[site].clone(),
        ]
    }

    pub fn flattened_site_major(&self) -> Vec<DynIndex> {
        (0..self.omega.len())
            .flat_map(|site| self.site_indices(site))
            .collect()
    }
}

/// One Γ patch multiplied by the bubble, ready to be joined with any number of compatible F patches.
pub struct WeightedLeft {
    tree: NamedTree,
    omega: Vec<DynIndex>,
    nbar: Vec<DynIndex>,
}

/// `B = left * chi0`, element-wise in ω and in the summed frequency, with ν a spectator.
#[allow(clippy::too_many_arguments)]
pub fn weight_left(
    left_vertex: &NamedTree,
    left_axes: &VertexAxes,
    bubble: &NamedTree,
    bubble_omega: &[DynIndex],
    bubble_nbar: &[DynIndex],
    nu_out: &[DynIndex],
    options: &ContractionOptions,
) -> Result<WeightedLeft> {
    validate_fit(options)?;
    validate_vertex(left_vertex, left_axes)?;
    validate_bubble(bubble, bubble_omega, bubble_nbar, left_vertex.node_count())?;
    let nsites = left_vertex.node_count();
    if nu_out.len() != nsites {
        bail!(
            "output nu axis has {} sites, expected {nsites}",
            nu_out.len()
        );
    }

    let omega = leg_series("bse_omega_a", nsites)?;
    let omega_c = leg_series("bse_omega_c", nsites)?;
    let nbar = leg_series("bse_nbar_a", nsites)?;
    let nbar_c = leg_series("bse_nbar_c", nsites)?;

    let left = relabel_tree(
        left_vertex,
        &[
            left_axes.omega.clone(),
            left_axes.nu.clone(),
            left_axes.nup.clone(),
        ],
        &[omega.clone(), nu_out.to_vec(), nbar.clone()],
    )?;
    let bubble = relabel_tree(
        bubble,
        &[bubble_omega.to_vec(), bubble_nbar.to_vec()],
        &[omega_c.clone(), nbar_c.clone()],
    )?;

    // `hadamard` pairs the shared legs diagonally inside the operands, so the fit target is the three-leg result
    // itself (an outer product followed by copy tensors would fit a much larger intermediate).
    let pairs = (0..nsites)
        .flat_map(|site| {
            [
                (omega[site].clone(), omega_c[site].clone()),
                (nbar[site].clone(), nbar_c[site].clone()),
            ]
        })
        .collect::<Vec<_>>();
    let tree = hadamard(&left, &bubble, &pairs, &0, options.clone())
        .map_err(|error| anyhow!("weighting the left operand by the bubble: {error}"))?;
    Ok(WeightedLeft { tree, omega, nbar })
}

/// `sum_nubar B * right`, the join of a weighted Γ patch with one F patch; diagonal in ω.
pub fn join_right(
    weighted: &WeightedLeft,
    right_vertex: &NamedTree,
    right_axes: &VertexAxes,
    omega_out: &[DynIndex],
    nup_out: &[DynIndex],
    options: &ContractionOptions,
) -> Result<NamedTree> {
    validate_fit(options)?;
    validate_vertex(right_vertex, right_axes)?;
    let nsites = weighted.tree.node_count();
    if right_vertex.node_count() != nsites || omega_out.len() != nsites || nup_out.len() != nsites {
        bail!("BSE right/output site counts do not match {nsites}");
    }

    let omega_right = leg_series("bse_omega_b", nsites)?;
    let nbar_right = leg_series("bse_nbar_b", nsites)?;
    let right = relabel_tree(
        right_vertex,
        &[
            right_axes.omega.clone(),
            right_axes.nu.clone(),
            right_axes.nup.clone(),
        ],
        &[omega_right.clone(), nbar_right.clone(), nup_out.to_vec()],
    )?;

    // `partial_contract` pairs ω diagonally inside the operands and contracts only the summed frequency, so the fit
    // target is the result itself (not the whole ω-ω' block).
    let spec = PartialContractionSpec {
        contract_pairs: (0..nsites)
            .map(|site| (weighted.nbar[site].clone(), nbar_right[site].clone()))
            .collect(),
        diagonal_pairs: (0..nsites)
            .map(|site| (weighted.omega[site].clone(), omega_right[site].clone()))
            .collect(),
        output_order: None,
    };
    let joined = partial_contract(&weighted.tree, &right, &spec, &0, options.clone())?;
    // The surviving omega index is the weighted operand's; rename it to the
    // output series the caller asked for.
    joined
        .replace_indices(&weighted.omega, omega_out)
        .map_err(Into::into)
}

/// Rename the physical legs `old_series` of `source` to `new_series` (internal bond indices are renewed).
pub fn relabel_tree(
    source: &NamedTree,
    old_series: &[Vec<DynIndex>],
    new_series: &[Vec<DynIndex>],
) -> Result<NamedTree> {
    if old_series.is_empty()
        || old_series.len() != new_series.len()
        || old_series
            .iter()
            .chain(new_series)
            .any(|series| series.len() != source.node_count())
    {
        bail!("physical relabeling has wrong axis or site count");
    }
    let source = source.sim_internal_inds();
    let mut tensors = Vec::with_capacity(source.node_count());
    let mut names = Vec::with_capacity(source.node_count());
    for site in 0..source.node_count() {
        let actual = source
            .site_space(&site)
            .ok_or_else(|| anyhow!("missing site space at node {site}"))?;
        let old = old_series
            .iter()
            .map(|series| series[site].clone())
            .collect::<Vec<_>>();
        let new = new_series
            .iter()
            .map(|series| series[site].clone())
            .collect::<Vec<_>>();
        if old.iter().any(|index| !actual.contains(index)) {
            bail!("declared source axis missing at node {site}");
        }
        if old.len() != new.len() {
            bail!(
                "node {site} has {} physical indices, expected {}",
                old.len(),
                new.len()
            );
        }
        let node = source
            .node_index(&site)
            .ok_or_else(|| anyhow!("missing node {site}"))?;
        tensors.push(
            source
                .tensor(node)
                .ok_or_else(|| anyhow!("missing tensor at node {site}"))?
                .replace_indices(&old, &new)?,
        );
        names.push(site);
    }
    TreeTN::from_tensors(tensors, names).map_err(Into::into)
}

/// Split every fused site (dimension 8) into its ω, ν and ν' legs (column-major: s = b_ω + 2 b_ν + 4 b_ν').
pub fn unfuse_vertex(source: &NamedTree, prefix: &str) -> Result<(NamedTree, VertexAxes)> {
    let nsites = source.node_count();
    let axes = VertexAxes::new(prefix, nsites)?;
    let mut tensors = Vec::with_capacity(nsites);
    let mut names = Vec::with_capacity(nsites);
    for site in 0..nsites {
        let physical = source
            .site_space(&site)
            .ok_or_else(|| anyhow!("missing site space at node {site}"))?
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        if physical.len() != 1 || physical[0].dim() != 8 {
            bail!("node {site} must have one dimension-eight physical index");
        }
        let node = source
            .node_index(&site)
            .ok_or_else(|| anyhow!("missing node {site}"))?;
        tensors.push(
            source
                .tensor(node)
                .ok_or_else(|| anyhow!("missing tensor at node {site}"))?
                .unfuse_index(
                    &physical[0],
                    &axes.site_indices(site),
                    LinearizationOrder::ColumnMajor,
                )?,
        );
        names.push(site);
    }
    Ok((TreeTN::from_tensors(tensors, names)?, axes))
}

fn validate_fit(options: &ContractionOptions) -> Result<()> {
    if options.method != ContractionMethod::Fit || options.nfullsweeps == 0 {
        bail!("BSE contraction requires Fit with at least one full sweep");
    }
    Ok(())
}

fn validate_vertex(vertex: &NamedTree, axes: &VertexAxes) -> Result<()> {
    let nsites = vertex.node_count();
    if nsites == 0
        || axes.omega.len() != nsites
        || axes.nu.len() != nsites
        || axes.nup.len() != nsites
    {
        bail!("vertex axes do not match its nonempty TreeTN");
    }
    for site in 0..nsites {
        let actual = vertex
            .site_space(&site)
            .ok_or_else(|| anyhow!("missing vertex node {site}"))?;
        if actual.len() != 3
            || axes
                .site_indices(site)
                .iter()
                .any(|index| !actual.contains(index))
        {
            bail!("vertex node {site} does not contain its three declared axes");
        }
    }
    Ok(())
}

fn validate_bubble(
    bubble: &NamedTree,
    omega: &[DynIndex],
    nbar: &[DynIndex],
    nsites: usize,
) -> Result<()> {
    if bubble.node_count() != nsites || omega.len() != nsites || nbar.len() != nsites {
        bail!("bubble axes do not match the vertex site count");
    }
    Ok(())
}

fn tagged_index(dim: usize, tag: &str) -> Result<DynIndex> {
    DefaultIndex::new_dyn_with_tag(dim, tag).map_err(|error| anyhow!(error.to_string()))
}

fn leg_series(prefix: &str, nsites: usize) -> Result<Vec<DynIndex>> {
    (0..nsites)
        .map(|site| tagged_index(2, &format!("{prefix}_{site}")))
        .collect()
}
