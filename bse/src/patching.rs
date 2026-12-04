//! Rounding and patching of one factor (the SVD variant of adaptive patching, Sec. 3 of the paper).
//!
//! The tensor train is orthogonalized once and rounded by one left-to-right sweep of one-site SVDs. A node of the patch
//! tree at depth d is rounded with the share 2^-d of the global budget (τ ‖F‖)², spread evenly over the bonds. If its
//! bond dimension exceeds the cap, it is cut in two along the next index of the split order, and both halves are
//! treated the same way; otherwise it is kept as a patch. A half whose whole weight is within its share is dropped.

use anyhow::{anyhow, bail, Result};
use tensor4all_core::{
    contract, factorize, Canonical, DynIndex, FactorizeOptions, SvdTruncationPolicy, TensorIndex,
};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_treetn::CanonicalizationOptions;

use crate::bse::{NamedTree, VertexAxes};
use crate::pairs::PartitionedVertex;

/// Squared norm of a chain whose orthogonality center is node `center`
/// (the norm of the center tensor).
fn center_norm2(tree: &NamedTree, center: usize) -> Result<f64> {
    let node = tree
        .node_index(&center)
        .ok_or_else(|| anyhow!("missing node {center}"))?;
    let tensor = tree
        .tensor(node)
        .ok_or_else(|| anyhow!("missing tensor at node {center}"))?;
    tensor
        .norm_squared()
        .map_err(|error| anyhow!("norm of node {center}: {error}"))
}

/// Orthogonalize the chain towards node 0 (every other node right-orthogonal)
/// and return its squared norm.
pub fn orthogonalize_left_end(tree: &mut NamedTree) -> Result<f64> {
    tree.canonicalize_mut([0usize], CanonicalizationOptions::forced())
        .map_err(|error| anyhow!("orthogonalizing towards node 0: {error}"))?;
    center_norm2(tree, 0)
}

/// One left-to-right sweep of truncated one-site SVDs over a chain that is
/// orthogonal towards node 0: each bond discards at most `per_bond` squared
/// weight (absolute). Leaves the chain orthogonal towards the last node.
pub fn sweep_round(tree: &mut NamedTree, per_bond: f64) -> Result<()> {
    let length = tree.node_count();
    let policy = SvdTruncationPolicy::new(per_bond.max(0.0))
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let options = FactorizeOptions::svd()
        .with_canonical(Canonical::Left)
        .with_svd_policy(policy);
    for site in 0..length.saturating_sub(1) {
        let next = site + 1;
        let node_a = tree
            .node_index(&site)
            .ok_or_else(|| anyhow!("missing node {site}"))?;
        let node_b = tree
            .node_index(&next)
            .ok_or_else(|| anyhow!("missing node {next}"))?;
        let edge = tree
            .edge_between(&site, &next)
            .ok_or_else(|| anyhow!("no edge between nodes {site} and {next}"))?;
        let bond = tree
            .bond_index(edge)
            .ok_or_else(|| anyhow!("missing bond {site}-{next}"))?
            .clone();
        let tensor_a = tree
            .tensor(node_a)
            .ok_or_else(|| anyhow!("missing tensor at node {site}"))?;
        let left_inds: Vec<DynIndex> = tensor_a
            .external_indices()
            .iter()
            .filter(|index| *index != &bond)
            .cloned()
            .collect();
        let factors = factorize(tensor_a, &left_inds, &options)
            .map_err(|error| anyhow!("rounding node {site}: {error}"))?;
        let tensor_b = tree
            .tensor(node_b)
            .ok_or_else(|| anyhow!("missing tensor at node {next}"))?;
        let new_b = contract(&[&factors.right, tensor_b])
            .map_err(|error| anyhow!("absorbing into node {next}: {error}"))?;
        tree.replace_edge_bond(edge, factors.bond_index.clone())?;
        tree.replace_tensor(node_a, factors.left)?;
        tree.replace_tensor(node_b, new_b)?;
        tree.set_ortho_towards(&factors.bond_index, Some(next));
        tree.set_canonical_region([next])?;
    }
    Ok(())
}

fn max_bond(tree: &NamedTree) -> usize {
    tree.link_dims().into_iter().max().unwrap_or(1)
}

/// Round `tree` to relative tolerance `tolerance` and cut it into patches of bond dimension at most `cap`, splitting a
/// node at depth d along `order[d]`. Returns the patches and the bond dimension of the rounded, unpatched train.
pub fn partition(
    tree: NamedTree,
    axes: VertexAxes,
    cap: usize,
    tolerance: f64,
    order: &[DynIndex],
) -> Result<(PartitionedVertex, usize)> {
    if cap == 0 {
        bail!("patch rank cap must be positive");
    }
    let r = tree.node_count();
    if axes.omega.len() != r || axes.nu.len() != r || axes.nup.len() != r {
        bail!("vertex axes do not match TreeTN node count");
    }
    let mut root_bond = 0;
    let mut root = tree;
    let norm2 = orthogonalize_left_end(&mut root)?;
    let budget = tolerance * tolerance * norm2;
    let bonds = r.saturating_sub(1).max(1) as f64;

    // (depth, fixed (index, value) pairs of order[0..depth], tree, orthogonal);
    // the root is already orthogonal
    type Work = (usize, Vec<(DynIndex, usize)>, NamedTree, bool);
    let mut work: Vec<Work> = vec![(0, Vec::new(), root, true)];
    let mut patches = Vec::new();
    while let Some((depth, prefix, mut node, orthogonal)) = work.pop() {
        let share = budget / f64::powi(2.0, depth as i32);
        if orthogonal {
            sweep_round(&mut node, share / bonds)?;
        } else {
            let weight = orthogonalize_left_end(&mut node)?;
            if weight <= share {
                continue;
            }
            sweep_round(&mut node, share / bonds)?;
        }
        let bond = max_bond(&node);
        if depth == 0 {
            root_bond = bond;
        }
        let projector = Projector::from_pairs(prefix.iter().cloned())?;
        if bond <= cap || depth >= order.len() {
            // `SubDomainTreeTN::new` re-applies the mask, so round-off in the
            // projected entries does not survive.
            patches.push(SubDomainTreeTN::new(node, projector)?);
            continue;
        }
        let parent = SubDomainTreeTN::new(node, projector)?;
        for value in 0..2 {
            let split = Projector::from_pairs([(order[depth].clone(), value)])?;
            if let Some(child) = parent.project(&split)? {
                let mut child_prefix = prefix.clone();
                child_prefix.push((order[depth].clone(), value));
                work.push((depth + 1, child_prefix, child.data().clone(), false));
            }
        }
    }
    if patches.is_empty() {
        bail!("every patch was dropped (tolerance too large?)");
    }
    let partition = PartitionedTreeTN::from_subdomains(patches)?;
    Ok((PartitionedVertex { r, axes, partition }, root_bond))
}
