//! Patched factors, their compatible pairs, and the pairwise contraction.
//!
//! A patch of Γ and a patch of F are compatible if their ω ranges overlap and the summed frequency agrees: Γ's ν' and
//! F's ν are summed over and never split, so in practice only ω decides. Each compatible pair is contracted as one
//! BSE step (`B = Γ_patch χ0`, then `B F_patch` summed over the internal frequency), and the result is kept as one
//! term per pair on its output patch. The pairs are contracted one after another; `B` is built once per Γ patch.

use std::time::Instant;

use anyhow::{bail, Result};
use num_complex::Complex64;
use tensor4all_core::{ColMajorArrayRef, DynIndex};
use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
use tensor4all_treetn::contraction::ContractionOptions;

use crate::bse::{self, NamedTree, VertexAxes};

/// A vertex cut into patches (a single patch for the monolith).
#[derive(Clone, Debug)]
pub struct PartitionedVertex {
    pub r: usize,
    pub axes: VertexAxes,
    pub partition: PartitionedTreeTN<usize>,
}

impl PartitionedVertex {
    pub fn len(&self) -> usize {
        self.partition.len()
    }

    pub fn max_bond_dim(&self) -> usize {
        self.partition
            .values()
            .map(SubDomainTreeTN::max_bond_dim)
            .max()
            .unwrap_or(1)
    }

    /// Number of compatible pairs with the patches of `other`.
    pub fn compatible_pairs(&self, other: &Self) -> usize {
        self.partition
            .values()
            .flat_map(|left| {
                other.partition.values().filter(move |right| {
                    compatible(left.projector(), &self.axes, right.projector(), &other.axes)
                })
            })
            .count()
    }
}

/// The split order of a factor: `omega` (ω bits only) or `cycle` (ω and the factor's external frequency
/// alternately, most significant bit first; `external` is ν for Γ and ν' for F).
pub fn split_order(split: &str, axes: &VertexAxes, external: &[DynIndex]) -> Result<Vec<DynIndex>> {
    match split {
        "omega" => Ok(axes.omega.clone()),
        "cycle" => Ok((0..axes.omega.len())
            .flat_map(|site| [axes.omega[site].clone(), external[site].clone()])
            .collect()),
        _ => bail!("unknown split {split:?} (omega or cycle)"),
    }
}

/// One term of the result: the contraction of one pair, on its output patch.
struct Term {
    subdomain: SubDomainTreeTN<usize>,
    axes: VertexAxes,
}

impl Term {
    fn evaluate(&self, omega: &[usize], nu: &[usize], nup: &[usize]) -> Result<Complex64> {
        let r = self.axes.omega.len();
        for site in 0..r {
            for (index, coordinate) in [
                (&self.axes.omega[site], omega[site]),
                (&self.axes.nu[site], nu[site]),
                (&self.axes.nup[site], nup[site]),
            ] {
                if self
                    .subdomain
                    .projector()
                    .get(index)
                    .is_some_and(|fixed| fixed != coordinate)
                {
                    return Ok(Complex64::new(0.0, 0.0));
                }
            }
        }
        let indices = self.axes.flattened_site_major();
        let values = (0..r)
            .flat_map(|site| [omega[site], nu[site], nup[site]])
            .collect::<Vec<_>>();
        let shape = [indices.len(), 1];
        let batch = ColMajorArrayRef::new(&values, &shape)?;
        let evaluated = self.subdomain.data().evaluate(&indices, batch)?;
        let value = &evaluated[0];
        Ok(Complex64::new(value.real(), value.imag()))
    }
}

/// The result of the patched contraction: a sum of terms, one per compatible pair.
pub struct PatchedResult {
    terms: Vec<Term>,
}

impl PatchedResult {
    pub fn max_bond_dim(&self) -> usize {
        self.terms
            .iter()
            .map(|term| term.subdomain.max_bond_dim())
            .max()
            .unwrap_or(1)
    }

    /// Value at (ω, ν, ν') given by their bits, most significant first.
    pub fn evaluate(&self, omega: &[usize], nu: &[usize], nup: &[usize]) -> Result<Complex64> {
        self.terms
            .iter()
            .try_fold(Complex64::new(0.0, 0.0), |sum, term| {
                Ok(sum + term.evaluate(omega, nu, nup)?)
            })
    }
}

/// Times of the two stages of the contraction.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Wall time of the weighted intermediates `B = Γ_patch χ0`.
    pub preweight_s: f64,
    /// Wall time of the joins `B F_patch`.
    pub join_s: f64,
}

/// Contract every compatible pair of patches of `left` (Γ) and `right` (F) with the bubble, one after another.
pub fn contract_pairs(
    left: &PartitionedVertex,
    right: &PartitionedVertex,
    bubble: &NamedTree,
    bubble_omega: &[DynIndex],
    bubble_nbar: &[DynIndex],
    options: &ContractionOptions,
) -> Result<(PatchedResult, Stats)> {
    if left.r != right.r || bubble.node_count() != left.r {
        bail!("left, right, and bubble site counts must match");
    }
    let output_axes = VertexAxes::new("patched_bse_out", left.r)?;
    let left_patches = left.partition.values().collect::<Vec<_>>();
    let right_patches = right.partition.values().collect::<Vec<_>>();
    let total = left.compatible_pairs(right);
    let mut stats = Stats::default();
    let mut terms = Vec::new();
    let start = Instant::now();
    for (i, left_patch) in left_patches.iter().enumerate() {
        let partners: Vec<_> = right_patches
            .iter()
            .filter(|right_patch| {
                compatible(
                    left_patch.projector(),
                    &left.axes,
                    right_patch.projector(),
                    &right.axes,
                )
            })
            .collect();
        if partners.is_empty() {
            continue;
        }
        // B = left_patch * chi0, built once and used for every partner
        let started = Instant::now();
        let weighted = bse::weight_left(
            left_patch.data(),
            &left.axes,
            bubble,
            bubble_omega,
            bubble_nbar,
            &output_axes.nu,
            options,
        )?;
        stats.preweight_s += started.elapsed().as_secs_f64();
        for right_patch in partners {
            let started = Instant::now();
            let tree = bse::join_right(
                &weighted,
                right_patch.data(),
                &right.axes,
                &output_axes.omega,
                &output_axes.nup,
                options,
            )?;
            stats.join_s += started.elapsed().as_secs_f64();
            let projector = output_projector(
                left_patch.projector(),
                &left.axes,
                right_patch.projector(),
                &right.axes,
                &output_axes,
            )?;
            terms.push(Term {
                subdomain: SubDomainTreeTN::new(tree, projector)?,
                axes: output_axes.clone(),
            });
        }
        eprintln!(
            "    patch {}/{}: {}/{total} pairs, {:.0} s",
            i + 1,
            left_patches.len(),
            terms.len(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok((PatchedResult { terms }, stats))
}

fn fixed_bits(projector: &Projector, axes: &VertexAxes, site: usize) -> [Option<usize>; 3] {
    [
        projector.get(&axes.omega[site]),
        projector.get(&axes.nu[site]),
        projector.get(&axes.nup[site]),
    ]
}

/// Γ's ω must agree with F's ω, and Γ's ν' (summed) with F's ν (summed), wherever both are fixed.
fn compatible(
    left: &Projector,
    left_axes: &VertexAxes,
    right: &Projector,
    right_axes: &VertexAxes,
) -> bool {
    (0..left_axes.omega.len()).all(|site| {
        let a = fixed_bits(left, left_axes, site);
        let b = fixed_bits(right, right_axes, site);
        a[0].zip(b[0]).is_none_or(|(x, y)| x == y) && a[2].zip(b[1]).is_none_or(|(x, y)| x == y)
    })
}

/// The output patch of a pair: ω from either factor, ν from Γ, ν' from F.
fn output_projector(
    left: &Projector,
    left_axes: &VertexAxes,
    right: &Projector,
    right_axes: &VertexAxes,
    output_axes: &VertexAxes,
) -> Result<Projector> {
    let mut pairs = Vec::new();
    for site in 0..left_axes.omega.len() {
        let a = fixed_bits(left, left_axes, site);
        let b = fixed_bits(right, right_axes, site);
        for (index, value) in [
            (&output_axes.omega[site], a[0].or(b[0])),
            (&output_axes.nu[site], a[1]),
            (&output_axes.nup[site], b[2]),
        ] {
            if let Some(value) = value {
                pairs.push((index.clone(), value));
            }
        }
    }
    Projector::from_pairs(pairs).map_err(Into::into)
}
