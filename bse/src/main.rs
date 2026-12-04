//! One Bethe-Salpeter contraction of Sec. 6, monolithic or patched:
//!
//! ```text
//! Phi(nu, nu', w) = sum_k Gamma(nu, k, w) chi(k, w) F(k, nu', w)
//! chi(k, w)       = (1/beta) G(k) G((k + w - 2^(R-1)) mod 2^R)
//! ```
//!
//! for the magnetic-channel vertices of the single-impurity Anderson model (`DIR/vertices.h5`). The half-filled
//! vertices and bubble are real, so everything runs in real arithmetic. Gamma is the left factor and is weighted by the
//! bubble; the join sums over k and is diagonal in omega. Both factors are rounded to `--rtol` and, if their bond
//! dimension exceeds the caps, cut into patches along `--split` (`omega`: omega bits only; `cycle`: omega and the
//! factor's external frequency, nu for Gamma and nu' for F, alternately), with a global error budget. A cap above the
//! bond dimension gives the monolithic contraction. The result is compared with the exact contraction
//! at the points of `DIR/reference.csv`; one row of results is appended to `--csv`.
//!
//! ```text
//! bse --dir data --csv out/runs.csv --label test --rtol 1e-8 --cap 100000 --cap-right 100000 --initial-max-bond 9
//! ```
//!
//! The peak memory of the contraction is measured by resetting the kernel's high-water mark just before it (Linux).

mod bse;
mod bubble;
mod io;
mod pairs;
mod patching;

use std::io::Write;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use num_complex::Complex64;
use tensor4all_core::SvdTruncationPolicy;
use tensor4all_treetn::contraction::ContractionOptions;
use tensor4all_treetn::tensor_train_to_treetn;

use bse::{NamedTree, VertexAxes};
use bubble::{grid_bubble_tree, BubbleOptions};
use io::read_fused_train_real;
use pairs::{contract_pairs, split_order};

struct Config {
    dir: String,
    csv: String,
    label: String,
    rtol: f64,
    cap: usize,
    cap_right: usize,
    split: String,
    initial_max_bond: usize,
    contract_max_bond: usize,
    bubble_tol: f64,
    machine: String,
}

fn parse() -> Result<Config> {
    let mut cfg = Config {
        dir: "data".into(),
        csv: "out/runs.csv".into(),
        label: "run".into(),
        rtol: 1e-8,
        cap: 100_000,
        cap_right: 100_000,
        split: "omega".into(),
        initial_max_bond: 5,
        contract_max_bond: 4096,
        bubble_tol: 1e-10,
        machine: String::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut next = || args.next().ok_or_else(|| anyhow!("{arg} needs a value"));
        match arg.as_str() {
            "--dir" => cfg.dir = next()?,
            "--csv" => cfg.csv = next()?,
            "--label" => cfg.label = next()?,
            "--rtol" => cfg.rtol = next()?.parse()?,
            "--cap" => cfg.cap = next()?.parse()?,
            "--cap-right" => cfg.cap_right = next()?.parse()?,
            "--split" => cfg.split = next()?,
            "--initial-max-bond" => cfg.initial_max_bond = next()?.parse()?,
            "--contract-max-bond" => cfg.contract_max_bond = next()?.parse()?,
            "--bubble-tol" => cfg.bubble_tol = next()?.parse()?,
            "--machine" => cfg.machine = next()?,
            other => bail!("unknown argument {other}"),
        }
    }
    Ok(cfg)
}

/// The `r` binary digits of `value`, most significant first.
fn bits(value: usize, r: usize) -> Vec<usize> {
    (0..r).map(|site| (value >> (r - 1 - site)) & 1).collect()
}

/// A field of /proc/self/status (VmRSS, VmHWM) in GiB.
fn status_gib(field: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                line.strip_prefix(field)?
                    .strip_prefix(':')?
                    .split_whitespace()
                    .next()?
                    .parse::<f64>()
                    .ok()
            })
        })
        .map_or(f64::NAN, |kib| kib / (1024.0 * 1024.0))
}

fn load_vertex(file: &hdf5_metno::File, name: &str) -> Result<(NamedTree, VertexAxes)> {
    let fused = tensor_train_to_treetn(&read_fused_train_real(file, &format!("{name}/cores"))?)?.0;
    bse::unfuse_vertex(&fused, name)
}

/// One reference point: jackknife block, (omega, nu, nu') indices and the exact value.
struct Point {
    block: usize,
    omega: usize,
    nu: usize,
    nup: usize,
    value: Complex64,
}

fn load_reference(path: &std::path::Path) -> Result<Vec<Point>> {
    let text = std::fs::read_to_string(path)?;
    text.lines()
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() != 6 {
                bail!("bad reference line {line:?}");
            }
            Ok(Point {
                block: f[0].parse()?,
                omega: f[1].parse()?,
                nu: f[2].parse()?,
                nup: f[3].parse()?,
                value: Complex64::new(f[4].parse()?, f[5].parse()?),
            })
        })
        .collect()
}

/// Relative L2 error over all points and its jackknife standard error over blocks.
fn relative_error(points: &[Point], values: &[Complex64]) -> (f64, f64) {
    let blocks = points.iter().map(|p| p.block).max().map_or(0, |b| b + 1);
    let mut num = vec![0.0; blocks];
    let mut den = vec![0.0; blocks];
    for (p, v) in points.iter().zip(values) {
        num[p.block] += (v - p.value).norm_sqr();
        den[p.block] += p.value.norm_sqr();
    }
    let (tn, td): (f64, f64) = (num.iter().sum(), den.iter().sum());
    let full = (tn / td).sqrt();
    let loo: Vec<f64> = (0..blocks)
        .map(|b| ((tn - num[b]) / (td - den[b])).sqrt())
        .collect();
    let mean = loo.iter().sum::<f64>() / blocks as f64;
    let var =
        loo.iter().map(|x| (x - mean).powi(2)).sum::<f64>() * (blocks as f64 - 1.0) / blocks as f64;
    (full, var.sqrt())
}

fn main() -> Result<()> {
    let cfg = parse()?;
    let started = Instant::now();
    let dir = std::path::Path::new(&cfg.dir);
    let file = hdf5_metno::File::open(dir.join("vertices.h5"))
        .map_err(|error| anyhow!("opening vertices: {error}"))?;
    let beta: f64 = file
        .attr("beta")
        .and_then(|a| a.read_scalar())
        .map_err(|error| anyhow!("reading beta: {error}"))?;
    let g_re: Vec<f64> = file
        .dataset("G_re")
        .and_then(|d| d.read_raw())
        .map_err(|e| anyhow!("{e}"))?;
    let g_im: Vec<f64> = file
        .dataset("G_im")
        .and_then(|d| d.read_raw())
        .map_err(|e| anyhow!("{e}"))?;
    let green: Vec<Complex64> = g_re
        .iter()
        .zip(&g_im)
        .map(|(&re, &im)| Complex64::new(re, im))
        .collect();
    let (gamma_tree, gamma_axes) = load_vertex(&file, "Gamma")?;
    let (full_tree, full_axes) = load_vertex(&file, "F")?;
    let r = gamma_axes.omega.len();
    let n = 1usize << r;
    if green.len() != n {
        bail!("G has {} values, expected {n}", green.len());
    }
    let reference = load_reference(&dir.join("reference.csv"))?;
    let load_s = started.elapsed().as_secs_f64();

    // chi(k, w) = (1/beta) G(k) G((k + w - n/2) mod n); real at half filling (G(iν) is imaginary)
    let started = Instant::now();
    let chi_value = move |w: usize, k: usize| green[k] * green[(k + w + n - n / 2) % n] / beta;
    let bubble_options = BubbleOptions {
        tolerance: cfg.bubble_tol,
        max_bond_dim: 4096,
        max_iter: 30,
    };
    let samples = || (0..n).flat_map(|w| (0..n).step_by(17).map(move |k| (w, k)));
    let scale = samples()
        .map(|(w, k)| chi_value(w, k).norm())
        .fold(0.0_f64, f64::max);
    let worst = samples()
        .map(|(w, k)| chi_value(w, k).im.abs())
        .fold(0.0_f64, f64::max);
    if worst > 1e-13 * scale {
        bail!("the bubble has imaginary parts up to {worst:e} (max |chi| {scale:e})");
    }
    let (bubble, bubble_omega, bubble_nbar) =
        grid_bubble_tree(r, &bubble_options, move |w, k| chi_value(w, k).re)?;
    let bubble_s = started.elapsed().as_secs_f64();
    let bubble_rank = bubble.link_dims().into_iter().max().unwrap_or(1);

    // rounding and patching of both factors (global error budget, split orders as given)
    let started = Instant::now();
    let left_order = split_order(&cfg.split, &gamma_axes, &gamma_axes.nu)?;
    let right_order = split_order(&cfg.split, &full_axes, &full_axes.nup)?;
    let (left, left_root) =
        patching::partition(gamma_tree, gamma_axes, cfg.cap, cfg.rtol, &left_order)?;
    let (right, right_root) =
        patching::partition(full_tree, full_axes, cfg.cap_right, cfg.rtol, &right_order)?;
    let partition_s = started.elapsed().as_secs_f64();
    let pairs = left.compatible_pairs(&right);
    eprintln!(
        "{}: Gamma {} patches (bond {}, unpatched {}), F {} patches (bond {}, unpatched {}), {pairs} pairs, bubble rank {bubble_rank}",
        cfg.label,
        left.len(),
        left.max_bond_dim(),
        left_root,
        right.len(),
        right.max_bond_dim(),
        right_root
    );

    // the contraction: every compatible pair by variational fitting, one after another
    let contract_tol = cfg.rtol / 10.0;
    let policy = SvdTruncationPolicy::new(contract_tol * contract_tol / (r.max(2) - 1) as f64)
        .with_squared_values()
        .with_discarded_tail_sum();
    let options = ContractionOptions::fit()
        .with_nfullsweeps(1)
        .with_svd_policy(policy)
        .with_convergence_tol(contract_tol)
        .with_max_bond_dim(cfg.contract_max_bond)
        .with_initial_max_bond_dim(cfg.initial_max_bond);
    let build_peak = status_gib("VmHWM");
    let reset = std::fs::write("/proc/self/clear_refs", "5").is_ok();
    let (output, stats) = contract_pairs(
        &left,
        &right,
        &bubble,
        &bubble_omega,
        &bubble_nbar,
        &options,
    )?;
    let contract_peak = if reset { status_gib("VmHWM") } else { f64::NAN };
    let output_rank = output.max_bond_dim();
    if output_rank >= cfg.contract_max_bond {
        eprintln!("  WARNING: output rank {output_rank} reached --contract-max-bond");
    }

    let values = reference
        .iter()
        .map(|p| output.evaluate(&bits(p.omega, r), &bits(p.nu, r), &bits(p.nup, r)))
        .collect::<Result<Vec<_>>>()?;
    let (err, se) = relative_error(&reference, &values);
    eprintln!(
        "  weighting {:.2} s, contraction {:.2} s, output rank {output_rank}, contraction peak {contract_peak:.2} GiB, \
error {err:.3e} +/- {se:.1e}",
        stats.preweight_s, stats.join_s
    );

    let fresh = !std::path::Path::new(&cfg.csv).exists();
    if let Some(parent) = std::path::Path::new(&cfg.csv).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut csv = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&cfg.csv)?;
    if fresh {
        writeln!(
            csv,
            "label,machine,rtol,cap,cap_right,split,initial_max_bond,bubble_tol,bubble_rank,\
root_bond_left,root_bond_right,left_patches,left_bond,right_patches,right_bond,pairs,load_s,bubble_s,partition_s,\
preweight_s,join_s,output_rank,contract_peak_gib,peak_rss_gib,rel_l2,jackknife_se"
        )?;
    }
    writeln!(
        csv,
        "{},{},{:e},{},{},{},{},{:e},{bubble_rank},{},{},{},{},{},{},{pairs},{load_s:.3},{bubble_s:.3},\
{partition_s:.3},{:.4},{:.4},{output_rank},{contract_peak:.3},{:.3},{err:.6e},{se:.3e}",
        cfg.label,
        cfg.machine,
        cfg.rtol,
        cfg.cap,
        cfg.cap_right,
        cfg.split,
        cfg.initial_max_bond,
        cfg.bubble_tol,
        left_root,
        right_root,
        left.len(),
        left.max_bond_dim(),
        right.len(),
        right.max_bond_dim(),
        stats.preweight_s,
        stats.join_s,
        status_gib("VmHWM").max(build_peak),
    )?;
    Ok(())
}
