//! Threads and vector instructions.

use std::sync::OnceLock;

use faer::Par;
use rayon::prelude::*;

/// The pool: `SCIERS_NUM_THREADS` threads, else `NUMERS_NUM_THREADS`, else one per logical
/// processor. None for one thread, and in a child process after `fork`, which has none of the
/// threads of its parent (so rayon's global pool would hang there).
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<(rayon::ThreadPool, u32)>> = OnceLock::new();
    let (pool, pid) = POOL
        .get_or_init(|| {
            let n = ["SCIERS_NUM_THREADS", "NUMERS_NUM_THREADS"]
                .iter()
                .find_map(|v| std::env::var(v).ok()?.trim().parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
            if n < 2 {
                return None;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("sciers-{i}"))
                .build()
                .ok()?;
            Some((pool, std::process::id()))
        })
        .as_ref()?;
    (*pid == std::process::id()).then_some(pool)
}

/// The order of a matrix from which its factorization pays for waking the threads.
const ORDER: usize = 256;

/// `f` on the pool when matrices of order `n` are worth it, told how parallel to be.
///
/// The parallelism is always passed on explicitly: faer's process-wide setting is not ours, and
/// numers changes it in its own calls.
pub(crate) fn with<R: Send>(n: usize, f: impl FnOnce(Par) -> R + Send) -> R {
    match (n >= ORDER).then(pool).flatten() {
        Some(pool) => pool.install(|| f(Par::rayon(pool.current_num_threads()))),
        None => f(Par::Seq),
    }
}

/// The number of elementary operations from which they pay for waking the threads.
pub(crate) const WORK: usize = 1 << 17;

/// `f` on every item with its index, on the pool if there is enough `work`.
pub(crate) fn for_each<T: Send>(items: Vec<T>, work: usize, f: impl Fn(usize, T) + Sync + Send) {
    // `with` asks for the order of a matrix; any large one stands for "enough".
    let order = if work >= WORK { usize::MAX } else { 0 };
    with(order, |par| match par {
        Par::Seq => items.into_iter().enumerate().for_each(|(i, x)| f(i, x)),
        _ => items.into_par_iter().enumerate().for_each(|(i, x)| f(i, x)),
    })
}

/// `f`, compiled for the vector instructions of this processor.
#[inline(always)]
pub(crate) fn simd<R>(f: impl FnOnce() -> R) -> R {
    faer::traits::pulp::Arch::new().dispatch(f)
}
