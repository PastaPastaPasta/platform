//! Periodic shielded (Orchard) note sync coordinator. Spends are
//! detected during the note scan (scan-based nullifier matching),
//! so there is no separate nullifier-sync pass.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use dash_async::ThreadRegistry;

use crate::events::PlatformEventManager;
use crate::manager::sync_loop::{
    start_sync_loop, sync_controls, Admission, SyncCoordinator, SyncLoop,
};
use crate::manager::{QuiesceGuard, WalletWorker, COORDINATOR_DRAIN_BUDGET};
use crate::wallet::platform_wallet::WalletId;
use crate::wallet::shielded::coordinator::{HeightlessAnchorEvidence, PrunedAnchorEvidence};
use crate::wallet::shielded::{NetworkShieldedCoordinator, ShieldedSyncSummary, SubwalletId};

/// Default cadence — 60s. Shielded sync is heavier than address sync (chunked at 2048 entries with
/// trial decryption per entry), so this is conservative compared to the 15s address-sync cadence.
pub const DEFAULT_SYNC_INTERVAL_SECS: u64 = 60;

/// Outcome of syncing a single wallet in a shielded sync pass.
#[derive(Debug)]
pub enum WalletShieldedOutcome {
    /// Successful sync. Carries the per-wallet sync summary
    /// (`new_notes`, `total_scanned`, `newly_spent`, current `balance`).
    Ok(ShieldedSyncSummary),
    /// Either the wallet has no bound shielded sub-wallet (skipped) or the sync failed. The string
    /// is empty for "skipped" and carries an error message otherwise.
    Skipped,
    /// Error message from a failed sync.
    Err(String),
}

impl WalletShieldedOutcome {
    pub fn is_ok(&self) -> bool {
        matches!(self, WalletShieldedOutcome::Ok(_))
    }

    pub fn is_skipped(&self) -> bool {
        matches!(self, WalletShieldedOutcome::Skipped)
    }
}

/// Summary of one full shielded sync pass across every registered
/// wallet.
#[derive(Debug, Default)]
pub struct ShieldedSyncPassSummary {
    /// Per-wallet outcomes keyed by `WalletId`.
    pub wallet_results: BTreeMap<WalletId, WalletShieldedOutcome>,
    /// Unix seconds at which the pass completed. `0` means "no pass ran" (e.g. a concurrent pass
    /// was already in flight and we skipped).
    pub sync_unix_seconds: u64,
    /// The evidence the pass judged anchors by, for a host that judges its own held spends by the
    /// same rule. `None` unless the pass is the last completed one
    /// ([`NetworkShieldedCoordinator::last_completed_pass`]), read Platform's recorded anchor set
    /// before its note scan, and the scan covers a height.
    pub evidence: Option<ShieldedPassEvidence>,
}

/// One sync pass, unique within the process and increasing in the order the passes start. Not kept
/// across a restart: evidence is never persisted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShieldedPassId(u64);

impl ShieldedPassId {
    pub(crate) fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

/// How a held nullifier reads in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldNullifierState {
    /// A note of a subwallet the last completed pass scanned carries it and is not marked spent.
    Unspent,
    /// A note of a subwallet the last completed pass scanned carries it and is marked spent.
    Spent,
    /// No such note carries it (a token pool's notes are not read), no pass has completed, it was
    /// not asked for, or the store did not read.
    Unknown,
}

/// Held nullifiers as read in the store ([`NetworkShieldedCoordinator::read_held_nullifiers`]),
/// with the last pass completed when they were read.
#[derive(Debug, Clone)]
pub struct ShieldedPassNullifiers {
    pass_id: Option<ShieldedPassId>,
    states: BTreeMap<[u8; 32], HeldNullifierState>,
}

impl ShieldedPassNullifiers {
    pub(crate) fn new(
        pass_id: Option<ShieldedPassId>,
        states: BTreeMap<[u8; 32], HeldNullifierState>,
    ) -> Self {
        Self { pass_id, states }
    }

    /// The last pass completed when these were read; `None` when none was
    /// ([`NetworkShieldedCoordinator::last_completed_pass`]).
    pub fn pass_id(&self) -> Option<ShieldedPassId> {
        self.pass_id
    }

    pub fn state(&self, nullifier: &[u8; 32]) -> HeldNullifierState {
        self.states
            .get(nullifier)
            .copied()
            .unwrap_or(HeldNullifierState::Unknown)
    }
}

/// A spend the host holds whose anchor's height it does not know, fed to the next passes
/// ([`NetworkShieldedCoordinator::set_host_heightless_spends`]): the subwallet whose notes it
/// spends, its anchor and its nullifiers. The pass bounds the anchor's tree from the store's own
/// notes and tree, never from anything else the host has. Only a spend saved before this build
/// first opened the store qualifies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostHeightlessSpend {
    pub subwallet: SubwalletId,
    pub anchor: [u8; 32],
    pub nullifiers: Vec<[u8; 32]>,
}

/// The heightless spends a pass was fed: per anchor, the nullifiers of every host spend whose notes
/// the store held, each of them, in the named subwallet before the scan.
pub(crate) type FedHeightlessSpends = BTreeMap<[u8; 32], BTreeSet<[u8; 32]>>;

/// The evidence one sync pass judged anchors by: the credit pool's recorded anchor set read before
/// its note scan, the heights the set and the scan were proved at, the pass's bounds on the trees
/// of anchors named without their heights, and the host's heightless spends it fed into those
/// bounds.
///
/// Built only by a pass, whose own release judges by this same value. Its judgement is
/// [`Self::proves_pruned`], the coordinator's own rule; the heights are there to report, not to
/// compare. The coordinator releases nothing on a host's behalf from it.
#[derive(Debug, Clone)]
pub struct ShieldedPassEvidence {
    pass_id: ShieldedPassId,
    recorded: Arc<HashSet<[u8; 32]>>,
    anchor_set_height: u64,
    /// Always known in evidence a summary reports.
    scan_covered_height: Option<u64>,
    heightless: Option<HeightlessAnchorEvidence>,
    fed: FedHeightlessSpends,
}

impl ShieldedPassEvidence {
    pub(crate) fn new(
        pass_id: ShieldedPassId,
        recorded: HashSet<[u8; 32]>,
        anchor_set_height: u64,
        scan_covered_height: Option<u64>,
        heightless: Option<HeightlessAnchorEvidence>,
        fed: FedHeightlessSpends,
    ) -> Self {
        Self {
            pass_id,
            recorded: Arc::new(recorded),
            anchor_set_height,
            scan_covered_height,
            heightless,
            fed,
        }
    }

    pub(crate) fn rule(&self) -> PrunedAnchorEvidence<'_> {
        PrunedAnchorEvidence {
            recorded: &self.recorded,
            height: self.anchor_set_height,
            scan_covered_height: self.scan_covered_height,
            heightless: self.heightless.as_ref(),
        }
    }

    pub(crate) fn covers_a_height(&self) -> bool {
        self.scan_covered_height.is_some()
    }

    #[cfg(test)]
    pub(crate) fn fed(&self) -> &FedHeightlessSpends {
        &self.fed
    }

    /// The pass, the height its anchor set was proved at (Ha) and the height its note scan covers
    /// (Hn), both from response metadata.
    pub fn heights(&self) -> (ShieldedPassId, u64, u64) {
        (
            self.pass_id,
            self.anchor_set_height,
            self.scan_covered_height.unwrap_or(0),
        )
    }

    /// The set's height when the set holds `anchor`: a height to keep as the anchor's for one taken
    /// without its own. `None` when the set lacks it: no height is known then.
    pub fn anchor_recorded_at(&self, anchor: &[u8; 32]) -> Option<u64> {
        self.recorded
            .contains(anchor)
            .then_some(self.anchor_set_height)
    }

    /// Whether a spend built on the credit pool's `anchor` is proven unable to execute after this
    /// pass, with anything it did at or below the set's height seen by the pass's scan: the
    /// coordinator's release rule, judged on this pass's evidence. A token pool's anchor is never
    /// in the set and must not be judged here.
    ///
    /// `anchor_height` is a height Platform's set is known to have held `anchor` at: the height of
    /// the set the spend took it from, or [`Self::anchor_recorded_at`] of an earlier pass. An
    /// anchor with no known height is judged only by
    /// [`Self::proves_heightless_spend_cannot_execute`].
    ///
    /// The spend's nullifiers must still read unspent in store state no older than this pass
    /// ([`Self::proves_spend_cannot_execute`]).
    pub fn proves_pruned(&self, anchor: &[u8; 32], anchor_height: u64) -> bool {
        self.rule().proves_pruned(anchor, Some(anchor_height))
    }

    /// Whether a spend of `nullifiers` built on `anchor` is proven never to execute: `reading` was
    /// taken with this pass the last completed one, every one of `nullifiers` reads
    /// [`HeldNullifierState::Unspent`] in it, and [`Self::proves_pruned`] holds.
    ///
    /// A spend without nullifiers is never proven. An `Unspent` read means no spend showed in the
    /// range the pass scanned; below a watermark restored from the host, it trusts that the host's
    /// snapshot of notes and watermark was consistent. Parsing the anchor from the spend's signed
    /// bytes, the host's own records of the nullifiers, settling under the guard that keeps the
    /// next pass from starting, and the durable settle before the hold lifts stay with the host.
    pub fn proves_spend_cannot_execute(
        &self,
        reading: &ShieldedPassNullifiers,
        anchor: &[u8; 32],
        anchor_height: u64,
        nullifiers: &[[u8; 32]],
    ) -> bool {
        self.reads_unspent(reading, nullifiers) && self.proves_pruned(anchor, anchor_height)
    }

    /// [`Self::proves_spend_cannot_execute`] for a spend whose anchor's height is not known: the
    /// pool was proved to have reached the anchor's tree at or below the set's height, and no note
    /// spent on the anchor lies past the store's tree bound. Only a spend fed to this pass
    /// ([`NetworkShieldedCoordinator::set_host_heightless_spends`]) with `anchor` and every one of
    /// `nullifiers` is judged; any other is held. `nullifiers` is the spend's full list, as fed.
    pub fn proves_heightless_spend_cannot_execute(
        &self,
        reading: &ShieldedPassNullifiers,
        anchor: &[u8; 32],
        nullifiers: &[[u8; 32]],
    ) -> bool {
        self.reads_unspent(reading, nullifiers)
            && self
                .fed
                .get(anchor)
                .is_some_and(|fed| nullifiers.iter().all(|nullifier| fed.contains(nullifier)))
            && self.rule().proves_pruned(anchor, None)
    }

    fn reads_unspent(&self, reading: &ShieldedPassNullifiers, nullifiers: &[[u8; 32]]) -> bool {
        reading.pass_id == Some(self.pass_id)
            && !nullifiers.is_empty()
            && nullifiers
                .iter()
                .all(|nullifier| reading.state(nullifier) == HeldNullifierState::Unspent)
    }
}

impl ShieldedSyncPassSummary {
    pub fn is_empty(&self) -> bool {
        self.wallet_results.is_empty()
    }

    pub fn success_count(&self) -> usize {
        self.wallet_results.values().filter(|o| o.is_ok()).count()
    }

    pub fn skipped_count(&self) -> usize {
        self.wallet_results
            .values()
            .filter(|o| o.is_skipped())
            .count()
    }

    pub fn error_count(&self) -> usize {
        self.wallet_results.len() - self.success_count() - self.skipped_count()
    }
}

/// Periodic shielded sync coordinator.
///
/// Holds a handle to the same `coordinator_slot` owned by
/// [`PlatformWalletManager`](super::PlatformWalletManager) (via `Arc`), so wallets bound after
/// `start` are picked up on the next tick without any re-registration (the network-scoped
/// coordinator iterates its own registry).
///
/// Each pass:
/// 1. Snapshots the coordinator `Arc` (short read lock, no
///    `.await` while held).
/// 2. Calls [`NetworkShieldedCoordinator::sync`] once — the
///    coordinator handles the union of every registered
///    subwallet's IVK in a single SDK fetch.
/// 3. Stores the pass timestamp.
/// 4. Dispatches
///    [`PlatformEventManager::on_shielded_sync_completed`].
///
/// `sync_now` is re-entrant-safe: if a pass is already running, calling `sync_now` again returns an
/// empty summary immediately.
pub struct ShieldedSyncManager {
    event_manager: Arc<PlatformEventManager>,
    coordinator_slot: Arc<RwLock<Option<Arc<NetworkShieldedCoordinator>>>>,
    sync: SyncLoop,
    /// Parent of the cancellation token every pass runs under. The manager owns it rather than
    /// reusing the loop's registry token so a pass dispatched directly from a host thread
    /// (`sync_now(true)`, `sync_wallet`) is cancellable too: [`stop`](Self::stop) cancels the
    /// current parent and rotates in a fresh one, so passes started after the stop are not born
    /// cancelled. Held only for a handful of instructions, never across an `.await`.
    pass_cancel: std::sync::Mutex<CancellationToken>,
}

impl ShieldedSyncManager {
    pub fn new(
        event_manager: Arc<PlatformEventManager>,
        coordinator_slot: Arc<RwLock<Option<Arc<NetworkShieldedCoordinator>>>>,
        registry: Arc<ThreadRegistry<WalletWorker>>,
    ) -> Self {
        Self {
            event_manager,
            coordinator_slot,
            sync: SyncLoop::new(
                WalletWorker::ShieldedSync,
                registry,
                DEFAULT_SYNC_INTERVAL_SECS,
            ),
            pass_cancel: std::sync::Mutex::new(CancellationToken::new()),
        }
    }

    pub(crate) fn pass_token(&self) -> CancellationToken {
        self.pass_cancel
            .lock()
            .expect("shielded pass-cancel mutex poisoned")
            .child_token()
    }

    sync_controls!();

    /// Start the background sync loop. Idempotent — calling while
    /// already running is a no-op.
    pub fn start(self: Arc<Self>) {
        // The registry owns the whole lifecycle under one slot lock: it
        // refuses the start if teardown has latched `closing`, installs the
        // cancellation token, spawns the thread, and reaps any prior
        // generation. No check-then-spawn gap to race.
        //
        // A `quiesce` that timed out latched the gate closed. The start
        // clears it if the wedged pass has since drained; otherwise the
        // loop re-checks after each pass, so admission resumes the moment
        // the pass is gone without the host having to stop again.
        start_sync_loop(self, None, "shielded");
    }

    /// Stop the background sync loop and cancel the in-flight pass, if
    /// any. Returns immediately.
    pub fn stop(&self) {
        let previous = {
            let mut parent = self
                .pass_cancel
                .lock()
                .expect("shielded pass-cancel mutex poisoned");
            std::mem::replace(&mut *parent, CancellationToken::new())
        };
        previous.cancel();
        self.sync.cancel_loop();
    }

    pub(crate) async fn quiesce_held_within(&self, budget: Duration) -> Option<QuiesceGuard<'_>> {
        self.sync.drain(|| self.stop(), budget).await
    }

    /// [`quiesce_within`](Self::quiesce_within) that **seals** the gate:
    /// admission never reopens on this coordinator instance.
    pub(crate) async fn quiesce_sealed_within(&self, budget: Duration) -> bool {
        self.sync.drain_sealed(|| self.stop(), budget).await
    }

    /// Run one sync pass across every registered wallet.
    pub async fn sync_now(&self, force: bool) -> ShieldedSyncPassSummary {
        let pass_cancel = self.pass_token();
        let Admission::Admitted(_permit) = self.sync.admit_sweep() else {
            return ShieldedSyncPassSummary::default();
        };

        // Snapshot the coordinator Arc and release the slot lock
        // before awaiting so a concurrent `configure_shielded`
        // can't deadlock against our pass.
        //
        // Empty-coordinator handling: if shielded support hasn't
        // been configured yet, return an empty pass summary —
        // `bind_shielded` requires `configure_shielded` to run
        // first (the FFI enforces this), so no wallet on this
        // manager can possibly have shielded state until the
        // coordinator exists.
        let coordinator_snapshot: Option<Arc<NetworkShieldedCoordinator>> = {
            let slot = self.coordinator_slot.read().await;
            slot.as_ref().map(Arc::clone)
        };

        let ran_coordinator_pass = coordinator_snapshot.is_some();
        let mut summary = if let Some(coordinator) = coordinator_snapshot {
            coordinator.sync(force, &pass_cancel).await
        } else {
            ShieldedSyncPassSummary::default()
        };

        if pass_cancel.is_cancelled() && summary.is_empty() {
            return summary;
        }
        if ran_coordinator_pass && summary.is_empty() && summary.sync_unix_seconds == 0 {
            return summary;
        }

        let now = SyncLoop::unix_now();
        if summary.sync_unix_seconds == 0 {
            summary.sync_unix_seconds = now;
        }
        self.sync.record_completed(summary.sync_unix_seconds);

        self.event_manager.on_shielded_sync_completed(&summary);

        summary
    }

    /// Sync a single wallet on demand.
    ///
    /// Returns `Ok(None)` if `wallet_id` isn't registered on the coordinator (e.g. shielded support
    /// hasn't been configured, or the wallet has never called `bind_shielded`), if another sync
    /// pass was already in flight, or if the pass's scan was cut short, by [`stop`](Self::stop) or
    /// at a gap between two fetched ranges (the coordinator then reports no wallets).
    pub async fn sync_wallet(
        &self,
        wallet_id: &WalletId,
        force: bool,
    ) -> Result<Option<ShieldedSyncSummary>, crate::error::PlatformWalletError> {
        let pass_cancel = self.pass_token();
        let coordinator_snapshot: Option<Arc<NetworkShieldedCoordinator>> = {
            let slot = self.coordinator_slot.read().await;
            slot.as_ref().map(Arc::clone)
        };
        let Some(coordinator) = coordinator_snapshot else {
            return Ok(None);
        };
        let Admission::Admitted(_permit) = self.sync.admit() else {
            return Ok(None);
        };

        let pass = coordinator.sync(force, &pass_cancel).await;

        match pass
            .wallet_results
            .into_iter()
            .find(|(id, _)| id == wallet_id)
        {
            Some((_, WalletShieldedOutcome::Ok(summary))) => Ok(Some(summary)),
            Some((_, WalletShieldedOutcome::Skipped)) => Ok(None),
            Some((_, WalletShieldedOutcome::Err(e))) => {
                Err(crate::error::PlatformWalletError::ShieldedSyncFailed(e))
            }
            None => Ok(None),
        }
    }
}

impl SyncCoordinator for ShieldedSyncManager {
    fn sync_loop(&self) -> &SyncLoop {
        &self.sync
    }

    async fn background_pass(&self) {
        self.sync_now(false).await;
    }
}

impl std::fmt::Debug for ShieldedSyncManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShieldedSyncManager")
            .field("is_running", &self.is_running())
            .field("is_syncing", &self.is_syncing())
            .field("interval_secs", &self.interval().as_secs())
            .field("last_sync_unix", &self.last_sync_unix_seconds())
            .finish()
    }
}

#[cfg(test)]
mod tests;
