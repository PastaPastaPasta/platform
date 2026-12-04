//! Periodic shielded (Orchard) note sync coordinator. Spends are
//! detected during the note scan (scan-based nullifier matching),
//! so there is no separate nullifier-sync pass.
//!
//! Mirrors [`PlatformAddressSyncManager`](super::platform_address_sync::PlatformAddressSyncManager):
//! drives a single
//! [`NetworkShieldedCoordinator::sync`](crate::wallet::shielded::NetworkShieldedCoordinator::sync)
//! pass on a fixed cadence and emits a summary event so UI and
//! persistence layers can react. The coordinator pass itself
//! covers every wallet registered on the network in a single
//! SDK fetch (see the coordinator's module docs).
//!
//! Empty-coordinator handling: if shielded support hasn't been
//! configured (no [`configure_shielded`] call has run yet), sync
//! passes return an empty summary — no wallet on this manager
//! can have shielded state until the coordinator exists, so
//! iterating wallets here would just produce noise.
//!
//! Not auto-started. Call [`ShieldedSyncManager::start`] once
//! shielded support has been configured and at least one wallet
//! has bound.
//!
//! Feature-gated behind `shielded` — when the feature is off,
//! the whole module is omitted from the build.
//!
//! [`configure_shielded`]: crate::manager::PlatformWalletManager::configure_shielded

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use dash_async::ThreadRegistry;

use crate::events::PlatformEventManager;
use crate::manager::{
    coordinator_worker_config, drain_pass, QuiesceGate, QuiesceGuard, SyncSlotGuard, WalletWorker,
    COORDINATOR_DRAIN_BUDGET, LATCHED_RETRY_INTERVAL,
};
use crate::wallet::platform_wallet::WalletId;
use crate::wallet::shielded::coordinator::{HeightlessAnchorEvidence, PrunedAnchorEvidence};
use crate::wallet::shielded::{NetworkShieldedCoordinator, ShieldedSyncSummary, SubwalletId};

/// Default cadence — 60s. Shielded sync is heavier than address sync
/// (chunked at 2048 entries with trial decryption per entry), so this
/// is conservative compared to the 15s address-sync cadence.
pub const DEFAULT_SYNC_INTERVAL_SECS: u64 = 60;

/// Outcome of syncing a single wallet in a shielded sync pass.
///
/// Not `Clone` because `ShieldedSyncSummary` carries the underlying
/// `dash_sdk` result types that aren't `Clone` either. Consumers
/// receive it by reference through the event-manager dispatch.
#[derive(Debug)]
pub enum WalletShieldedOutcome {
    /// Successful sync. Carries the per-wallet sync summary
    /// (`new_notes`, `total_scanned`, `newly_spent`, current `balance`).
    Ok(ShieldedSyncSummary),
    /// Either the wallet has no bound shielded sub-wallet (skipped) or
    /// the sync failed. The string is empty for "skipped" and carries
    /// an error message otherwise.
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
    /// Per-wallet outcomes keyed by `WalletId`. Wallets without a
    /// bound shielded sub-wallet appear as
    /// [`WalletShieldedOutcome::Skipped`] so consumers can distinguish
    /// "no shielded wallet here" from "sync errored".
    pub wallet_results: BTreeMap<WalletId, WalletShieldedOutcome>,
    /// Unix seconds at which the pass completed. `0` means "no pass
    /// ran" (e.g. a concurrent pass was already in flight and we
    /// skipped).
    pub sync_unix_seconds: u64,
    /// The evidence the pass judged anchors by, for a host that judges its
    /// own held spends by the same rule. `None` unless the pass read
    /// Platform's recorded anchor set before its note scan, the scan ran to
    /// its end uncancelled with a covered height, and the pass became the
    /// last completed one: no other pass started and no restore, purge,
    /// unregister or clear landed meanwhile.
    pub evidence: Option<ShieldedPassEvidence>,
}

/// One sync pass, unique within the process and increasing in the order the
/// passes start. Not kept across a restart: evidence is never persisted.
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
    /// A note of a subwallet the last completed pass scanned carries it and
    /// is not marked spent.
    Unspent,
    /// A note of a subwallet the last completed pass scanned carries it and
    /// is marked spent.
    Spent,
    /// No such note carries it, no pass has completed, it was not read, or
    /// the store did not read.
    Unknown,
}

/// Held nullifiers as read in the store
/// ([`NetworkShieldedCoordinator::read_held_nullifiers`]), with the last pass
/// completed when they were read.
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

/// A spend the host holds whose anchor's height it does not know, fed to the
/// next passes ([`NetworkShieldedCoordinator::set_host_heightless_spends`]):
/// the subwallet whose notes it spends, its anchor and its nullifiers. The
/// pass bounds the anchor's tree from the store's own notes and tree, never
/// from anything else the host has. Only a spend saved before this build
/// first opened the store qualifies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostHeightlessSpend {
    pub subwallet: SubwalletId,
    pub anchor: [u8; 32],
    pub nullifiers: Vec<[u8; 32]>,
}

/// The heightless spends a pass was fed: per anchor, the nullifiers of every
/// host spend whose notes the store held, each of them, in the named
/// subwallet before the scan.
pub(crate) type FedHeightlessSpends = BTreeMap<[u8; 32], BTreeSet<[u8; 32]>>;

/// The evidence one sync pass judged anchors by: Platform's recorded anchor
/// set read before its note scan, the heights the set and the scan were
/// proved at, the pass's bounds on the trees of anchors named without their
/// heights, and the host's heightless spends it fed into those bounds.
///
/// Built only by a pass, from the same values its own release judged by (a
/// stop that lands after the scan skips that release but keeps the evidence,
/// which the completed scan still stands behind). Its judgement is
/// [`Self::proves_pruned`], the coordinator's own rule; the heights are there
/// to report, not to compare.
///
/// Read-only: the coordinator releases nothing on a host's behalf from it.
/// A pass reads the set when it has reservations or journal records to judge,
/// or when the host asked for it
/// ([`NetworkShieldedCoordinator::set_pass_evidence_wanted`]).
#[derive(Debug, Clone)]
pub struct ShieldedPassEvidence {
    pass_id: ShieldedPassId,
    recorded: Arc<HashSet<[u8; 32]>>,
    anchor_set_height: u64,
    scan_covered_height: u64,
    heightless: Option<HeightlessAnchorEvidence>,
    fed: Arc<FedHeightlessSpends>,
}

impl ShieldedPassEvidence {
    pub(crate) fn new(
        pass_id: ShieldedPassId,
        recorded: Arc<HashSet<[u8; 32]>>,
        anchor_set_height: u64,
        scan_covered_height: u64,
        heightless: Option<HeightlessAnchorEvidence>,
        fed: Arc<FedHeightlessSpends>,
    ) -> Self {
        Self {
            pass_id,
            recorded,
            anchor_set_height,
            scan_covered_height,
            heightless,
            fed,
        }
    }

    fn rule(&self) -> PrunedAnchorEvidence<'_> {
        PrunedAnchorEvidence {
            recorded: &self.recorded,
            height: self.anchor_set_height,
            scan_covered_height: Some(self.scan_covered_height),
            heightless: self.heightless.as_ref(),
        }
    }

    /// The values the pass judged by, for tests to compare with its release.
    #[cfg(test)]
    pub(crate) fn parts(
        &self,
    ) -> (
        &HashSet<[u8; 32]>,
        u64,
        u64,
        Option<&HeightlessAnchorEvidence>,
    ) {
        (
            &self.recorded,
            self.anchor_set_height,
            self.scan_covered_height,
            self.heightless.as_ref(),
        )
    }

    /// The host's heightless spends this pass was fed.
    #[cfg(test)]
    pub(crate) fn fed(&self) -> &FedHeightlessSpends {
        &self.fed
    }

    /// The pass, the height its anchor set was proved at (Ha) and the height
    /// its note scan covers (Hn), both from response metadata.
    pub fn heights(&self) -> (ShieldedPassId, u64, u64) {
        (
            self.pass_id,
            self.anchor_set_height,
            self.scan_covered_height,
        )
    }

    /// The set's height when the set holds `anchor`: a height to keep as the
    /// anchor's for one taken without its own. `None` when the set lacks it:
    /// no height is known then.
    pub fn anchor_recorded_at(&self, anchor: &[u8; 32]) -> Option<u64> {
        self.recorded
            .contains(anchor)
            .then_some(self.anchor_set_height)
    }

    /// Whether a spend built on `anchor` is proven unable to execute after
    /// this pass, with anything it did at or below the set's height seen by
    /// the pass's scan: the coordinator's release rule, judged on this pass's
    /// evidence.
    ///
    /// `anchor_height` is a height Platform's set is known to have held
    /// `anchor` at: the height of the set the spend took it from, or
    /// [`Self::anchor_recorded_at`] of an earlier pass. An anchor with no
    /// known height is judged only by
    /// [`Self::proves_heightless_spend_cannot_execute`].
    ///
    /// The spend's nullifiers must still read unspent in store state no
    /// older than this pass ([`Self::proves_spend_cannot_execute`]).
    pub fn proves_pruned(&self, anchor: &[u8; 32], anchor_height: u64) -> bool {
        self.rule().proves_pruned(anchor, Some(anchor_height))
    }

    /// Whether a spend of `nullifiers` built on `anchor` is proven never to
    /// execute: `reading` was taken with this pass the last completed one,
    /// every one of `nullifiers` reads [`HeldNullifierState::Unspent`] in it,
    /// and [`Self::proves_pruned`] holds.
    ///
    /// A spend without nullifiers is never proven. An `Unspent` read means no
    /// spend showed in the range the pass scanned; below a watermark restored
    /// from the host, it trusts that the host's snapshot of notes and
    /// watermark was consistent. Parsing the anchor from the
    /// spend's signed bytes, the host's own records of the nullifiers,
    /// settling under the guard that keeps the next pass from starting, and
    /// the durable settle before the hold lifts stay with the host.
    pub fn proves_spend_cannot_execute(
        &self,
        reading: &ShieldedPassNullifiers,
        anchor: &[u8; 32],
        anchor_height: u64,
        nullifiers: &[[u8; 32]],
    ) -> bool {
        reading.pass_id == Some(self.pass_id)
            && !nullifiers.is_empty()
            && nullifiers
                .iter()
                .all(|nullifier| reading.state(nullifier) == HeldNullifierState::Unspent)
            && self.proves_pruned(anchor, anchor_height)
    }

    /// [`Self::proves_spend_cannot_execute`] for a spend whose anchor's
    /// height is not known: the pool was proved to have reached the anchor's
    /// tree at or below the set's height, and no note spent on the anchor lies
    /// past the store's tree bound. Only a spend fed to this
    /// pass ([`NetworkShieldedCoordinator::set_host_heightless_spends`]) with
    /// `anchor` and every one of `nullifiers` is judged; any other is held.
    /// `nullifiers` is the spend's full list, as fed.
    pub fn proves_heightless_spend_cannot_execute(
        &self,
        reading: &ShieldedPassNullifiers,
        anchor: &[u8; 32],
        nullifiers: &[[u8; 32]],
    ) -> bool {
        let fed = self.fed.get(anchor);
        reading.pass_id == Some(self.pass_id)
            && !nullifiers.is_empty()
            && nullifiers.iter().all(|nullifier| {
                fed.is_some_and(|fed| fed.contains(nullifier))
                    && reading.state(nullifier) == HeldNullifierState::Unspent
            })
            && self.rule().proves_pruned(anchor, None)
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
/// [`PlatformWalletManager`](super::PlatformWalletManager) (via
/// `Arc`), so wallets bound after `start` are picked up on the
/// next tick without any re-registration (the network-scoped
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
/// `sync_now` is re-entrant-safe: if a pass is already running,
/// calling `sync_now` again returns an empty summary
/// immediately.
pub struct ShieldedSyncManager {
    event_manager: Arc<PlatformEventManager>,
    /// Network-scoped shielded coordinator slot, shared with the
    /// owning `PlatformWalletManager`. Sync passes route through
    /// `coordinator.sync(force, &pass_cancel)` — under the
    /// manager-owned pass token — whenever the slot is populated;
    /// an empty slot returns an empty pass summary (no wallets
    /// can be shielded-bound without `configure_shielded` having
    /// run first, so an empty slot guarantees no shielded state
    /// exists).
    coordinator_slot: Arc<RwLock<Option<Arc<NetworkShieldedCoordinator>>>>,
    /// Shared registry that owns this loop's lifecycle: it spawns the
    /// OS thread, owns its cancellation token, and joins it at shutdown.
    /// A generation-guarded slot handles a `stop()` + quick `start()`
    /// without a stale loop clobbering the new one, and its per-key
    /// clearing latch bars a (re)start mid `clear_shielded`.
    registry: Arc<ThreadRegistry<WalletWorker>>,
    interval_secs: AtomicU64,
    is_syncing: AtomicBool,
    /// Gates new passes while a [`quiesce`](Self::quiesce) drains an
    /// in-flight one, while a [`QuiesceGuard`] holder mutates state, and
    /// terminally once shutdown seals it. `sync_now` / `sync_wallet` bail
    /// (after taking the `is_syncing` slot) when it is closed, so once a
    /// drain observes `is_syncing == false` no further pass can start —
    /// giving Clear / stop a real "no more host-visible mutations"
    /// barrier that cancel-only [`stop`](Self::stop) does not provide.
    quiescing: QuiesceGate,
    /// Parent of the cancellation token every pass runs under. The
    /// manager owns it rather than reusing the loop's registry token so a
    /// pass dispatched directly from a host thread (`sync_now(true)`,
    /// `sync_wallet`) is cancellable too: [`stop`](Self::stop) cancels the
    /// current parent and rotates in a fresh one, so passes started after
    /// the stop are not born cancelled. Held only for a handful of
    /// instructions, never across an `.await`.
    pass_cancel: std::sync::Mutex<CancellationToken>,
    /// Unix seconds of the last completed pass. `0` = never.
    last_sync_unix: AtomicU64,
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
            registry,
            interval_secs: AtomicU64::new(DEFAULT_SYNC_INTERVAL_SECS),
            is_syncing: AtomicBool::new(false),
            quiescing: QuiesceGate::default(),
            pass_cancel: std::sync::Mutex::new(CancellationToken::new()),
            last_sync_unix: AtomicU64::new(0),
        }
    }

    /// A child of the current pass-cancellation parent. Fires when
    /// [`stop`](Self::stop) runs before the pass that took it finishes.
    pub(crate) fn pass_token(&self) -> CancellationToken {
        self.pass_cancel
            .lock()
            .expect("shielded pass-cancel mutex poisoned")
            .child_token()
    }

    /// Set the polling interval. Clamped to a minimum of 1s.
    ///
    /// The running loop picks this up on its next sleep.
    pub fn set_interval(&self, interval: Duration) {
        let secs = interval.as_secs().max(1);
        self.interval_secs.store(secs, Ordering::Release);
    }

    /// Current polling interval.
    pub fn interval(&self) -> Duration {
        Duration::from_secs(self.interval_secs.load(Ordering::Acquire))
    }

    /// Whether the background loop is currently running.
    pub fn is_running(&self) -> bool {
        self.registry.is_running(WalletWorker::ShieldedSync)
    }

    /// Whether a sync pass is in flight right now.
    pub fn is_syncing(&self) -> bool {
        self.is_syncing.load(Ordering::Acquire)
    }

    /// Unix seconds of the last completed pass, or `None` if no pass
    /// has ever completed.
    pub fn last_sync_unix_seconds(&self) -> Option<u64> {
        match self.last_sync_unix.load(Ordering::Acquire) {
            0 => None,
            n => Some(n),
        }
    }

    /// Start the background sync loop. Idempotent — calling while
    /// already running is a no-op.
    ///
    /// Runs on a dedicated OS thread, not on a tokio worker, because
    /// the underlying `dash-sdk` shielded-sync future is `!Send` (the
    /// GRPC client state isn't `Send + Sync`). Same trade-off as
    /// [`PlatformAddressSyncManager::start`](super::platform_address_sync::PlatformAddressSyncManager::start).
    ///
    /// **Blocks briefly on restart**: the shared registry synchronously
    /// reaps a still-draining prior-generation thread, spinning up to the
    /// registry reap backstop (default 1 s) before returning. Call it from
    /// the FFI host thread, not an async task.
    pub fn start(self: Arc<Self>) {
        let handle = tokio::runtime::Handle::current();
        let registry = Arc::clone(&self.registry);
        let this = self;
        // The registry owns the whole lifecycle under one slot lock: it
        // refuses the start if teardown has latched `closing` OR a
        // `clear_shielded` holds this key's clearing latch (so no fresh pass
        // can re-persist notes into the store the clear is about to wipe),
        // installs the cancellation token, spawns the thread, and reaps any
        // prior generation. No check-then-spawn gap to race.
        //
        // A `quiesce` that timed out latched the gate closed. Clear it now
        // if the wedged pass has since drained; otherwise the loop below
        // re-checks before each pass, so admission resumes the moment the
        // pass is gone without the host having to stop again.
        if !this.quiescing.reopen_if_drained(&this.is_syncing) {
            tracing::debug!(
                "shielded sync loop started behind a wedged pass; passes resume once it drains"
            );
        }
        registry.start_thread(
            WalletWorker::ShieldedSync,
            coordinator_worker_config(),
            move |cancel| {
                handle.block_on(async move {
                    loop {
                        if cancel.is_cancelled() {
                            break;
                        }

                        // Background-loop cadence — honor the
                        // per-wallet caught-up cooldown so a
                        // sleepy network doesn't refetch +
                        // re-trial-decrypt the partial buffer
                        // chunk every interval. User-initiated
                        // syncs pass `force=true` to the FFI
                        // entry point below and bypass this.
                        this.sync_now(false).await;

                        // `sync_now` clears a drained latch itself before its slot CAS.
                        // Sample the latch AFTER the pass, so a latch raised or cleared
                        // while it ran is what picks the cadence: behind a still-wedged
                        // pass the call above bailed, so poll the slot briskly instead of
                        // sleeping a full interval and passes resume promptly once that
                        // pass drains.
                        let gate_open = this.quiescing.reopen_if_drained(&this.is_syncing);
                        let interval = if gate_open {
                            this.interval()
                        } else {
                            this.interval().min(LATCHED_RETRY_INTERVAL)
                        };
                        tokio::select! {
                            _ = tokio::time::sleep(interval) => {}
                            _ = cancel.cancelled() => break,
                        }
                    }
                });
            },
        );
    }

    /// Stop the background sync loop and cancel the in-flight pass, if
    /// any. Returns immediately.
    ///
    /// A pass already inside `coordinator.sync()` observes the
    /// cancellation at its next batch or network boundary: a scan cut
    /// short keeps the commitments it appended to the local tree and
    /// publishes nothing else, a scan that had completed still flushes
    /// its result, then the pass releases `is_syncing`. So this is
    /// **not** a barrier: for a real "nothing is running and nothing
    /// more will be persisted" guarantee — required by Clear,
    /// unregister, and rebind — use [`quiesce`](Self::quiesce), which
    /// calls this first and then waits for that release.
    pub fn stop(&self) {
        // Cancel the current pass parent and rotate in a fresh one, so a
        // pass that starts after this stop runs under an uncancelled token.
        let previous = {
            let mut parent = self
                .pass_cancel
                .lock()
                .expect("shielded pass-cancel mutex poisoned");
            std::mem::replace(&mut *parent, CancellationToken::new())
        };
        previous.cancel();
        self.registry.cancel(WalletWorker::ShieldedSync);
    }

    /// Cancel the background loop **and wait for any in-flight sync pass
    /// to fully drain** before returning — a real quiescence barrier,
    /// unlike cancel-only [`stop`](Self::stop).
    ///
    /// After this returns, no sync pass is running and none can start
    /// until the next [`start`](Self::start) / `sync_now`, so a caller
    /// that immediately mutates state a pass touches (Clear's registry
    /// wipe + the host's SwiftData delete; wallet unregister; rebind)
    /// cannot be raced by a pass that re-persists notes after the caller
    /// believed sync had stopped.
    ///
    /// Mechanism: close the `quiescing` gate so any pass that hasn't yet
    /// taken the `is_syncing` slot bails, cancel the loop, then wait for
    /// `is_syncing` to clear. `is_syncing` is held for the whole pass
    /// including the persister fan-out, so its falling edge (with the
    /// gate closed) is a sound "fully drained" signal. The gate is
    /// reopened before returning so a later start/sync works normally —
    /// a caller that must keep admission shut across a follow-up state
    /// mutation uses [`quiesce_held`](Self::quiesce_held) instead.
    ///
    /// **Bounded** by `COORDINATOR_DRAIN_BUDGET`: returns `false` if
    /// the in-flight pass did not drain in time — see
    /// `quiesce_within` for the timeout contract.
    #[must_use = "a false return means the pass did NOT drain; the caller must fail closed"]
    pub async fn quiesce(&self) -> bool {
        self.quiesce_within(COORDINATOR_DRAIN_BUDGET).await
    }

    /// [`quiesce`](Self::quiesce) with an explicit drain budget.
    ///
    /// Returns `true` when the drain completed. Returns `false` when
    /// `is_syncing` was still held at the deadline — a wedged pass. On
    /// that path the `quiescing` gate is deliberately **left closed** so
    /// the wedged pass cannot be followed by a fresh one; the caller must
    /// treat the coordinator as non-clean (Clear aborts fail-closed, the
    /// FFI stop surfaces `ErrorShutdownIncomplete`). A later successful
    /// `quiesce` reopens the gate, as does [`start`](Self::start), the
    /// running loop, or a one-shot `sync_now`, once the wedged pass has
    /// released `is_syncing`.
    pub(crate) async fn quiesce_within(&self, budget: Duration) -> bool {
        // The guard drops here, reopening the gate — this is the
        // "drain only" flavor.
        self.quiesce_held_within(budget).await.is_some()
    }

    /// [`quiesce`](Self::quiesce) that **keeps sync admission shut** until
    /// the returned guard drops.
    ///
    /// Required by `clear_shielded`: `quiesce()` alone reopens the gate the
    /// instant it returns, so the wipe that follows runs with admission
    /// already re-opened and a direct `sync_now` / `sync_wallet` on a host
    /// thread can snapshot the old account set and refill the commitment
    /// tree right after `coord.clear()` reset it. Holding the guard across
    /// the whole quiesce → mutate section closes that window.
    ///
    /// `None` means the in-flight pass did not drain within
    /// `COORDINATOR_DRAIN_BUDGET`; the caller must fail closed.
    #[must_use = "None means the pass did NOT drain; the caller must fail closed"]
    pub(crate) async fn quiesce_held(&self) -> Option<QuiesceGuard<'_>> {
        self.quiesce_held_within(COORDINATOR_DRAIN_BUDGET).await
    }

    /// [`quiesce_held`](Self::quiesce_held) with an explicit drain budget.
    pub(crate) async fn quiesce_held_within(&self, budget: Duration) -> Option<QuiesceGuard<'_>> {
        drain_pass(&self.quiescing, &self.is_syncing, || self.stop(), budget).await
    }

    /// [`quiesce_within`](Self::quiesce_within) that **seals** the gate:
    /// admission never reopens on this coordinator instance.
    ///
    /// Used by manager shutdown. Reopening there would let a direct
    /// `sync_now` that was already dispatched on a host thread — the FFI
    /// resolves the manager under a shared read guard, so it can be
    /// mid-flight while `destroy` runs — start a fresh pass *after* the
    /// drain concluded and fire persister / completion callbacks through
    /// a context the host has since freed.
    pub(crate) async fn quiesce_sealed_within(&self, budget: Duration) -> bool {
        let guard = self.quiesce_held_within(budget).await;
        let drained = guard.is_some();
        // Seal before the guard drops so its Drop cannot reopen.
        self.quiescing.seal();
        drop(guard);
        drained
    }

    /// Test-only: claim the `is_syncing` slot and never release it,
    /// standing in for a pass wedged in a network / persister await.
    /// Returns `false` if the slot was already taken.
    #[cfg(test)]
    pub(crate) fn wedge_sync_slot_for_test(&self) -> bool {
        self.is_syncing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Test-only: release a slot taken by
    /// [`wedge_sync_slot_for_test`](Self::wedge_sync_slot_for_test), as the
    /// wedged pass finally draining would.
    #[cfg(test)]
    pub(crate) fn release_sync_slot_for_test(&self) {
        self.is_syncing.store(false, Ordering::Release);
    }

    /// Test-only: whether new sync passes are currently barred — a drain in
    /// flight, a latched timeout, or the terminal seal `shutdown` applies.
    #[cfg(test)]
    pub(crate) fn sync_admission_closed(&self) -> bool {
        self.quiescing.is_closed()
    }

    /// Run one sync pass across every registered wallet.
    ///
    /// `force` is propagated to each wallet's
    /// [`shielded_sync(force)`](crate::wallet::PlatformWallet::shielded_sync):
    /// the background loop passes `false` to honor the per-wallet
    /// caught-up cooldown; user-initiated paths (the manual
    /// "Sync Now" FFI) pass `true` so a tap always re-checks
    /// Platform.
    ///
    /// If a pass is already in flight, returns an empty summary and
    /// skips — the caller can inspect [`is_syncing`] to distinguish.
    pub async fn sync_now(&self, force: bool) -> ShieldedSyncPassSummary {
        // Take the pass token BEFORE claiming the slot. A `stop()` that
        // lands after the token is taken cancels this lineage, whichever
        // side of the CAS it falls on; taken after the CAS, a stop that
        // slipped in between would rotate the parent first and hand this
        // pass a fresh, uncancelled child. Losing the CAS just drops the
        // token. It is also before the gate check: `drain_pass` takes its
        // hold (closing the gate) and only then calls `stop()`, so a pass
        // that took its token before the rotation is on the cancelled
        // lineage, and one that took it after sees the closed gate below.
        // Either way no pass runs past a drain.
        let pass_cancel = self.pass_token();
        // A drained timeout latch is cleared here as well as in `start()`:
        // with no loop running, a one-shot pass after a timed-out drain
        // would otherwise bail on the stale latch until something
        // restarted the loop. Safe before the CAS — a false `is_syncing`
        // means no pass is in flight — and the gate check after the CAS
        // still honors a live hold or the seal.
        self.quiescing.reopen_if_drained(&self.is_syncing);
        if self
            .is_syncing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return ShieldedSyncPassSummary::default();
        }
        // Clears `is_syncing` on every exit path — including panic unwind —
        // so a failed pass can never wedge `quiesce()`'s drain.
        let _slot = SyncSlotGuard(&self.is_syncing);

        // A `quiesce()` may have raised the gate between our CAS and
        // here; if so, release the slot and bail without running a pass
        // so the drain can complete and Clear/stop get a true barrier.
        if self.quiescing.is_closed() {
            return ShieldedSyncPassSummary::default();
        }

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

        // A pass whose scan was cut short is not a completed pass: no
        // timestamp, no completion event (same as losing the slot CAS).
        // The coordinator returns the empty summary for exactly that case;
        // a pass stopped only after its scan completed has flushed the
        // scan to the persisters, so it is reported like any other pass
        // and the host applies the deltas.
        if pass_cancel.is_cancelled() && summary.is_empty() {
            return summary;
        }
        // So is a pass whose scan stopped at a gap between two fetched
        // ranges, with no stop requested: it reconciled no wallet's ledger,
        // and the coordinator hands back the same summary, with no wallet
        // results and no timestamp
        // ([`NetworkShieldedCoordinator::sync`]). A coordinator pass that
        // completed with nothing to report (no account registered) carries
        // its timestamp, and is reported.
        if ran_coordinator_pass && summary.is_empty() && summary.sync_unix_seconds == 0 {
            return summary;
        }

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // Honor the coordinator's own `sync_unix_seconds` stamp
        // when it set one; supply our own otherwise (empty pass).
        if summary.sync_unix_seconds == 0 {
            summary.sync_unix_seconds = now;
        }
        self.last_sync_unix
            .store(summary.sync_unix_seconds, Ordering::Release);

        // Dispatch the completion event BEFORE clearing `is_syncing`.
        // `quiesce()` drains on the falling edge of `is_syncing`, so if
        // we cleared the flag first a stop/clear caller could unblock
        // while this completion event (FFI callback → Swift
        // `handleShieldedSyncCompleted`) is still pending — surfacing a
        // stale post-stop/post-clear event. Holding the flag across the
        // dispatch makes quiesce's barrier cover the event too (`_slot`
        // drops — and clears the flag — only after this dispatch returns).
        self.event_manager.on_shielded_sync_completed(&summary);

        summary
    }

    /// Sync a single wallet on demand.
    ///
    /// Post-Phase-2b shape: since the coordinator's sync pass is
    /// already network-wide (one SDK fetch covers every
    /// registered IVK), "sync this wallet" is implemented as a
    /// full coordinator pass that returns this wallet's slice of
    /// the result. The result map is keyed by `WalletId`; this
    /// method extracts the requested wallet's
    /// [`ShieldedSyncSummary`] before returning.
    ///
    /// Returns `Ok(None)` if `wallet_id` isn't registered on the
    /// coordinator (e.g. shielded support hasn't been configured,
    /// or the wallet has never called `bind_shielded`), if
    /// another sync pass was already in flight, or if the pass's scan
    /// was cut short, by [`stop`](Self::stop) or at a gap between two
    /// fetched ranges (the coordinator then reports no wallets).
    pub async fn sync_wallet(
        &self,
        wallet_id: &WalletId,
        force: bool,
    ) -> Result<Option<ShieldedSyncSummary>, crate::error::PlatformWalletError> {
        // Token first — before the coordinator read below as well as the
        // slot CAS and the gate check (see `sync_now` for the ordering):
        // a `stop()` that lands while this waits for the coordinator lock
        // must still cancel this pass, not hand it a child of the rotated,
        // uncancelled parent.
        let pass_cancel = self.pass_token();
        let coordinator_snapshot: Option<Arc<NetworkShieldedCoordinator>> = {
            let slot = self.coordinator_slot.read().await;
            slot.as_ref().map(Arc::clone)
        };
        let Some(coordinator) = coordinator_snapshot else {
            return Ok(None);
        };
        // Reuse the manager-wide `is_syncing` flag so a per-wallet
        // `sync_wallet()` can't race the periodic `sync_now()`
        // against the same store — both go through
        // `coordinator.sync()`, which serializes per-coordinator
        // but the manager flag is what the host UI watches.
        // A drained timeout latch is cleared here as well as in `start()`:
        // with no loop running, a one-shot pass after a timed-out drain
        // would otherwise bail on the stale latch until something
        // restarted the loop. Safe before the CAS — a false `is_syncing`
        // means no pass is in flight — and the gate check after the CAS
        // still honors a live hold or the seal.
        self.quiescing.reopen_if_drained(&self.is_syncing);
        if self
            .is_syncing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(None);
        }
        // Clears `is_syncing` on every exit path — including panic unwind —
        // so a failed pass can never wedge `quiesce()`'s drain.
        let _slot = SyncSlotGuard(&self.is_syncing);

        // Bail if a `quiesce()` raised the gate after our CAS (see
        // `sync_now`) so the drain barrier holds.
        if self.quiescing.is_closed() {
            return Ok(None);
        }

        let pass = coordinator.sync(force, &pass_cancel).await;

        // Extract this wallet's slice from the network-wide pass
        // summary. If the wallet is registered, we'll get back an
        // outcome; otherwise `None`.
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

impl std::fmt::Debug for ShieldedSyncManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShieldedSyncManager")
            .field("is_running", &self.is_running())
            .field("is_syncing", &self.is_syncing())
            .field("interval_secs", &self.interval_secs.load(Ordering::Acquire))
            .field("last_sync_unix", &self.last_sync_unix_seconds())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::{OnceLock, Weak};

    use dash_spv::EventHandler;
    use drive_proof_verifier::types::{
        ShieldedEncryptedNote, ShieldedEncryptedNotes, ShieldedEncryptedNotesQuery,
    };

    use crate::events::PlatformEventHandler;
    use crate::wallet::persister::{NoPlatformPersistence, WalletPersister};
    use crate::wallet::shielded::{FileBackedShieldedStore, OrchardKeySet};

    /// Counts `on_shielded_sync_completed` dispatches, standing in for the
    /// host's FFI handler, and records how many of them arrived while the
    /// coordinator still held its `is_syncing` slot.
    struct CompletionCounter {
        completions: AtomicUsize,
        dispatched_with_slot_held: AtomicUsize,
        manager: OnceLock<Weak<ShieldedSyncManager>>,
    }

    impl EventHandler for CompletionCounter {}

    impl PlatformEventHandler for CompletionCounter {
        fn on_shielded_sync_completed(&self, _summary: &ShieldedSyncPassSummary) {
            self.completions.fetch_add(1, AtomicOrdering::SeqCst);
            let slot_held = self
                .manager
                .get()
                .and_then(Weak::upgrade)
                .is_some_and(|manager| manager.is_syncing());
            if slot_held {
                self.dispatched_with_slot_held
                    .fetch_add(1, AtomicOrdering::SeqCst);
            }
        }
    }

    /// A manager with an empty coordinator slot: `sync_now` still runs the
    /// slot → gate → event protocol, which is all these tests exercise.
    fn make_manager() -> (Arc<ShieldedSyncManager>, Arc<CompletionCounter>) {
        let parts = make_manager_parts();
        (parts.manager, parts.counter)
    }

    /// Everything a test may need to drive: the manager, its completion
    /// counter, the coordinator slot it shares with the wallet manager,
    /// and the registry that owns its loop thread.
    struct ManagerParts {
        manager: Arc<ShieldedSyncManager>,
        counter: Arc<CompletionCounter>,
        coordinator_slot: Arc<RwLock<Option<Arc<NetworkShieldedCoordinator>>>>,
        registry: Arc<ThreadRegistry<WalletWorker>>,
    }

    fn make_manager_parts() -> ManagerParts {
        let counter = Arc::new(CompletionCounter {
            completions: AtomicUsize::new(0),
            dispatched_with_slot_held: AtomicUsize::new(0),
            manager: OnceLock::new(),
        });
        let event_manager = Arc::new(PlatformEventManager::new(vec![
            Arc::clone(&counter) as Arc<dyn PlatformEventHandler>
        ]));
        let coordinator_slot = Arc::new(RwLock::new(None));
        let registry = ThreadRegistry::<WalletWorker>::new();
        let manager = Arc::new(ShieldedSyncManager::new(
            event_manager,
            Arc::clone(&coordinator_slot),
            Arc::clone(&registry),
        ));
        counter
            .manager
            .set(Arc::downgrade(&manager))
            .expect("set once");
        ManagerParts {
            manager,
            counter,
            coordinator_slot,
            registry,
        }
    }

    /// A real coordinator over an empty store with no bound wallet: its
    /// pass touches neither the network nor a persister and reports no
    /// wallets.
    fn empty_coordinator(dir: &std::path::Path) -> Arc<NetworkShieldedCoordinator> {
        let db_path = dir.join("tree.sqlite");
        let store = FileBackedShieldedStore::open_path(&db_path, 100).expect("open file store");
        Arc::new(NetworkShieldedCoordinator::new(
            Arc::new(dash_sdk::Sdk::new_mock()),
            dashcore::Network::Testnet,
            db_path,
            store,
        ))
    }

    /// A manager whose coordinator has one wallet registered and scans a
    /// mock pool of two notes. With `gap`, the pool's second fetched range
    /// holds a note as well: the first range ends short of the second one's
    /// start, so the positions between them are in neither.
    async fn make_manager_over_pool(
        dir: &std::path::Path,
        gap: bool,
    ) -> (Arc<ShieldedSyncManager>, Arc<CompletionCounter>) {
        let mut sdk = dash_sdk::Sdk::new_mock();
        let count = 2048
            * u32::from(
                sdk.version()
                    .drive_abci
                    .query
                    .shielded_queries
                    .max_query_chunks,
            );
        let opaque = |n: u8| {
            let mut cmx = [0u8; 32];
            cmx[0] = n;
            ShieldedEncryptedNote {
                cmx: cmx.to_vec(),
                nullifier: vec![0xAA; 32],
                cv_net: vec![],
                encrypted_note: vec![],
            }
        };
        let total_count = if gap { u64::from(count) + 1 } else { 2 };
        // The scan's window of 16 range fetches.
        for range in 0..16u64 {
            let notes = match range {
                0 => vec![opaque(1), opaque(2)],
                1 if gap => vec![opaque(3)],
                _ => Vec::new(),
            };
            sdk.mock()
                .expect_fetch(
                    ShieldedEncryptedNotesQuery {
                        start_index: u64::from(count) * range,
                        count,
                    },
                    Some(ShieldedEncryptedNotes { notes, total_count }),
                )
                .await
                .expect("a pool range");
        }
        let db_path = dir.join("tree.sqlite");
        let coordinator = NetworkShieldedCoordinator::new(
            Arc::new(sdk),
            dashcore::Network::Testnet,
            db_path.clone(),
            FileBackedShieldedStore::open_path(&db_path, 100).expect("open the store"),
        );
        let wallet_id: WalletId = [0x11; 32];
        let views = OrchardKeySet::from_seed(&[0x42u8; 64], dashcore::Network::Testnet, 0)
            .expect("derive viewing keys")
            .viewing_keys();
        coordinator
            .register_wallet(
                wallet_id,
                BTreeMap::from([(0u32, views)]),
                WalletPersister::new(wallet_id, Arc::new(NoPlatformPersistence)),
            )
            .await
            .expect("register the wallet");

        let counter = Arc::new(CompletionCounter {
            completions: AtomicUsize::new(0),
            dispatched_with_slot_held: AtomicUsize::new(0),
            manager: OnceLock::new(),
        });
        let event_manager = Arc::new(PlatformEventManager::new(vec![
            Arc::clone(&counter) as Arc<dyn PlatformEventHandler>
        ]));
        (
            Arc::new(ShieldedSyncManager::new(
                event_manager,
                Arc::new(RwLock::new(Some(Arc::new(coordinator)))),
                ThreadRegistry::<WalletWorker>::new(),
            )),
            counter,
        )
    }

    /// A pass whose scan stops at a gap between two fetched ranges
    /// (dashpay/platform#6109) reconciled no wallet's ledger: it sets no
    /// last-sync time and dispatches no completion, so a host does not read
    /// an unchanged ledger as freshly scanned. A pass over a pool without
    /// the gap sets and dispatches both.
    #[tokio::test]
    async fn should_report_no_completion_for_a_pass_whose_scan_stops_at_a_gap() {
        let dir = tempfile::tempdir().expect("a directory");
        let (mgr, counter) = make_manager_over_pool(dir.path(), true).await;

        let summary = mgr.sync_now(true).await;

        assert!(summary.is_empty(), "{summary:?}");
        assert_eq!(summary.sync_unix_seconds, 0);
        assert_eq!(mgr.last_sync_unix_seconds(), None);
        assert_eq!(counter.completions.load(AtomicOrdering::SeqCst), 0);
        assert!(!mgr.is_syncing(), "the pass released its slot");
        assert!(
            mgr.sync_wallet(&[0x11; 32], true)
                .await
                .expect("the pass does not fail")
                .is_none(),
            "a single wallet's pass reports nothing either"
        );

        let dir = tempfile::tempdir().expect("a directory");
        let (mgr, counter) = make_manager_over_pool(dir.path(), false).await;

        let summary = mgr.sync_now(true).await;

        assert_eq!(summary.success_count(), 1, "{summary:?}");
        assert!(mgr.last_sync_unix_seconds().is_some());
        assert_eq!(counter.completions.load(AtomicOrdering::SeqCst), 1);
    }

    fn wedge_sync_slot(mgr: &ShieldedSyncManager) {
        assert!(
            mgr.wedge_sync_slot_for_test(),
            "test should own the is_syncing slot"
        );
    }

    /// Regression for dashpay/platform#5222, traced on this coordinator in
    /// Dash Wallet iOS: Sync Info → Stop during a pass longer than the
    /// drain budget (`ErrorShutdownIncomplete`), then Sync Now / restart.
    /// The loop reported running while every pass bailed on the latched
    /// gate. Now the loop reopens the gate as soon as the wedged pass has
    /// drained, and not before.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn start_resumes_passes_once_a_timed_out_drains_pass_clears() {
        let (mgr, counter) = make_manager();

        wedge_sync_slot(&mgr);
        assert!(!mgr.quiesce_within(Duration::from_millis(50)).await);
        assert!(
            mgr.sync_admission_closed(),
            "timed-out drain latches the gate"
        );

        // The loop's first attempt loses the slot CAS to the wedge; it then
        // polls at `LATCHED_RETRY_INTERVAL`, not the 60 s default.
        Arc::clone(&mgr).start();
        assert!(mgr.is_running());
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            mgr.sync_admission_closed(),
            "gate stays latched while wedged"
        );
        assert_eq!(
            counter.completions.load(AtomicOrdering::SeqCst),
            0,
            "no pass may run behind a wedged one"
        );

        mgr.release_sync_slot_for_test();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while counter.completions.load(AtomicOrdering::SeqCst) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "loop never resumed passes after the wedged pass drained"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!mgr.sync_admission_closed(), "latch is cleared");

        mgr.stop();
        assert!(mgr.quiesce().await);
    }

    /// The wedged pass is already gone when `start()` runs: the start
    /// itself clears the latch.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn start_reopens_a_latched_gate_when_the_wedged_pass_is_gone() {
        let (mgr, counter) = make_manager();

        wedge_sync_slot(&mgr);
        assert!(!mgr.quiesce_within(Duration::from_millis(50)).await);
        mgr.release_sync_slot_for_test();
        assert!(
            mgr.sync_admission_closed(),
            "latch outlives the wedged pass"
        );

        Arc::clone(&mgr).start();
        assert!(!mgr.sync_admission_closed(), "start clears a stale latch");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while counter.completions.load(AtomicOrdering::SeqCst) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "loop never ran a pass after start cleared the latch"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        mgr.stop();
        assert!(mgr.quiesce().await);
    }

    /// A one-shot `sync_now` with no loop running: the latch outlives the
    /// wedged pass, and the direct call clears it itself (a restart is
    /// not required).
    #[tokio::test]
    async fn sync_now_reopens_a_drained_latch() {
        let (mgr, counter) = make_manager();

        wedge_sync_slot(&mgr);
        assert!(!mgr.quiesce_within(Duration::from_millis(50)).await);
        assert!(
            mgr.sync_now(true).await.is_empty(),
            "bails behind the wedge"
        );
        assert!(mgr.sync_admission_closed(), "latch stays while wedged");

        mgr.release_sync_slot_for_test();
        mgr.sync_now(true).await;
        assert_eq!(
            counter.completions.load(AtomicOrdering::SeqCst),
            1,
            "a direct pass runs once the wedged pass is gone"
        );
        assert!(
            !mgr.sync_admission_closed(),
            "the direct pass cleared the latch"
        );
    }

    /// `stop()` cancels the token the in-flight pass runs under and
    /// rotates in a fresh one, so a pass started after the stop is not
    /// born cancelled (dashpay/platform#5200).
    #[tokio::test]
    async fn should_cancel_current_pass_token_on_stop_and_rotate() {
        let (mgr, _counter) = make_manager();

        let in_flight = mgr.pass_token();
        assert!(!in_flight.is_cancelled());

        mgr.stop();
        assert!(in_flight.is_cancelled(), "stop cancels the running pass");
        assert!(
            !mgr.pass_token().is_cancelled(),
            "a pass after the stop runs under a fresh token"
        );
    }

    /// A pass that observes its token lets `quiesce()` drain right away,
    /// instead of after the whole pass or the drain budget: the stop
    /// inside the drain cancels the pass, the pass releases the slot, the
    /// drain sees the falling edge.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn should_quiesce_promptly_when_pass_observes_cancellation() {
        let (mgr, _counter) = make_manager();

        // Stand-in for a pass parked in a network await that checks its
        // token: holds the slot until the manager cancels it.
        let holder = Arc::clone(&mgr);
        let pass = tokio::spawn(async move {
            // Token before the slot, as the production entry points do:
            // taken after, a quiesce that saw the occupied slot first
            // would have rotated the parent and this task would wait on
            // a fresh, uncancelled lineage.
            let pass_cancel = holder.pass_token();
            wedge_sync_slot(&holder);
            pass_cancel.cancelled().await;
            holder.release_sync_slot_for_test();
        });
        while !mgr.is_syncing() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let drained = tokio::time::timeout(Duration::from_secs(2), mgr.quiesce())
            .await
            .expect("quiesce must not wait out the drain budget");
        assert!(drained, "the cancelled pass must drain");
        assert!(!mgr.is_syncing());
        pass.await.expect("pass task");
    }

    fn completions(counter: &CompletionCounter) -> usize {
        counter.completions.load(AtomicOrdering::SeqCst)
    }

    /// Poll until `counter` has seen at least one completion.
    async fn wait_for_a_completion(counter: &CompletionCounter, what: &str) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while completions(counter) == 0 {
            assert!(tokio::time::Instant::now() < deadline, "{what}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn should_round_trip_interval() {
        let (mgr, _counter) = make_manager();

        assert_eq!(
            mgr.interval(),
            Duration::from_secs(DEFAULT_SYNC_INTERVAL_SECS)
        );

        mgr.set_interval(Duration::from_secs(0));
        assert_eq!(mgr.interval(), Duration::from_secs(1));

        mgr.set_interval(Duration::from_secs(120));
        assert_eq!(mgr.interval(), Duration::from_secs(120));
    }

    /// A pass with no coordinator configured still completes: it stamps
    /// the summary and the manager with its own clock and fires the
    /// completion event exactly once.
    #[tokio::test]
    async fn should_dispatch_completion_once_per_pass() {
        let (mgr, counter) = make_manager();
        assert_eq!(mgr.last_sync_unix_seconds(), None);

        let summary = mgr.sync_now(true).await;

        assert_eq!(completions(&counter), 1);
        assert_ne!(summary.sync_unix_seconds, 0, "a pass that ran is stamped");
        assert_eq!(
            mgr.last_sync_unix_seconds(),
            Some(summary.sync_unix_seconds)
        );
        assert!(!mgr.is_syncing());

        mgr.sync_now(false).await;
        assert_eq!(completions(&counter), 2);
    }

    /// A pass run by a configured coordinator is stamped, recorded and
    /// reported like any other. (Both the coordinator and the manager
    /// read the wall clock, so this cannot tell whose stamp was kept.)
    #[tokio::test]
    async fn should_stamp_and_report_a_pass_run_by_the_coordinator() {
        let parts = make_manager_parts();
        let dir = tempfile::tempdir().expect("tempdir");
        *parts.coordinator_slot.write().await = Some(empty_coordinator(dir.path()));

        let summary = parts.manager.sync_now(true).await;

        assert!(summary.is_empty(), "no wallet is bound");
        assert_ne!(summary.sync_unix_seconds, 0);
        assert_eq!(
            parts.manager.last_sync_unix_seconds(),
            Some(summary.sync_unix_seconds)
        );
        assert_eq!(completions(&parts.counter), 1);
    }

    /// The completion event reaches the host while the pass still holds
    /// `is_syncing`, so a drain waiting on the slot's falling edge also
    /// waits out the host callback.
    #[tokio::test]
    async fn should_dispatch_completion_before_releasing_the_slot() {
        let (mgr, counter) = make_manager();

        mgr.sync_now(true).await;

        assert_eq!(completions(&counter), 1);
        assert_eq!(
            counter
                .dispatched_with_slot_held
                .load(AtomicOrdering::SeqCst),
            1,
            "the completion must be dispatched with the slot still held"
        );
        assert!(!mgr.is_syncing(), "the slot is released after the dispatch");
    }

    /// A second `sync_now` while a pass holds the slot does nothing: empty
    /// unstamped summary, no event, and the slot it lost stays with its
    /// owner.
    #[tokio::test]
    async fn should_skip_sync_now_while_slot_is_held() {
        let (mgr, counter) = make_manager();
        wedge_sync_slot(&mgr);

        let summary = mgr.sync_now(true).await;

        assert!(summary.is_empty());
        assert_eq!(summary.sync_unix_seconds, 0, "0 means no pass ran");
        assert_eq!(completions(&counter), 0);
        assert_eq!(mgr.last_sync_unix_seconds(), None);
        assert!(
            mgr.is_syncing(),
            "the losing call must not release the in-flight pass's slot"
        );
        assert!(!mgr.sync_admission_closed());

        mgr.release_sync_slot_for_test();
        mgr.sync_now(true).await;
        assert_eq!(completions(&counter), 1);
    }

    /// A `sync_now` behind a closed gate runs no pass: empty unstamped
    /// summary, no completion event, slot released again.
    #[tokio::test]
    async fn should_bail_sync_now_while_admission_is_shut() {
        let (mgr, counter) = make_manager();

        let gate_hold = mgr
            .quiesce_held()
            .await
            .expect("an idle coordinator must drain immediately");

        let summary = mgr.sync_now(true).await;

        assert!(summary.is_empty());
        assert_eq!(summary.sync_unix_seconds, 0);
        assert_eq!(completions(&counter), 0);
        assert_eq!(mgr.last_sync_unix_seconds(), None);
        assert!(!mgr.is_syncing(), "the slot must be released on the bail");
        drop(gate_hold);
    }

    /// A pass that never drains times the drain out and leaves the gate
    /// latched; a later successful quiesce reopens it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn should_time_out_quiesce_and_leave_gate_latched_when_pass_never_drains() {
        let (mgr, _counter) = make_manager();
        wedge_sync_slot(&mgr);

        let drained = tokio::time::timeout(
            Duration::from_secs(2),
            mgr.quiesce_within(Duration::from_millis(100)),
        )
        .await
        .expect("bounded quiesce must return at its deadline");
        assert!(!drained, "a wedged pass must be reported as non-drained");
        assert!(
            mgr.sync_admission_closed(),
            "gate must stay up after a timed-out drain"
        );

        mgr.release_sync_slot_for_test();
        assert!(mgr.quiesce().await);
        assert!(!mgr.sync_admission_closed());
    }

    /// Admission stays shut for as long as the drain's guard is held and
    /// is restored when it drops.
    #[tokio::test]
    async fn should_bar_passes_until_the_quiesce_guard_drops() {
        let (mgr, counter) = make_manager();

        let guard = mgr
            .quiesce_held()
            .await
            .expect("an idle coordinator must drain immediately");
        assert!(mgr.sync_admission_closed());

        assert!(mgr.sync_now(true).await.is_empty());
        assert_eq!(completions(&counter), 0);

        drop(guard);

        assert!(!mgr.sync_admission_closed());
        mgr.sync_now(true).await;
        assert_eq!(completions(&counter), 1);
    }

    /// Overlapping holders compose: the gate reopens only when the last
    /// guard drops.
    #[tokio::test]
    async fn should_reopen_admission_only_after_the_last_quiesce_guard_drops() {
        let (mgr, _counter) = make_manager();

        let outer = mgr.quiesce_held().await.expect("drain");
        let inner = mgr.quiesce_held().await.expect("drain");

        drop(inner);
        assert!(
            mgr.sync_admission_closed(),
            "the outer holder is still mutating; admission must stay shut"
        );

        drop(outer);
        assert!(!mgr.sync_admission_closed());
    }

    /// The shutdown drain seals the gate: no later pass, drain or restart
    /// reopens it.
    #[tokio::test]
    async fn should_never_reopen_admission_after_a_sealed_quiesce() {
        let (mgr, counter) = make_manager();

        assert!(mgr.quiesce_sealed_within(Duration::from_secs(1)).await);
        assert!(mgr.sync_admission_closed(), "seal must leave the gate shut");

        assert!(mgr.sync_now(true).await.is_empty());
        assert_eq!(completions(&counter), 0);

        assert!(mgr.quiesce().await);
        assert!(mgr.sync_admission_closed());
        assert!(mgr.sync_now(true).await.is_empty());
        assert_eq!(completions(&counter), 0);
        assert!(!mgr.is_syncing());
    }

    /// A sealed drain that times out still seals, and reports non-drained:
    /// once the wedged pass is gone, a direct pass can neither reopen
    /// admission nor stamp nor dispatch a completion.
    #[tokio::test]
    async fn should_seal_admission_even_when_the_sealed_quiesce_times_out() {
        let (mgr, counter) = make_manager();
        wedge_sync_slot(&mgr);

        assert!(!mgr.quiesce_sealed_within(Duration::from_millis(50)).await);

        mgr.release_sync_slot_for_test();
        assert!(mgr.sync_now(true).await.is_empty());
        assert!(
            mgr.sync_admission_closed(),
            "a sealed gate survives the drained-latch reopen"
        );
        assert_eq!(completions(&counter), 0);
        assert_eq!(mgr.last_sync_unix_seconds(), None);
        assert!(!mgr.is_syncing());
    }

    /// A drain cancels the pass token before it waits, so a pass that
    /// took its token before the drain is on the cancelled lineage.
    #[tokio::test]
    async fn should_cancel_the_pass_token_when_quiescing() {
        let (mgr, _counter) = make_manager();
        let in_flight = mgr.pass_token();

        assert!(mgr.quiesce().await);

        assert!(in_flight.is_cancelled(), "the drain stops the pass");
        assert!(!mgr.pass_token().is_cancelled());
    }

    /// A pass stopped before its scan produced anything is not a
    /// completed pass: no timestamp and no completion event.
    ///
    /// The pass is parked on the coordinator-slot read (after it took its
    /// token and the slot), stopped there, then released: with no
    /// coordinator it yields the empty summary under a cancelled token.
    /// Polling the pass by hand makes that order an assertion: a pass that
    /// read the coordinator before claiming the slot fails here instead
    /// of waiting on the lock this test holds.
    #[tokio::test]
    async fn should_not_stamp_or_dispatch_when_cancelled_pass_is_empty() {
        let parts = make_manager_parts();
        let mgr = Arc::clone(&parts.manager);

        let slot_writer = parts.coordinator_slot.write().await;
        let pass = mgr.sync_now(true);
        tokio::pin!(pass);
        assert!(
            futures::poll!(pass.as_mut()).is_pending(),
            "the pass must wait for the coordinator read lock"
        );
        assert!(
            mgr.is_syncing(),
            "the pass must claim the sync slot before reading the coordinator"
        );

        mgr.stop();
        drop(slot_writer);
        let summary = tokio::time::timeout(Duration::from_secs(5), pass)
            .await
            .expect("the pass must finish once the slot lock is released");

        assert!(summary.is_empty());
        assert_eq!(
            summary.sync_unix_seconds, 0,
            "a cut-short pass is unstamped"
        );
        assert_eq!(mgr.last_sync_unix_seconds(), None);
        assert_eq!(completions(&parts.counter), 0);
        assert!(!mgr.is_syncing());

        // The stop rotated the token: the next pass is not born cancelled.
        mgr.sync_now(true).await;
        assert_eq!(completions(&parts.counter), 1);
    }

    /// `sync_wallet` behind an in-flight pass reports `None` and leaves
    /// that pass's slot alone.
    #[tokio::test]
    async fn should_return_none_when_slot_is_held() {
        let parts = make_manager_parts();
        let dir = tempfile::tempdir().expect("tempdir");
        *parts.coordinator_slot.write().await = Some(empty_coordinator(dir.path()));
        let mgr = parts.manager;
        wedge_sync_slot(&mgr);

        let outcome = mgr
            .sync_wallet(&[7u8; 32], true)
            .await
            .expect("a refusal is not an error");

        assert!(outcome.is_none());
        assert!(
            mgr.is_syncing(),
            "the refused call must not release the in-flight pass's slot"
        );
        assert!(!mgr.sync_admission_closed());
    }

    /// `sync_wallet` behind a closed gate reports `None` and releases the
    /// slot it briefly claimed.
    #[tokio::test]
    async fn should_return_none_when_admission_is_shut() {
        let parts = make_manager_parts();
        let dir = tempfile::tempdir().expect("tempdir");
        *parts.coordinator_slot.write().await = Some(empty_coordinator(dir.path()));
        let mgr = parts.manager;
        let _guard = mgr.quiesce_held().await.expect("drain");

        let outcome = mgr
            .sync_wallet(&[7u8; 32], true)
            .await
            .expect("a refusal is not an error");

        assert!(outcome.is_none());
        assert!(!mgr.is_syncing(), "the slot must be released on the bail");
        assert!(mgr.sync_admission_closed());
    }

    /// An admitted `sync_wallet` for a wallet the coordinator does not
    /// know reports `None`, fires no completion event, leaves no
    /// timestamp, and clears a drained latch on the way in.
    #[tokio::test]
    async fn should_admit_sync_wallet_and_report_none_for_an_unbound_wallet() {
        let parts = make_manager_parts();
        let dir = tempfile::tempdir().expect("tempdir");
        *parts.coordinator_slot.write().await = Some(empty_coordinator(dir.path()));
        let mgr = parts.manager;

        wedge_sync_slot(&mgr);
        assert!(!mgr.quiesce_within(Duration::from_millis(50)).await);
        mgr.release_sync_slot_for_test();
        assert!(
            mgr.sync_admission_closed(),
            "latch outlives the wedged pass"
        );

        let outcome = mgr
            .sync_wallet(&[7u8; 32], true)
            .await
            .expect("the pass itself succeeds");

        assert!(outcome.is_none());
        assert!(!mgr.sync_admission_closed(), "the call cleared the latch");
        assert!(!mgr.is_syncing());
        assert_eq!(completions(&parts.counter), 0);
        assert_eq!(mgr.last_sync_unix_seconds(), None);
    }

    /// With no coordinator configured `sync_wallet` returns before it
    /// reaches admission: a drained latch is left as it was.
    #[tokio::test]
    async fn should_leave_admission_untouched_when_sync_wallet_finds_no_coordinator() {
        let (mgr, _counter) = make_manager();

        wedge_sync_slot(&mgr);
        assert!(!mgr.quiesce_within(Duration::from_millis(50)).await);
        mgr.release_sync_slot_for_test();

        let outcome = mgr
            .sync_wallet(&[7u8; 32], true)
            .await
            .expect("no coordinator is not an error");

        assert!(outcome.is_none());
        assert!(
            mgr.sync_admission_closed(),
            "the coordinator read comes before admission"
        );
        assert!(!mgr.is_syncing());
    }

    /// The first pass runs as soon as the loop starts, not one interval
    /// later (the default interval is far longer than the wait here).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn should_run_first_pass_immediately_after_start() {
        let (mgr, counter) = make_manager();

        Arc::clone(&mgr).start();
        wait_for_a_completion(&counter, "the loop never ran its first pass").await;
        assert!(mgr.last_sync_unix_seconds().is_some());

        assert!(mgr.quiesce().await);
    }

    /// `start()` on a running loop is a no-op: it neither restarts the loop
    /// (which would run another immediate first pass) nor spawns a second.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn should_ignore_start_when_loop_is_running() {
        let parts = make_manager_parts();
        let mgr = parts.manager;

        Arc::clone(&mgr).start();
        wait_for_a_completion(&parts.counter, "the loop never ran its first pass").await;

        Arc::clone(&mgr).start();
        assert!(mgr.is_running());
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(
            completions(&parts.counter),
            1,
            "a second start must not run another first pass"
        );

        mgr.stop();
        assert!(!mgr.is_running(), "one stop cancels the only loop");
        let report = parts.registry.shutdown().await;
        assert!(report.all_clean(), "clean join: {report:?}");
    }

    /// A `stop()` followed at once by `start()` leaves the new loop
    /// running and cancellable, and both generations join cleanly.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn should_keep_new_loop_cancellable_after_stop_then_quick_start() {
        let parts = make_manager_parts();
        let mgr = parts.manager;

        Arc::clone(&mgr).start();
        assert!(mgr.is_running());

        mgr.stop();
        assert!(!mgr.is_running(), "stop() clears the running flag at once");

        Arc::clone(&mgr).start();
        assert!(mgr.is_running(), "loop B must be running after the restart");

        mgr.stop();
        assert!(!mgr.is_running());
        let report = parts.registry.shutdown().await;
        assert!(
            report.all_clean(),
            "clean shutdown after restart: {report:?}"
        );
    }
}
