//! A sync pass against a wallet that is removed, re-added, re-keyed or has its scan restarted
//! around it.
//!
//! The pass runs through `NetworkShieldedCoordinator::sync`. A lock the test holds stops it: the
//! store's read guard before it appends or commits anything, the delivery lock once it committed
//! and before it hands its hosts anything. Both locks are fair, so what queues first runs first.

use crate::test_support::prelude::*;
use crate::test_support::RecordingPersister;
use std::future::Future;
use std::pin::Pin;

use drive_proof_verifier::types::{
    ShieldedEncryptedNote, ShieldedEncryptedNotes, ShieldedEncryptedNotesQuery,
};
use tokio_util::sync::CancellationToken;

use super::NetworkShieldedCoordinator;
use crate::changeset::{ShieldedChangeSet, ShieldedSubwalletStartState, ShieldedSyncStartState};
use crate::manager::shielded_sync::ShieldedSyncPassSummary;
use crate::wallet::shielded::cancelled_scan_tests::{chunked_pool, note_to, tree_path};
use crate::wallet::shielded::{ShieldedNote, ShieldedStore, SubwalletId};

/// The pool's notes, by position. None decrypts for any wallet; each carries the nullifier its
/// action spent.
const POOL_SIZE: u64 = 2100;
/// Where the restored note's spend landed.
const SPENT_AT: u64 = 1500;
/// The older snapshot's watermark: before the spend.
const SNAPSHOT_WATERMARK: u64 = 1000;

const WALLET: WalletId = [0x5A; 32];
/// A note whose spend landed at [`SPENT_AT`].
const SPENT_NULLIFIER: [u8; 32] = [0x4E; 32];
/// A note no action spends.
const UNSPENT_NULLIFIER: [u8; 32] = [0x4F; 32];

fn pool_note(position: u64) -> ShieldedEncryptedNote {
    let mut cmx = [0u8; 32];
    cmx[..8].copy_from_slice(&(position + 1).to_le_bytes());
    let mut nullifier = [0xC0; 32];
    nullifier[..8].copy_from_slice(&position.to_le_bytes());
    if position == SPENT_AT {
        nullifier = SPENT_NULLIFIER;
    }
    ShieldedEncryptedNote {
        cmx: cmx.to_vec(),
        nullifier: nullifier.to_vec(),
        cv_net: vec![0; 32],
        encrypted_note: Vec::new(),
    }
}

/// A mock network serving the pool to a pass starting at any chunk.
async fn pool_sdk() -> Arc<dash_sdk::Sdk> {
    let mut sdk = dash_sdk::Sdk::new_mock();
    let count = 2048
        * u32::from(
            sdk.version()
                .drive_abci
                .query
                .shielded_queries
                .max_query_chunks,
        );
    let notes: Vec<_> = (0..POOL_SIZE).map(pool_note).collect();
    let starts: BTreeSet<u64> = (0..POOL_SIZE)
        .step_by(2048)
        .flat_map(|first| (0..64).map(move |window| first + u64::from(count) * window))
        .collect();
    for start_index in starts {
        let from = start_index.min(POOL_SIZE) as usize;
        let to = (start_index + u64::from(count)).min(POOL_SIZE) as usize;
        sdk.mock()
            .expect_fetch(
                ShieldedEncryptedNotesQuery { start_index, count },
                Some(ShieldedEncryptedNotes {
                    notes: notes[from..to].to_vec(),
                    total_count: POOL_SIZE,
                }),
            )
            .await
            .unwrap();
    }
    Arc::new(sdk)
}

fn note(nullifier: [u8; 32]) -> ShieldedNote {
    ShieldedNote {
        position: u64::from(nullifier[0]),
        cmx: nullifier,
        nullifier,
        block_height: 1,
        is_spent: false,
        value: 1_000,
        note_data: vec![0u8; 115],
    }
}

/// The host's snapshot of the spent and the unspent note, scanned up to [`SNAPSHOT_WATERMARK`].
fn older_snapshot(id: SubwalletId) -> ShieldedSyncStartState {
    ShieldedSyncStartState {
        per_subwallet: BTreeMap::from([(
            id,
            ShieldedSubwalletStartState {
                notes: vec![note(SPENT_NULLIFIER), note(UNSPENT_NULLIFIER)],
                has_sync_state: true,
                last_synced_index: SNAPSHOT_WATERMARK,
                ..Default::default()
            },
        )]),
        ..Default::default()
    }
}

fn coordinator_on(
    sdk: Arc<dash_sdk::Sdk>,
    path: &std::path::Path,
) -> Arc<NetworkShieldedCoordinator> {
    Arc::new(NetworkShieldedCoordinator::new(
        sdk,
        Network::Testnet,
        path.to_path_buf(),
        fixtures::open_store(path),
    ))
}

fn remove_store_files(path: &std::path::Path) {
    for suffix in ["", "-wal", "-shm", ".lock"] {
        let mut file = path.as_os_str().to_owned();
        file.push(suffix);
        let _ = std::fs::remove_file(file);
    }
}

async fn sync(coordinator: &NetworkShieldedCoordinator) -> ShieldedSyncPassSummary {
    coordinator.sync(true, &CancellationToken::new()).await
}

type Host = RecordingPersister;

fn taken(host: &Host) -> Vec<ShieldedChangeSet> {
    let stored = host.stored_changesets().into_iter();
    stored.filter_map(|changeset| changeset.shielded).collect()
}

/// Whether any changeset the host took touches `id`.
fn took_any_for(host: &Host, id: SubwalletId) -> bool {
    taken(host).iter().any(|changeset| {
        changeset.notes_saved.contains_key(&id)
            || changeset.nullifiers_spent.contains_key(&id)
            || changeset.synced_indices.contains_key(&id)
    })
}

fn took_spent(host: &Host, id: SubwalletId, nullifier: [u8; 32]) -> bool {
    taken(host).iter().any(|changeset| {
        let spent = changeset.nullifiers_spent.get(&id);
        spent.is_some_and(|spent| spent.contains(&nullifier))
    })
}

fn took_position(host: &Host, id: SubwalletId, position: u64) -> bool {
    taken(host)
        .iter()
        .any(|changeset| changeset.synced_indices.get(&id) == Some(&position))
}

/// Register `wallet`'s `accounts` under `seed` with `host` as its persister.
async fn register_accounts(
    coordinator: &NetworkShieldedCoordinator,
    wallet: WalletId,
    host: &Arc<Host>,
    seed: &[u8; 64],
    accounts: &[u32],
) {
    let views = accounts
        .iter()
        .map(|&account| {
            (
                account,
                fixtures::orchard_keys(seed, account).viewing_keys(),
            )
        })
        .collect();
    coordinator
        .register_wallet(wallet, views, WalletPersister::new(wallet, host.clone()))
        .await
        .unwrap();
}

async fn register_with(coordinator: &NetworkShieldedCoordinator, host: &Arc<Host>) {
    register_accounts(coordinator, WALLET, host, &[42; 64], &[0]).await;
}

async fn restore(coordinator: &NetworkShieldedCoordinator, id: SubwalletId) {
    coordinator
        .restore_for_wallet(WALLET, &older_snapshot(id))
        .await
        .unwrap();
    coordinator.mark_hydrated(WALLET, true).await;
}

async fn watermark(coordinator: &NetworkShieldedCoordinator, id: SubwalletId) -> u64 {
    let store = coordinator.store().read().await;
    store.last_synced_note_index(id).unwrap()
}

async fn unspent(coordinator: &NetworkShieldedCoordinator, id: SubwalletId) -> BTreeSet<[u8; 32]> {
    let store = coordinator.store().read().await;
    let notes = store.get_unspent_notes(id).unwrap();
    notes.into_iter().map(|note| note.nullifier).collect()
}

type Pass<'a> = Pin<Box<dyn Future<Output = ShieldedSyncPassSummary> + 'a>>;

/// Polls `pass` until `stopped`, which must hold before the pass ends.
async fn run_until(pass: &mut Pass<'_>, mut stopped: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !stopped() {
        assert!(futures::poll!(pass.as_mut()).is_pending(), "the pass ended");
        assert!(std::time::Instant::now() < deadline, "the pass never stops");
        tokio::task::yield_now().await;
    }
}

/// Runs `change` while a pass that listed the wallets waits to write to the store, then lets both
/// go. The pass has scanned and has written nothing by then.
async fn pass_around<T>(
    coordinator: &NetworkShieldedCoordinator,
    change: impl Future<Output = T>,
) -> (ShieldedSyncPassSummary, T) {
    let shared = coordinator.store().read().await;
    let mut pass: Pass<'_> = Box::pin(sync(coordinator));
    // A queued writer takes the free permits, so no further reader gets in
    run_until(&mut pass, || coordinator.store().try_read().is_err()).await;
    let mut change = Box::pin(change);
    assert!(
        futures::poll!(change.as_mut()).is_pending(),
        "the change waits for the store behind the pass"
    );
    drop(shared);
    tokio::time::timeout(Duration::from_secs(60), async {
        tokio::join!(pass, change)
    })
    .await
    .expect("neither waits for the other")
}

/// The wallet's next pass, from the restored snapshot, scans the spend that landed above the
/// snapshot's watermark and hands it to `host`.
async fn assert_next_pass_scans_the_spend(
    coordinator: &NetworkShieldedCoordinator,
    host: &Arc<Host>,
    id: SubwalletId,
) {
    let outcome = sync(coordinator).await;
    assert_eq!(outcome.success_count(), 1, "{outcome:?}");
    assert_eq!(
        unspent(coordinator, id).await,
        BTreeSet::from([UNSPENT_NULLIFIER]),
        "the spend above the snapshot's watermark is scanned"
    );
    assert!(took_spent(host, id, SPENT_NULLIFIER));
    assert_eq!(watermark(coordinator, id).await, POOL_SIZE);
}

/// A wallet removed under a pass that listed it, and optionally added again under the same id and
/// keys before the pass goes on. Restored from an older snapshot, the wallet's next pass scans from
/// that snapshot's watermark.
async fn removal_before_the_pass_writes(re_add: bool) {
    let path = tree_path();
    let coordinator = coordinator_on(pool_sdk().await, &path);
    let id = SubwalletId::new(WALLET, 0);
    let removed_host = Arc::new(Host::new());
    register_with(&coordinator, &removed_host).await;
    coordinator.mark_hydrated(WALLET, true).await;

    let host = Arc::new(Host::new());
    pass_around(&coordinator, async {
        coordinator.unregister_wallet(WALLET).await;
        if re_add {
            register_with(&coordinator, &host).await;
            restore(&coordinator, id).await;
        }
    })
    .await;

    assert!(
        !took_any_for(&removed_host, id),
        "the pass hands the removed wallet's host nothing"
    );
    if re_add {
        // The pass starts over for the re-added wallet, or leaves it to the next one
        sync(&coordinator).await;
        assert_eq!(
            unspent(&coordinator, id).await,
            BTreeSet::from([UNSPENT_NULLIFIER])
        );
        assert!(took_spent(&host, id, SPENT_NULLIFIER));
    } else {
        assert_eq!(
            watermark(&coordinator, id).await,
            0,
            "the pass writes no watermark for the removed wallet"
        );
        let store = coordinator.store().read().await;
        assert!(store.get_all_notes(id).unwrap().is_empty());
        drop(store);
        register_with(&coordinator, &host).await;
        restore(&coordinator, id).await;
        assert_next_pass_scans_the_spend(&coordinator, &host, id).await;
    }
    drop(coordinator);
    remove_store_files(&path);
}

#[tokio::test]
async fn should_leave_a_wallet_removed_under_a_pass_unscanned() {
    removal_before_the_pass_writes(false).await;
}

#[tokio::test]
async fn should_scan_a_wallet_re_added_under_a_pass_from_its_own_snapshot() {
    removal_before_the_pass_writes(true).await;
}

/// The wallet re-bound under new keys under a pass that listed the old ones: nothing the pass
/// scanned with the old key is left in the store or reaches the new registration's host.
#[tokio::test]
async fn should_write_nothing_for_a_key_replaced_under_a_pass() {
    const OLD_SEED: [u8; 64] = [42; 64];
    const NEW_SEED: [u8; 64] = [43; 64];
    let address = |seed: &[u8; 64]| {
        fixtures::orchard_keys(seed, 0)
            .viewing_keys()
            .default_address
    };
    let (sdk, _) = chunked_pool(&[vec![
        note_to(address(&OLD_SEED), 111),
        note_to(address(&NEW_SEED), 222),
    ]])
    .await;
    let path = tree_path();
    let coordinator = coordinator_on(sdk, &path);
    let id = SubwalletId::new(WALLET, 0);
    register_accounts(
        &coordinator,
        WALLET,
        &Arc::new(Host::new()),
        &OLD_SEED,
        &[0],
    )
    .await;
    coordinator.mark_hydrated(WALLET, true).await;

    let host = Arc::new(Host::new());
    pass_around(
        &coordinator,
        register_accounts(&coordinator, WALLET, &host, &NEW_SEED, &[0]),
    )
    .await;
    sync(&coordinator).await;

    let store = coordinator.store().read().await;
    let values: Vec<u64> = store
        .get_all_notes(id)
        .unwrap()
        .into_iter()
        .map(|note| note.value)
        .collect();
    drop(store);
    assert_eq!(values, vec![222], "only the new key's note");
    assert!(taken(&host)
        .iter()
        .flat_map(|changeset| changeset.notes_saved.get(&id).into_iter().flatten())
        .all(|note| note.value == 222));
    drop(coordinator);
    remove_store_files(&path);
}

/// The scan restarted under a pass that listed the wallets: the tree and the positions the pass
/// leaves are those of one whole scan, never the pass's own over an emptied tree.
#[tokio::test]
async fn should_rebuild_the_whole_tree_when_the_scan_restarts_under_a_pass() {
    let path = tree_path();
    let coordinator = coordinator_on(pool_sdk().await, &path);
    let id = SubwalletId::new(WALLET, 0);
    let host = Arc::new(Host::new());
    register_with(&coordinator, &host).await;
    restore(&coordinator, id).await;

    let (_, restarted) = pass_around(&coordinator, coordinator.restart_scan()).await;
    restarted.unwrap();
    sync(&coordinator).await;

    let store = coordinator.store().read().await;
    assert_eq!(store.tree_size().unwrap(), POOL_SIZE);
    drop(store);
    assert_eq!(watermark(&coordinator, id).await, POOL_SIZE);
    assert_eq!(
        unspent(&coordinator, id).await,
        BTreeSet::from([UNSPENT_NULLIFIER])
    );
    assert!(took_spent(&host, id, SPENT_NULLIFIER));
    drop(coordinator);
    remove_store_files(&path);
}

/// A restart that fails while a pass that already scanned waits to hand its host the changeset:
/// the host still takes what the pass found, and the wallet stays registered.
#[tokio::test]
async fn should_hand_over_a_scanned_pass_when_a_restart_fails() {
    let path = tree_path();
    let coordinator = coordinator_on(pool_sdk().await, &path);
    let id = SubwalletId::new(WALLET, 0);
    let host = Arc::new(Host::new());
    register_with(&coordinator, &host).await;
    restore(&coordinator, id).await;

    host.refuse_stores(Some(PersistenceErrorKind::Transient));
    change_before_the_host_save(
        &coordinator,
        id,
        async {
            assert!(coordinator.restart_scan().await.is_err());
            host.refuse_stores(None);
            host.clear_stored();
        },
        async {},
    )
    .await;

    assert!(took_spent(&host, id, SPENT_NULLIFIER));
    assert!(took_position(&host, id, POOL_SIZE));
    assert_eq!(coordinator.registered_subwallets().await, vec![id]);
    drop(coordinator);
    remove_store_files(&path);
}

/// The first-listed wallet removed under a pass: the next listed wallet drives the stream, and its
/// own note is saved under it, not under the removed wallet's key.
#[tokio::test]
async fn should_scan_with_the_next_wallet_when_the_first_listed_is_removed_under_a_pass() {
    const FIRST: WalletId = [0x01; 32];
    const SECOND: WalletId = [0x02; 32];
    let first_seed = [1u8; 64];
    let second_seed = [2u8; 64];
    let address = |seed: &[u8; 64]| {
        fixtures::orchard_keys(seed, 0)
            .viewing_keys()
            .default_address
    };
    let (sdk, _) = chunked_pool(&[vec![
        note_to(address(&first_seed), 111),
        note_to(address(&second_seed), 222),
    ]])
    .await;
    let path = tree_path();
    let coordinator = coordinator_on(sdk, &path);
    let first = SubwalletId::new(FIRST, 0);
    let second = SubwalletId::new(SECOND, 0);
    let first_host = Arc::new(Host::new());
    let host = Arc::new(Host::new());
    register_accounts(&coordinator, FIRST, &first_host, &first_seed, &[0]).await;
    register_accounts(&coordinator, SECOND, &host, &second_seed, &[0]).await;
    coordinator.mark_hydrated(FIRST, true).await;
    coordinator.mark_hydrated(SECOND, true).await;

    let (outcome, ()) = pass_around(&coordinator, coordinator.unregister_wallet(FIRST)).await;
    assert_eq!(outcome.success_count(), 1, "{outcome:?}");

    let store = coordinator.store().read().await;
    let values = |id| -> Vec<u64> {
        let notes = store.get_all_notes(id).unwrap();
        notes.into_iter().map(|note| note.value).collect()
    };
    assert_eq!(values(second), vec![222], "the kept wallet's own note");
    assert!(values(first).is_empty());
    drop(store);
    let host_values: Vec<u64> = taken(&host)
        .iter()
        .flat_map(|changeset| changeset.notes_saved.get(&second).cloned())
        .flatten()
        .map(|note| note.value)
        .collect();
    assert_eq!(
        host_values,
        vec![222],
        "the kept wallet's host takes its note"
    );
    assert!(!took_any_for(&first_host, first));
    drop(coordinator);
    remove_store_files(&path);
}

/// Runs `change` after a pass committed its scan and before it hands the hosts anything. `change`
/// must wait for the delivery lock first.
async fn change_before_the_host_save(
    coordinator: &NetworkShieldedCoordinator,
    id: SubwalletId,
    change: impl Future<Output = ()>,
    then: impl Future<Output = ()>,
) {
    let delivery = coordinator.fan_out.lock().await;
    let mut change = Box::pin(change);
    assert!(futures::poll!(change.as_mut()).is_pending());
    let mut pass: Pass<'_> = Box::pin(sync(coordinator));
    run_until(&mut pass, || {
        coordinator
            .store()
            .try_read()
            .is_ok_and(|store| store.last_synced_note_index(id).unwrap() == POOL_SIZE)
    })
    .await;
    // Past its commit, on to the delivery lock behind `change`
    for _ in 0..1_000 {
        assert!(futures::poll!(pass.as_mut()).is_pending());
        tokio::task::yield_now().await;
    }
    drop(delivery);
    change.await;
    then.await;
    pass.await;
}

/// A wallet removed and added again under the same keys after a pass scanned it, but before the
/// pass hands its host the changeset: that pass's spend and watermark belong to the removed
/// registration, and the re-added wallet's own next pass scans from its restored snapshot.
#[tokio::test]
async fn should_hand_a_wallet_re_added_before_the_host_save_nothing() {
    let path = tree_path();
    let coordinator = coordinator_on(pool_sdk().await, &path);
    let id = SubwalletId::new(WALLET, 0);
    let removed_host = Arc::new(Host::new());
    register_with(&coordinator, &removed_host).await;
    restore(&coordinator, id).await;

    let host = Arc::new(Host::new());
    change_before_the_host_save(
        &coordinator,
        id,
        coordinator.unregister_wallet(WALLET),
        async {
            register_with(&coordinator, &host).await;
            restore(&coordinator, id).await;
        },
    )
    .await;

    assert!(!took_any_for(&removed_host, id));
    assert!(
        !took_any_for(&host, id),
        "the pass hands the re-added wallet's host nothing"
    );
    assert_eq!(watermark(&coordinator, id).await, SNAPSHOT_WATERMARK);
    assert_next_pass_scans_the_spend(&coordinator, &host, id).await;
    drop(coordinator);
    remove_store_files(&path);
}

/// A re-bind that drops account 1 after a pass scanned both accounts, before the pass hands its
/// host the changeset: the new persister gets nothing of the dropped account, and all of the kept
/// account's, so the host's watermark for it never runs past a spend the host was not handed.
#[tokio::test]
async fn should_hand_the_kept_account_to_the_new_host_of_a_re_bind() {
    let path = tree_path();
    let coordinator = coordinator_on(pool_sdk().await, &path);
    let kept = SubwalletId::new(WALLET, 0);
    let dropped = SubwalletId::new(WALLET, 1);
    register_accounts(
        &coordinator,
        WALLET,
        &Arc::new(Host::new()),
        &[42; 64],
        &[0, 1],
    )
    .await;
    restore(&coordinator, kept).await;

    let host = Arc::new(Host::new());
    change_before_the_host_save(
        &coordinator,
        kept,
        register_accounts(&coordinator, WALLET, &host, &[42; 64], &[0]),
        async {},
    )
    .await;

    assert!(
        took_spent(&host, kept, SPENT_NULLIFIER),
        "the new host takes the kept account's spend"
    );
    assert!(took_position(&host, kept, POOL_SIZE));
    assert!(
        !took_any_for(&host, dropped),
        "the new host takes nothing of the dropped account"
    );
    drop(coordinator);
    remove_store_files(&path);
}
