//! What a pass tells a host that holds spends of its own ([`ShieldedPassEvidence`]), and every way
//! a pass can end without telling it anything.

use super::*;
use crate::changeset::{ShieldedSubwalletStartState, ShieldedSyncStartState};
use drive_proof_verifier::types::{
    NoParamQuery, ShieldedAnchors, ShieldedEncryptedNotes, ShieldedEncryptedNotesQuery,
    ShieldedNotesCount,
};

const SET_HEIGHT: u64 = 50;
const WALLET: WalletId = [0x11; 32];
const ID: SubwalletId = SubwalletId {
    wallet_id: WALLET,
    account_index: 1,
};
const STILL_RECORDED: [u8; 32] = [0xEE; 32];
const PRUNED: [u8; 32] = [0x22; 32];
const UNSPENT: [u8; 32] = [0x61; 32];

fn range(sdk: &dash_sdk::Sdk, chunk: u64) -> ShieldedEncryptedNotesQuery {
    let count = 2048
        * u32::from(
            sdk.version()
                .drive_abci
                .query
                .shielded_queries
                .max_query_chunks,
        );
    ShieldedEncryptedNotesQuery {
        start_index: u64::from(count) * chunk,
        count,
    }
}

async fn serve_range(sdk: &mut dash_sdk::Sdk, chunk: u64, notes: u8, total_count: u64) {
    let query = range(sdk, chunk);
    let notes = (0..notes)
        .map(|n| ShieldedEncryptedNote {
            cmx: [vec![n, chunk as u8], vec![0; 30]].concat(),
            nullifier: vec![0xAA; 32],
            cv_net: vec![],
            encrypted_note: vec![],
        })
        .collect();
    sdk.mock()
        .expect_fetch(query, Some(ShieldedEncryptedNotes { notes, total_count }))
        .await
        .unwrap();
}

async fn refuse_range(sdk: &mut dash_sdk::Sdk, chunk: u64) {
    let query = range(sdk, chunk);
    assert!(
        sdk.mock()
            .remove_fetch_expectation::<ShieldedEncryptedNotes, _>(query)
            .await
    );
}

/// An SDK whose pool reads empty and whose anchor set holds [`STILL_RECORDED`], both proved at
/// [`SET_HEIGHT`].
async fn empty_pool() -> dash_sdk::Sdk {
    let mut sdk = dash_sdk::Sdk::new_mock();
    for chunk in 0..16 {
        serve_range(&mut sdk, chunk, 0, 0).await;
    }
    sdk.mock()
        .expect_fetch(NoParamQuery {}, Some(ShieldedAnchors(vec![STILL_RECORDED])))
        .await
        .unwrap();
    sdk.mock()
        .set_response_height_of::<ShieldedAnchors>(SET_HEIGHT)
        .set_response_height_of::<ShieldedNotesCount>(SET_HEIGHT)
        .set_response_height_of::<ShieldedEncryptedNotes>(SET_HEIGHT);
    sdk
}

fn views(seed: u8, account: u32) -> BTreeMap<u32, AccountViewingKeys> {
    BTreeMap::from([(
        account,
        fixtures::orchard_keys(&[seed; 64], account).viewing_keys(),
    )])
}

/// A coordinator with [`ID`] bound, over a store whose tree held `tree` leaves when it was opened.
async fn coordinator_on(
    dir: &std::path::Path,
    sdk: dash_sdk::Sdk,
    tree: u64,
    host: Arc<dyn PlatformWalletPersistence>,
) -> Arc<NetworkShieldedCoordinator> {
    std::fs::create_dir_all(dir).unwrap();
    let db_path = dir.join("tree.sqlite");
    {
        let mut store = fixtures::open_store(&db_path);
        for leaf in 0..tree {
            store
                .append_commitment(&[leaf as u8 + 1; 32], true)
                .unwrap();
        }
    }
    let coordinator = Arc::new(NetworkShieldedCoordinator::new(
        Arc::new(sdk),
        Network::Testnet,
        db_path.clone(),
        fixtures::open_store(&db_path),
    ));
    coordinator
        .register_wallet(WALLET, views(0x42, 1), WalletPersister::new(WALLET, host))
        .await
        .unwrap();
    coordinator
}

async fn hold_note(
    coordinator: &NetworkShieldedCoordinator,
    id: SubwalletId,
    position: u64,
    nullifier: [u8; 32],
    is_spent: bool,
) {
    coordinator
        .store()
        .write()
        .await
        .save_note(id, &held_note(position, nullifier, is_spent))
        .unwrap();
}

fn held_note(position: u64, nullifier: [u8; 32], is_spent: bool) -> ShieldedNote {
    ShieldedNote {
        position,
        is_spent,
        ..fixtures::note(
            [0x70 + position as u8; 32],
            nullifier,
            1_000,
            vec![0u8; 115],
        )
    }
}

async fn pass(coordinator: &NetworkShieldedCoordinator) -> ShieldedSyncPassSummary {
    coordinator.sync(true, &CancellationToken::new()).await
}

async fn completed_pass(coordinator: &NetworkShieldedCoordinator) -> ShieldedPassEvidence {
    let evidence = pass(coordinator)
        .await
        .evidence
        .expect("an asked-for pass reports its evidence");
    assert_eq!(
        coordinator.last_completed_pass(),
        Some(evidence.heights().0)
    );
    evidence
}

/// Neither the summary nor the coordinator has a completed pass, and a host reading its nullifiers
/// now proves nothing with an earlier pass's evidence.
async fn assert_not_completed(
    coordinator: &NetworkShieldedCoordinator,
    summary: &ShieldedSyncPassSummary,
    earlier: &ShieldedPassEvidence,
    case: &str,
) {
    assert!(summary.evidence.is_none(), "{case}: {summary:?}");
    assert_eq!(coordinator.last_completed_pass(), None, "{case}");
    let reading = coordinator.read_held_nullifiers(&[UNSPENT]).await;
    assert_eq!(
        reading.state(&UNSPENT),
        HeldNullifierState::Unknown,
        "{case}"
    );
    assert!(
        !earlier.proves_spend_cannot_execute(&reading, &PRUNED, SET_HEIGHT - 5, &[UNSPENT]),
        "{case}"
    );
}

/// What a restore does to the store's generations, from a callback that cannot wait.
fn restore_now(coordinator: &NetworkShieldedCoordinator) {
    let mut store = coordinator
        .store
        .try_write()
        .expect("no store guard is held here");
    coordinator.store_epoch.bump_wallet(&mut store, WALLET);
}

/// A host holding spends the coordinator does not know of asks every pass for its evidence and
/// reads its held nullifiers after the pass. A scan proved a block below the set shows nothing
/// about the set's own block; a read is bound to the pass last completed when it was taken, so one
/// pass's evidence never judges another's read; and whatever is unknown, unread or without a height
/// is held.
#[tokio::test]
async fn should_report_a_passs_anchor_evidence_to_a_host_that_asked_for_it() {
    let spent = [0x62; 32];
    let unknown = [0x63; 32];
    let not_read = [0x64; 32];
    let held = [UNSPENT, spent, unknown];
    let mut sdk = empty_pool().await;
    sdk.mock()
        .set_response_height_of::<ShieldedEncryptedNotes>(SET_HEIGHT - 1);
    let dir = temp_dir("pass_evidence");
    let coordinator = coordinator_on(&dir, sdk.clone(), 0, Arc::new(NoPlatformPersistence)).await;
    // What the last completed pass read as each chunk of a pass came in.
    let seen_during_pass: Arc<std::sync::Mutex<Vec<Option<ShieldedPassId>>>> = Arc::default();
    {
        let watched = Arc::downgrade(&coordinator);
        let seen = Arc::clone(&seen_during_pass);
        coordinator.install_progress_handler(Some(Arc::new(move |_, _| {
            if let Some(coordinator) = watched.upgrade() {
                seen.lock().unwrap().push(coordinator.last_completed_pass());
            }
        })));
    }
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    hold_note(&coordinator, ID, 1, spent, true).await;
    assert_eq!(
        coordinator.read_held_nullifiers(&held).await.pass_id(),
        None,
        "no pass has completed"
    );

    assert!(
        pass(&coordinator).await.evidence.is_none(),
        "with nothing of its own to judge, a pass reads no set unless asked"
    );
    assert!(coordinator.last_completed_pass().is_some());

    coordinator.set_pass_evidence_wanted(true);
    let behind = completed_pass(&coordinator).await;
    let behind_read = coordinator.read_held_nullifiers(&held).await;
    assert_eq!(behind.heights().1, SET_HEIGHT);
    assert_eq!(behind.heights().2, SET_HEIGHT - 1);
    assert_eq!(behind_read.pass_id(), Some(behind.heights().0));
    assert_eq!(behind_read.state(&UNSPENT), HeldNullifierState::Unspent);
    assert_eq!(behind_read.state(&spent), HeldNullifierState::Spent);
    assert_eq!(behind_read.state(&unknown), HeldNullifierState::Unknown);
    assert_eq!(behind_read.state(&not_read), HeldNullifierState::Unknown);
    assert_eq!(behind.anchor_recorded_at(&STILL_RECORDED), Some(SET_HEIGHT));
    assert_eq!(behind.anchor_recorded_at(&PRUNED), None);
    assert!(
        !behind.proves_pruned(&PRUNED, SET_HEIGHT - 5),
        "a scan a block below the set proves nothing"
    );
    assert!(!behind.proves_spend_cannot_execute(&behind_read, &PRUNED, SET_HEIGHT - 5, &[UNSPENT]));

    sdk.mock()
        .set_response_height_of::<ShieldedEncryptedNotes>(SET_HEIGHT);
    let covering = completed_pass(&coordinator).await;
    let read = coordinator.read_held_nullifiers(&held).await;
    let cannot_execute = |anchor: &[u8; 32], height: u64, nullifiers: &[[u8; 32]]| {
        covering.proves_spend_cannot_execute(&read, anchor, height, nullifiers)
    };
    assert_eq!(covering.heights().2, SET_HEIGHT);
    assert!(
        cannot_execute(&PRUNED, SET_HEIGHT - 5, &[UNSPENT]),
        "absent from a set the scan covers, in the set before it, nullifier unspent"
    );
    assert!(
        cannot_execute(&PRUNED, SET_HEIGHT, &[UNSPENT]),
        "taken from a set at the same height"
    );
    assert!(
        !cannot_execute(&PRUNED, SET_HEIGHT + 1, &[UNSPENT]),
        "an anchor taken above the set may be newer than it"
    );
    assert!(
        !cannot_execute(&STILL_RECORDED, SET_HEIGHT - 5, &[UNSPENT]),
        "a recorded anchor can still be spent against"
    );
    assert_eq!(
        covering.anchor_recorded_at(&PRUNED),
        None,
        "a set lacking the anchor gives it no height to prove by"
    );
    for (nullifiers, case) in [
        (
            &[UNSPENT, spent][..],
            "a spent nullifier goes to the executed path",
        ),
        (&[UNSPENT, unknown], "a nullifier the library does not know"),
        (&[UNSPENT, not_read], "a nullifier the read did not cover"),
        (&[], "a spend without nullifiers"),
    ] {
        assert!(
            !cannot_execute(&PRUNED, SET_HEIGHT - 5, nullifiers),
            "{case}"
        );
    }

    let next = completed_pass(&coordinator).await;
    let next_read = coordinator.read_held_nullifiers(&held).await;
    assert!(next.heights().0 > covering.heights().0, "pass ids increase");
    assert!(
        next.proves_spend_cannot_execute(&next_read, &PRUNED, SET_HEIGHT - 5, &[UNSPENT]),
        "the next pass proves it on a read taken after it"
    );
    assert!(
        !next.proves_spend_cannot_execute(&read, &PRUNED, SET_HEIGHT - 5, &[UNSPENT]),
        "a pass's evidence never judges a read taken before it"
    );
    assert!(
        !covering.proves_spend_cannot_execute(&next_read, &PRUNED, SET_HEIGHT - 5, &[UNSPENT]),
        "nor a read taken after a later pass"
    );

    let during = std::mem::take(&mut *seen_during_pass.lock().unwrap());
    assert!(
        !during.is_empty() && during.iter().all(Option::is_none),
        "while a pass runs, no pass is the last completed one: {during:?}"
    );

    coordinator.set_pass_evidence_wanted(false);
    assert!(
        pass(&coordinator).await.evidence.is_none(),
        "no longer asked, a pass reports nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A note reads under a pass only while that pass scanned it: not one of a wallet bound after it,
/// and none at all once the store's notes changed other than by a pass.
#[tokio::test]
async fn should_end_the_last_pass_when_notes_change_other_than_by_a_scan() {
    let dir = temp_dir("pass_evidence_lifecycle");
    let coordinator =
        coordinator_on(&dir, empty_pool().await, 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    let first = completed_pass(&coordinator).await;

    let other: WalletId = [0x12; 32];
    let other_id = SubwalletId::new(other, 0);
    let (restored, left) = ([0x65; 32], [0x66; 32]);
    let register_other = |account: u32| {
        coordinator.register_wallet(
            other,
            views(0x43, account),
            WalletPersister::new(other, Arc::new(NoPlatformPersistence)),
        )
    };
    let proves = |evidence: &ShieldedPassEvidence, read: &ShieldedPassNullifiers, nullifier| {
        evidence.proves_spend_cannot_execute(read, &PRUNED, SET_HEIGHT - 5, &[nullifier])
    };

    // A note an earlier session left in the store, of a wallet bound after the pass.
    hold_note(&coordinator, other_id, 8, left, false).await;
    register_other(0).await.unwrap();
    let read = coordinator.read_held_nullifiers(&[UNSPENT, left]).await;
    assert_eq!(read.pass_id(), Some(first.heights().0));
    assert_eq!(read.state(&UNSPENT), HeldNullifierState::Unspent);
    assert_eq!(read.state(&left), HeldNullifierState::Unknown);
    assert!(proves(&first, &read, UNSPENT));
    assert!(!proves(&first, &read, left), "the pass never scanned it");

    let snapshot = ShieldedSyncStartState {
        per_subwallet: BTreeMap::from([(
            other_id,
            ShieldedSubwalletStartState {
                notes: vec![held_note(7, restored, false)],
                ..Default::default()
            },
        )]),
        ..Default::default()
    };
    coordinator
        .restore_for_wallet(other, &snapshot)
        .await
        .unwrap();
    let read = coordinator.read_held_nullifiers(&[UNSPENT, restored]).await;
    assert_eq!(read.pass_id(), None, "a restore ends the last pass");
    assert_eq!(read.state(&restored), HeldNullifierState::Unknown);
    assert!(!proves(&first, &read, restored));

    let scanned = completed_pass(&coordinator).await;
    let read = coordinator.read_held_nullifiers(&[restored]).await;
    assert!(
        proves(&scanned, &read, restored),
        "a pass that scanned it proves it"
    );

    coordinator.unregister_wallet(other).await;
    let read = coordinator.read_held_nullifiers(&[UNSPENT]).await;
    assert_eq!(read.pass_id(), None, "an unregister ends the last pass");
    assert!(!proves(&scanned, &read, UNSPENT));

    register_other(0).await.unwrap();
    completed_pass(&coordinator).await;
    register_other(1).await.unwrap();
    assert_eq!(
        coordinator.last_completed_pass(),
        None,
        "a re-bind that purges a dropped account ends the last pass"
    );

    let before = completed_pass(&coordinator).await;
    coordinator.restart_scan().await.unwrap();
    let read = coordinator.read_held_nullifiers(&[UNSPENT]).await;
    assert_eq!(read.pass_id(), None, "a restart ends the last pass");
    assert!(!proves(&before, &read, UNSPENT));

    let rescanned = completed_pass(&coordinator).await;
    let read = coordinator.read_held_nullifiers(&[UNSPENT]).await;
    assert!(proves(&rescanned, &read, UNSPENT));
    coordinator.mark_restart_due().await.unwrap();
    assert_eq!(
        coordinator.last_completed_pass(),
        None,
        "a restart asked for ends the last pass"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass that waited for another starts only once that one ended, so each completes, in order.
#[tokio::test]
async fn should_complete_one_pass_at_a_time() {
    let dir = temp_dir("pass_evidence_concurrent");
    let coordinator =
        coordinator_on(&dir, empty_pool().await, 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);

    let (one, two) = tokio::join!(pass(&coordinator), pass(&coordinator));

    let ids = [one, two].map(|summary| summary.evidence.expect("completed").heights().0);
    assert_ne!(ids[0], ids[1]);
    assert_eq!(coordinator.last_completed_pass(), ids.into_iter().max());

    let skipped = coordinator.sync(false, &CancellationToken::new()).await;
    assert!(
        skipped.evidence.is_none(),
        "a pass skipped as caught up read nothing"
    );
    assert_eq!(coordinator.last_completed_pass(), ids.into_iter().max());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass whose scan did not reach the pool's end: a range that failed, and a gap between two
/// ranges.
#[tokio::test]
async fn should_not_complete_a_pass_whose_scan_did_not_finish() {
    let dir = temp_dir("pass_evidence_unfinished");
    let mut sdk = empty_pool().await;
    let coordinator = coordinator_on(&dir, sdk.clone(), 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    let earlier = completed_pass(&coordinator).await;

    refuse_range(&mut sdk, 0).await;
    let summary = pass(&coordinator).await;
    assert_eq!(summary.error_count(), 1, "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "a failed scan").await;

    serve_range(&mut sdk, 0, 0, 0).await;
    let earlier = completed_pass(&coordinator).await;
    let total = range(&sdk, 1).start_index + 1;
    for (chunk, notes) in [(0, 2), (1, 1)] {
        refuse_range(&mut sdk, chunk).await;
        serve_range(&mut sdk, chunk, notes, total).await;
    }
    let summary = pass(&coordinator).await;
    assert!(summary.is_empty(), "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "a gap").await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass whose scan was superseded and read again from a new snapshot completes for its wallets.
/// Its anchor set and bounds were read before the change, so it is no evidence. One superseded too
/// often fails.
#[tokio::test]
async fn should_report_no_evidence_from_a_pass_that_started_its_scan_over() {
    let dir = temp_dir("pass_evidence_superseded");
    let coordinator =
        coordinator_on(&dir, empty_pool().await, 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;

    for (changes, completes, case) in [
        (1, true, "read again once"),
        (usize::MAX, false, "superseded each time"),
    ] {
        let earlier = completed_pass(&coordinator).await;
        let watched = Arc::downgrade(&coordinator);
        let left = std::sync::atomic::AtomicUsize::new(changes);
        coordinator.install_progress_handler(Some(Arc::new(move |_, _| {
            let changes =
                left.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
            if let (Ok(_), Some(coordinator)) = (changes, watched.upgrade()) {
                restore_now(&coordinator);
            }
        })));

        let summary = pass(&coordinator).await;

        coordinator.install_progress_handler(None);
        assert_eq!(summary.success_count() == 1, completes, "{case}");
        assert_not_completed(&coordinator, &summary, &earlier, case).await;
    }
    completed_pass(&coordinator).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// What lands after a pass's scan and before its end keeps it from completing: notes that changed,
/// a restart that became due.
#[tokio::test]
async fn should_not_complete_a_pass_whose_store_changed_after_its_scan() {
    let dir = temp_dir("pass_evidence_after_scan");
    let host = Arc::new(RecordingPersistence::default());
    let coordinator = coordinator_on(&dir, empty_pool().await, 0, host.clone()).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    let make_restart_due = |coordinator: &NetworkShieldedCoordinator| {
        coordinator
            .store
            .try_read()
            .unwrap()
            .mark_restart_due()
            .unwrap();
    };

    for (change, case) in [
        (restore_now as fn(&NetworkShieldedCoordinator), "a restore"),
        (make_restart_due, "a due restart"),
    ] {
        let earlier = completed_pass(&coordinator).await;
        let watched = Arc::downgrade(&coordinator);
        *host.1.lock().unwrap() = Some(Box::new(move || change(&watched.upgrade().unwrap())));

        let summary = pass(&coordinator).await;

        *host.1.lock().unwrap() = None;
        assert_eq!(summary.success_count(), 1, "{case}: {summary:?}");
        assert_not_completed(&coordinator, &summary, &earlier, case).await;
    }
    completed_pass(&coordinator).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stop that lands after the scan, before the pass checked its tree.
#[tokio::test]
async fn should_not_complete_a_pass_stopped_after_its_scan() {
    let dir = temp_dir("pass_evidence_late_stop");
    let coordinator =
        coordinator_on(&dir, empty_pool().await, 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    let earlier = completed_pass(&coordinator).await;
    let stop = CancellationToken::new();
    coordinator.cancel_before_tree_check(stop.clone());

    let summary = coordinator.sync(true, &stop).await;

    assert_eq!(summary.success_count(), 1, "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "a late stop").await;
    completed_pass(&coordinator).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass whose changeset the host refused, and one that could not start because the host refused a
/// restart that is due.
#[tokio::test]
async fn should_not_complete_a_pass_the_host_refused() {
    let dir = temp_dir("pass_evidence_refused");
    let host = Arc::new(RecordingPersister::new());
    let coordinator = coordinator_on(&dir, empty_pool().await, 0, host.clone()).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;

    let earlier = completed_pass(&coordinator).await;
    host.refuse_stores(Some(PersistenceErrorKind::Fatal));
    let summary = pass(&coordinator).await;
    assert_eq!(summary.success_count(), 1, "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "a refused changeset").await;

    host.refuse_stores(None);
    let earlier = completed_pass(&coordinator).await;
    host.refuse_stores(Some(PersistenceErrorKind::Fatal));
    coordinator.store().read().await.mark_restart_due().unwrap();
    let summary = pass(&coordinator).await;
    assert_eq!(summary.error_count(), 1, "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "a refused restart").await;

    host.refuse_stores(None);
    completed_pass(&coordinator).await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// A pass that fails before it starts, as it cannot read whether a restart is due.
#[tokio::test]
async fn should_end_the_last_pass_when_the_next_one_cannot_start() {
    let dir = temp_dir("pass_evidence_unreadable");
    let coordinator =
        coordinator_on(&dir, empty_pool().await, 0, Arc::new(NoPlatformPersistence)).await;
    coordinator.set_pass_evidence_wanted(true);
    hold_note(&coordinator, ID, 0, UNSPENT, false).await;
    let earlier = completed_pass(&coordinator).await;
    rusqlite::Connection::open(coordinator.db_path())
        .unwrap()
        .execute_batch("DROP TABLE shielded_store_meta;")
        .unwrap();

    let summary = pass(&coordinator).await;

    assert_eq!(summary.error_count(), 1, "{summary:?}");
    assert_not_completed(&coordinator, &summary, &earlier, "an unreadable store").await;
    let _ = std::fs::remove_dir_all(&dir);
}

/// Host spends fed into a pass's heightless bounds leave the library's own records with other
/// anchors judged exactly as before, and can only hold a record sharing an anchor, never release
/// one.
#[test]
fn should_judge_the_librarys_heightless_records_no_easier_for_host_spends() {
    const TREE: u64 = 8;
    let dir = temp_dir("host_heightless_library");
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("tree.sqlite");
    {
        let mut store = fixtures::open_store(&db_path);
        for leaf in 0..TREE {
            store
                .append_commitment(&[leaf as u8 + 1; 32], true)
                .unwrap();
        }
    }
    let mut store = fixtures::open_store(&db_path);
    let (library, other) = ([0x51; 32], [0x52; 32]);
    for (position, nullifier) in [(3u64, 0x61u8), (5, 0x62), (TREE, 0x63)] {
        store
            .save_note(ID, &held_note(position, [nullifier; 32], false))
            .unwrap();
    }
    let stale = vec![(ID, ([0x61; 32], library, None, None))];
    let host_on = |anchor: [u8; 32], nullifier: u8| {
        vec![HostHeightlessSpend {
            subwallet: ID,
            anchor,
            nullifiers: vec![[nullifier; 32]],
        }]
    };
    let recorded = HashSet::new();
    let decides = |host: &[HostHeightlessSpend], pool_leaves: u64| {
        let mut bounds = heightless_tree_bounds(&store, &stale, &[]);
        feed_host_spends(&store, host, &mut bounds);
        let (tree_bound, anchor_floors) = bounds.unwrap();
        assert_eq!(tree_bound, TREE, "the bound stays the store's");
        let heightless = HeightlessAnchorEvidence {
            tree_bound,
            pool_leaves,
            pool_height: SET_HEIGHT,
            anchor_floors,
        };
        PrunedAnchorEvidence {
            recorded: &recorded,
            height: SET_HEIGHT,
            scan_covered_height: Some(SET_HEIGHT),
            heightless: Some(&heightless),
        }
        .proves_pruned(&library, None)
    };
    let mut elsewhere = host_on(library, 0x63);
    elsewhere[0].subwallet.account_index += 1;
    for pool_leaves in [TREE - 1, TREE] {
        let alone = decides(&[], pool_leaves);
        assert_eq!(alone, pool_leaves >= TREE);
        for host in [&elsewhere, &host_on(library, 0x64)] {
            assert_eq!(
                decides(host, pool_leaves),
                alone,
                "a note the named subwallet does not hold raises no floor"
            );
        }
        for host in [host_on(other, 0x62), host_on(other, 0x63)] {
            assert_eq!(
                decides(&host, pool_leaves),
                alone,
                "another anchor's host spend changes nothing"
            );
        }
        assert_eq!(
            decides(&host_on(library, 0x62), pool_leaves),
            alone,
            "a host floor within the bound changes nothing"
        );
        assert!(
            !decides(&host_on(library, 0x63), pool_leaves),
            "a host floor past the bound holds a shared anchor"
        );
    }
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A host's heightless spend fed to a pass is judged on the pass's own bounds: the store's tree
/// bound, the floors of its notes, and a pool count proved at or below the set before it. Only an
/// anchor and nullifiers fed to that pass are judged, and a floor past the bound holds.
#[tokio::test]
async fn should_judge_a_hosts_heightless_spend_by_the_stores_tree_bound() {
    const TREE: u64 = 8;
    let held_spend = [0x22; 32];
    let past_bound = [0x23; 32];
    let not_fed = [0x24; 32];
    let misnamed_anchor = [0x25; 32];
    let partly_held = [0x26; 32];
    let shares_unheld = [0x27; 32];
    let (spendable, beyond, unfed, spent) = ([0x61; 32], [0x62; 32], [0x63; 32], [0x64; 32]);
    let (spendable_2, spendable_3, unheld) = ([0x65; 32], [0x66; 32], [0x67; 32]);
    for pool_leaves in [TREE - 1, TREE] {
        let mut sdk = empty_pool().await;
        sdk.mock()
            .expect_fetch(NoParamQuery {}, Some(ShieldedNotesCount(pool_leaves)))
            .await
            .unwrap();
        let dir = temp_dir("host_heightless");
        let coordinator = coordinator_on(&dir, sdk, TREE, Arc::new(NoPlatformPersistence)).await;
        for (position, nullifier, is_spent) in [
            (3, spendable, false),
            (TREE, beyond, false),
            (2, unfed, false),
            (1, spent, true),
            (4, spendable_2, false),
            (5, spendable_3, false),
        ] {
            hold_note(&coordinator, ID, position, nullifier, is_spent).await;
        }
        let spend = |subwallet, anchor, nullifiers: &[[u8; 32]]| HostHeightlessSpend {
            subwallet,
            anchor,
            nullifiers: nullifiers.to_vec(),
        };
        coordinator.set_host_heightless_spends(vec![
            spend(ID, held_spend, &[spendable, spent]),
            spend(ID, past_bound, &[beyond]),
            spend(SubwalletId::new(WALLET, 0), misnamed_anchor, &[spendable]),
            spend(ID, partly_held, &[spendable_2, unheld]),
            spend(ID, shares_unheld, &[spendable_3]),
            spend(ID, shares_unheld, &[unheld]),
        ]);
        coordinator.set_pass_evidence_wanted(true);
        let evidence = completed_pass(&coordinator).await;
        let read = coordinator
            .read_held_nullifiers(&[spendable, beyond, unfed, spent, spendable_2, spendable_3])
            .await;
        assert_eq!(read.pass_id(), Some(evidence.heights().0));
        assert_eq!(
            evidence.fed(),
            &BTreeMap::from([
                (held_spend, BTreeSet::from([spendable, spent])),
                (past_bound, BTreeSet::from([beyond])),
            ])
        );
        assert_eq!(
            evidence.rule().heightless,
            Some(&HeightlessAnchorEvidence {
                tree_bound: TREE,
                pool_leaves,
                pool_height: SET_HEIGHT,
                anchor_floors: BTreeMap::from([
                    (held_spend, 4),
                    (past_bound, TREE + 1),
                    (partly_held, 5),
                    (shares_unheld, 6),
                ]),
            })
        );
        let cannot_execute = |anchor: &[u8; 32], nullifiers: &[[u8; 32]]| {
            evidence.proves_heightless_spend_cannot_execute(&read, anchor, nullifiers)
        };
        assert_eq!(
            cannot_execute(&held_spend, &[spendable]),
            pool_leaves >= TREE,
            "proven once the pool reached the bound"
        );
        assert_eq!(read.state(&spendable_2), HeldNullifierState::Unspent);
        assert_eq!(read.state(&spendable_3), HeldNullifierState::Unspent);
        for (anchor, nullifiers, case) in [
            (
                held_spend,
                &[spendable, unfed][..],
                "a nullifier not fed is held",
            ),
            (not_fed, &[spendable], "an anchor not fed is held"),
            (past_bound, &[beyond], "a floor past the bound holds"),
            (
                held_spend,
                &[],
                "a spend without nullifiers is never proven",
            ),
            (
                misnamed_anchor,
                &[spendable],
                "a nullifier fed with a subwallet that does not hold its note is held",
            ),
            (
                partly_held,
                &[spendable_2],
                "a spend with a note the store lacks is not fed, even its held part",
            ),
            (
                shares_unheld,
                &[spendable_3],
                "nor is a held spend sharing its anchor with one the store lacks",
            ),
            (held_spend, &[spendable, spent], "a spent nullifier is held"),
        ] {
            assert!(!cannot_execute(&anchor, nullifiers), "{case}");
        }

        coordinator.set_pass_evidence_wanted(false);
        assert!(
            pass(&coordinator).await.evidence.is_none(),
            "unasked, nothing is fed or read"
        );
        let later = coordinator.read_held_nullifiers(&[spendable]).await;
        assert!(
            later.pass_id().is_some() && later.pass_id() != Some(evidence.heights().0),
            "read under the later pass"
        );
        assert_eq!(later.state(&spendable), HeldNullifierState::Unspent);
        assert!(
            !evidence.proves_heightless_spend_cannot_execute(&later, &held_spend, &[spendable]),
            "a read under a later pass is held"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
