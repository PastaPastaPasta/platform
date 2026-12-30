//! The durable "spent in a block" fact: what `check_core_transaction`
//! captures, how it rides the changeset, and how a truncation drops it.

use super::*;
use crate::changeset::{BlockSpend, PersistenceErrorKind};
use crate::test_support::block_rescan::{new_wallet, wallet_manager_with_events};
use crate::test_support::core_fixtures::{
    foreign_address, outside, pay, spend_of, wallet_with_receive_address,
};
use crate::test_support::RecordingPersister;
use dashcore::ephemerealdata::chain_lock::ChainLock;
use dashcore::ephemerealdata::instant_lock::InstantLock;
use dashcore::{BlockHash, Transaction};
use key_wallet::transaction_checking::{BlockInfo, WalletTransactionChecker};
use key_wallet::wallet::managed_wallet_info::wallet_info_interface::WalletInfoInterface;
use key_wallet::Wallet;
use key_wallet_manager::WalletInterface;

const BLOCK_HASH: [u8; 32] = [7u8; 32];

fn in_block(height: u32) -> TransactionContext {
    TransactionContext::InBlock(BlockInfo::new(
        height,
        BlockHash::from_byte_array(BLOCK_HASH),
        1_700_000_000,
    ))
}

/// A transaction spending `coin` to an address outside the wallet.
fn spending(coin: OutPoint) -> Transaction {
    spend_of(&[coin], vec![pay(1_001, &foreign_address(9))])
}

fn outpoint(byte: u8) -> OutPoint {
    outside(byte)
}

fn spend(byte: u8, height: u32) -> BlockSpend {
    BlockSpend {
        outpoint: outpoint(byte),
        height,
        block_hash: BlockHash::from_byte_array([byte; 32]),
        spender_txid: Txid::from_byte_array([byte ^ 0xFF; 32]),
    }
}

fn captured(info: &PlatformWalletInfo) -> Vec<OutPoint> {
    info.drain_block_spends()
        .into_iter()
        .map(|s| s.outpoint)
        .collect()
}

/// A wallet info with one receive address, and its wallet.
fn wallet_info() -> (PlatformWalletInfo, Wallet, dashcore::Address) {
    let (wallet, core_wallet, address) = wallet_with_receive_address();
    (PlatformWalletInfo::fixture(core_wallet), wallet, address)
}

/// A wallet info and its wallet, with one coin funded in a block.
async fn funded() -> (PlatformWalletInfo, Wallet, OutPoint) {
    let (mut info, mut wallet, address) = wallet_info();
    let funding = spend_of(&[outside(0xF3)], vec![pay(50_000, &address)]);
    let result = info
        .check_core_transaction(&funding, in_block(100), &mut wallet, true, true)
        .await;
    assert!(result.is_relevant);
    info.drain_block_spends();
    let coin = OutPoint {
        txid: funding.txid(),
        vout: 0,
    };
    (info, wallet, coin)
}

#[tokio::test]
async fn a_block_spend_of_a_host_restored_claim_is_captured() {
    let mut wallet = new_wallet();
    let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
    let claimed = outpoint(0x11);
    info.restore_spent_outpoints(&[(claimed, None)]);
    let w = spending(claimed);
    info.check_core_transaction(&w, in_block(120), &mut wallet, true, true)
        .await;
    let spends = info.drain_block_spends();
    assert_eq!(
        spends,
        vec![BlockSpend {
            outpoint: claimed,
            height: 120,
            block_hash: BlockHash::from_byte_array(BLOCK_HASH),
            spender_txid: w.txid(),
        }]
    );
    assert!(info.drain_block_spends().is_empty(), "a drain empties it");
}

#[tokio::test]
async fn a_block_spend_of_a_held_utxo_is_captured() {
    let (mut info, mut wallet, coin) = funded().await;
    info.check_core_transaction(&spending(coin), in_block(101), &mut wallet, true, true)
        .await;
    assert_eq!(captured(&info), vec![coin]);
}

/// An InstantSend-locked record a plain block beats is not swept, so
/// its inputs reach the capture only through the unconfirmed records.
#[tokio::test]
async fn a_block_spend_of_an_unconfirmed_spent_outpoint_is_captured() {
    let (mut info, mut wallet, address) = wallet_info();
    let pending = spend_of(&[outside(0xF7)], vec![pay(50_000, &address)]);
    let input = pending.input[0].previous_output;
    info.check_core_transaction(
        &pending,
        TransactionContext::InstantSend(InstantLock::default()),
        &mut wallet,
        true,
        true,
    )
    .await;
    assert!(info.unconfirmed_record_inputs().contains(&input));
    assert!(
        captured(&info).is_empty(),
        "an InstantSend record is no block spend"
    );
    let result = info
        .check_core_transaction(&spending(input), in_block(101), &mut wallet, true, true)
        .await;
    assert!(
        result.swept_transactions.is_empty(),
        "a plain block does not sweep a locked record"
    );
    assert_eq!(captured(&info), vec![input]);
}

#[tokio::test]
async fn a_record_added_between_checks_of_one_block_is_seen_by_the_next() {
    let (mut info, mut wallet, address) = wallet_info();
    info.check_core_transaction(
        &spending(outpoint(0x40)),
        in_block(101),
        &mut wallet,
        true,
        true,
    )
    .await;
    let pending = spend_of(&[outside(0xF8)], vec![pay(50_000, &address)]);
    let input = pending.input[0].previous_output;
    info.check_core_transaction(
        &pending,
        TransactionContext::InstantSend(InstantLock::default()),
        &mut wallet,
        true,
        true,
    )
    .await;
    let result = info
        .check_core_transaction(&spending(input), in_block(101), &mut wallet, true, true)
        .await;
    assert!(result.swept_transactions.is_empty());
    assert_eq!(captured(&info), vec![input]);
}

#[tokio::test]
async fn a_dry_run_check_captures_nothing() {
    let (mut info, mut wallet, coin) = funded().await;
    let claimed = outpoint(0x12);
    info.restore_spent_outpoints(&[(claimed, None)]);
    for tx in [spending(coin), spending(claimed)] {
        info.check_core_transaction(&tx, in_block(101), &mut wallet, false, false)
            .await;
    }
    assert!(captured(&info).is_empty());
}

#[tokio::test]
async fn a_mempool_spend_captures_nothing() {
    let (mut info, mut wallet, coin) = funded().await;
    let claimed = outpoint(0x13);
    info.restore_spent_outpoints(&[(claimed, None)]);
    for tx in [spending(coin), spending(claimed)] {
        info.check_core_transaction(&tx, TransactionContext::Mempool, &mut wallet, true, true)
            .await;
    }
    assert!(captured(&info).is_empty());
}

#[tokio::test]
async fn an_instant_send_spend_captures_nothing() {
    let (mut info, mut wallet, coin) = funded().await;
    let claimed = outpoint(0x15);
    info.restore_spent_outpoints(&[(claimed, None)]);
    for tx in [spending(coin), spending(claimed)] {
        info.check_core_transaction(
            &tx,
            TransactionContext::InstantSend(InstantLock::default()),
            &mut wallet,
            true,
            true,
        )
        .await;
    }
    assert!(captured(&info).is_empty());
}

#[tokio::test]
async fn a_coinbase_captures_nothing() {
    let mut wallet = new_wallet();
    let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
    info.restore_spent_outpoints(&[(OutPoint::null(), None)]);
    let coinbase = spend_of(&[OutPoint::null()], vec![pay(1_001, &foreign_address(9))]);
    assert!(coinbase.is_coin_base());
    info.check_core_transaction(&coinbase, in_block(101), &mut wallet, true, true)
        .await;
    assert!(captured(&info).is_empty());
}

#[tokio::test]
async fn a_foreign_spend_of_an_unclaimed_coin_captures_nothing() {
    let mut wallet = new_wallet();
    let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
    info.check_core_transaction(
        &spending(outpoint(0x14)),
        in_block(101),
        &mut wallet,
        true,
        true,
    )
    .await;
    assert!(captured(&info).is_empty());
}

/// A claimed coin is spent by a
/// foreign transaction in a block that is born ChainLocked, and the sync
/// checkpoint then prunes the observed entry in the same session. The
/// block spend still reaches the changeset.
#[tokio::test]
async fn a_claimed_coins_block_spend_survives_the_finality_prune() {
    let wallet = new_wallet();
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let claimed = outpoint(0x21);
    let w = spending(claimed);
    let block = dashcore::Block::dummy(150, vec![w.clone()]);
    {
        let mut wm = manager.write().await;
        wm.get_wallet_info_mut(&wallet_id)
            .unwrap()
            .restore_spent_outpoints(&[(claimed, None)]);
        wm.apply_chain_lock(ChainLock::dummy(200));
        wm.process_block_for_wallets(
            &block,
            block.block_hash(),
            150,
            &BTreeSet::from([wallet_id]),
        )
        .await;
        wm.update_wallet_synced_height(&wallet_id, 150);
        let info = wm.get_wallet_info(&wallet_id).unwrap();
        assert!(
            !info
                .core_wallet
                .observed_spent_outpoints()
                .contains_key(&claimed),
            "the finality prune dropped the observed spend"
        );
    }
    let mut batch = BTreeMap::new();
    while let Ok(event) = receiver.try_recv() {
        project_event_into_batch(&manager, &DurableCursors::default(), &event, &mut batch).await;
    }
    let cs = &batch[&wallet_id].core;
    assert_eq!(
        cs.block_spends,
        vec![BlockSpend {
            outpoint: claimed,
            height: 150,
            block_hash: block.block_hash(),
            spender_txid: w.txid(),
        }]
    );
    assert_eq!(cs.synced_height, Some(150));
}

#[tokio::test]
async fn a_truncation_drops_queued_spends_above_the_fork() {
    let wallet = new_wallet();
    let (manager, wallet_id, _receiver) = wallet_manager_with_events(wallet);
    let (low, high) = (outpoint(0x31), outpoint(0x32));
    let mut wm = manager.write().await;
    wm.get_wallet_info_mut(&wallet_id)
        .unwrap()
        .restore_spent_outpoints(&[(low, None), (high, None)]);
    for (coin, height) in [(low, 100), (high, 102)] {
        let block = dashcore::Block::dummy(height, vec![spending(coin)]);
        wm.process_block_for_wallets(
            &block,
            block.block_hash(),
            height,
            &BTreeSet::from([wallet_id]),
        )
        .await;
    }
    wm.truncate_above(101).expect("truncates");
    assert_eq!(captured(wm.get_wallet_info(&wallet_id).unwrap()), vec![low]);
}

/// Three truncations queued before the bridge projects any: each one's
/// round replays what was captured after it and is still on the chain.
#[tokio::test]
async fn each_truncation_replays_the_spends_captured_after_it() {
    let mut wallet = new_wallet();
    let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
    let (a, b, c) = (outpoint(0x51), outpoint(0x52), outpoint(0x53));
    info.restore_spent_outpoints(&[(a, None), (b, None), (c, None)]);
    WalletInfoInterface::truncate_above(&mut info, 100).expect("truncates");
    info.check_core_transaction(&spending(a), in_block(101), &mut wallet, true, true)
        .await;
    WalletInfoInterface::truncate_above(&mut info, 101).expect("truncates");
    info.check_core_transaction(&spending(b), in_block(102), &mut wallet, true, true)
        .await;
    WalletInfoInterface::truncate_above(&mut info, 101).expect("truncates");
    info.check_core_transaction(&spending(c), in_block(101), &mut wallet, true, true)
        .await;

    let replay = |info: &PlatformWalletInfo| -> Vec<OutPoint> {
        info.take_truncation_replay()
            .into_iter()
            .map(|s| s.outpoint)
            .collect()
    };
    assert_eq!(
        replay(&info),
        vec![a, c],
        "b went with the third truncation"
    );
    assert_eq!(replay(&info), vec![c]);
    assert_eq!(replay(&info), vec![c]);
    assert!(replay(&info).is_empty(), "one replay per truncation");
    assert_eq!(captured(&info), vec![a, c]);
}

/// Insert a wallet holding one coin, funded at 100 from `outside(marker)`,
/// and an unconfirmed payment of it recorded in `context`.
async fn insert_paying_wallet(
    wm: &mut WalletManager<PlatformWalletInfo>,
    context: TransactionContext,
    marker: u8,
) -> (WalletId, OutPoint, Transaction) {
    let (wallet, core_wallet, address) = wallet_with_receive_address();
    let wallet_id = wm
        .insert_wallet(wallet, PlatformWalletInfo::fixture(core_wallet))
        .expect("insert");
    let funding = spend_of(&[outside(marker)], vec![pay(50_000, &address)]);
    let coin = OutPoint::new(funding.txid(), 0);
    let payment = spend_of(&[coin], vec![pay(40_000, &foreign_address(8))]);
    let (wallet, info) = wm.get_wallet_mut_and_info_mut(&wallet_id).expect("wallet");
    for (tx, context) in [(&funding, in_block(100)), (&payment, context)] {
        assert!(
            info.check_core_transaction(tx, context, wallet, true, true)
                .await
                .is_relevant
        );
    }
    info.drain_block_spends();
    (wallet_id, coin, payment)
}

/// The txids each `TransactionsSwept` removed, with their wallet.
fn swept(events: &mut mpsc::UnboundedReceiver<WalletEvent>) -> Vec<(WalletId, Vec<Txid>)> {
    let mut swept = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let WalletEvent::TransactionsSwept {
            wallet_id, txids, ..
        } = event
        {
            swept.push((wallet_id, txids));
        }
    }
    swept
}

fn spent_in(coin: OutPoint, block: &dashcore::Block, height: u32) -> BlockSpend {
    BlockSpend {
        outpoint: coin,
        height,
        block_hash: block.block_hash(),
        spender_txid: block.txdata[0].txid(),
    }
}

/// Two wallets whose blocks beat a payment of the other: each captures its own coin, with its own
/// winner and block, and nothing of the other's.
#[tokio::test]
async fn a_winner_that_sweeps_a_payment_captures_the_coin_for_its_wallet_only() {
    let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
    let mut events = wm.take_persistence_receiver().expect("receiver");
    let (a, coin_a, payment_a) =
        insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF4).await;
    let (b, coin_b, payment_b) =
        insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF5).await;
    let block_a = dashcore::Block::dummy(150, vec![spending(coin_a)]);
    let block_b = dashcore::Block::dummy(151, vec![spending(coin_b)]);
    for (block, height) in [(&block_a, 150), (&block_b, 151)] {
        wm.process_block_for_wallets(block, block.block_hash(), height, &BTreeSet::from([a, b]))
            .await;
    }

    assert_eq!(
        swept(&mut events),
        vec![(a, vec![payment_a.txid()]), (b, vec![payment_b.txid()])]
    );
    for (wallet_id, spend) in [
        (a, spent_in(coin_a, &block_a, 150)),
        (b, spent_in(coin_b, &block_b, 151)),
    ] {
        assert_eq!(
            wm.get_wallet_info(&wallet_id).unwrap().drain_block_spends(),
            vec![spend]
        );
    }
}

/// A plain block's winner does not beat an InstantSend-locked payment, and a ChainLock above the
/// block does. The coin's block spend is in the winner's block, not the ChainLock's.
#[tokio::test]
async fn a_chain_lock_over_the_winner_keeps_the_coins_spend_in_the_winners_own_block() {
    let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
    let mut events = wm.take_persistence_receiver().expect("receiver");
    let locked = TransactionContext::InstantSend(InstantLock::default());
    let (held, coin, _) = insert_paying_wallet(&mut wm, locked, 0xF3).await;
    let block = dashcore::Block::dummy(150, vec![spending(coin)]);
    wm.process_block_for_wallets(&block, block.block_hash(), 150, &BTreeSet::from([held]))
        .await;
    assert!(swept(&mut events).is_empty());
    wm.apply_chain_lock(ChainLock {
        block_hash: BlockHash::from_byte_array([0xCC; 32]),
        ..ChainLock::dummy(160)
    });

    assert_eq!(
        wm.get_wallet_info(&held).unwrap().drain_block_spends(),
        vec![spent_in(coin, &block, 150)]
    );
}

#[tokio::test]
async fn a_winner_captures_no_output_of_a_transaction_it_removes() {
    let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
    let (held, coin, payment) =
        insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF3).await;
    let dead = OutPoint::new(payment.txid(), 0);
    let winner = spend_of(&[coin, dead], vec![pay(1_001, &foreign_address(9))]);
    let (wallet, info) = wm.get_wallet_mut_and_info_mut(&held).unwrap();

    let result = info
        .check_core_transaction(&winner, in_block(150), wallet, true, true)
        .await;

    assert_eq!(result.swept_transactions, vec![payment.txid()]);
    assert_eq!(captured(info), vec![coin]);
}

/// A sweep by a winner that no block holds yet captures nothing, and does not release the coin the
/// winner takes either.
#[tokio::test]
async fn an_instant_send_winner_captures_nothing_and_keeps_the_coin_spent() {
    let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
    let (held, coin, payment) =
        insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF3).await;
    let (wallet, info) = wm.get_wallet_mut_and_info_mut(&held).unwrap();

    let locked = TransactionContext::InstantSend(InstantLock::default());
    let result = info
        .check_core_transaction(&spending(coin), locked, wallet, true, true)
        .await;

    assert_eq!(result.swept_transactions, vec![payment.txid()]);
    assert!(!result.released_outpoints.contains(&coin));
    assert!(captured(info).is_empty());
    assert!(!info
        .get_spendable_utxos()
        .iter()
        .any(|utxo| utxo.outpoint == coin));
}

/// A round carrying a block spend that the store rejects faults the wallet like any rejected
/// round. A fresh wallet that restores the same claim captures the spend again when the block is
/// replayed.
#[tokio::test]
async fn a_rejected_block_spend_round_faults_the_wallet_and_replay_recaptures() {
    let claimed = outpoint(0x5A);
    let block = dashcore::Block::dummy(150, vec![spending(claimed)]);
    let wallet = new_wallet();
    let (manager, wallet_id, receiver) = wallet_manager_with_events(wallet.clone());
    {
        let mut wm = manager.write().await;
        wm.get_wallet_info_mut(&wallet_id)
            .unwrap()
            .restore_spent_outpoints(&[(claimed, None)]);
        wm.process_block_for_wallets(
            &block,
            block.block_hash(),
            150,
            &BTreeSet::from([wallet_id]),
        )
        .await;
        wm.update_wallet_synced_height(&wallet_id, 150);
    }
    let persister =
        Arc::new(RecordingPersister::new().attesting(PersistenceCapabilities::CORE_BLOCK_SPENDS));
    persister.fail_next_store(PersistenceErrorKind::Fatal);
    let sync_fault = Arc::new(AtomicBool::new(false));
    let cancel = CancellationToken::new();
    cancel.cancel();
    spawn_wallet_event_adapter(
        Arc::clone(&manager),
        Arc::downgrade(&persister),
        receiver,
        Arc::clone(&sync_fault),
        cancel,
    )
    .await
    .unwrap();

    let offered = persister.stored_changesets();
    let core = offered[0].core.as_ref().expect("a core round");
    assert_eq!(core.block_spends, vec![spent_in(claimed, &block, 150)]);
    assert_eq!(core.synced_height, Some(150));
    assert!(persister.committed(&wallet_id).is_empty());
    assert!(sync_fault.load(Ordering::Relaxed), "the wallet is faulted");

    let (replayed, replay_id, _receiver) = wallet_manager_with_events(wallet);
    let mut wm = replayed.write().await;
    wm.get_wallet_info_mut(&replay_id)
        .unwrap()
        .restore_spent_outpoints(&[(claimed, None)]);
    wm.process_block_for_wallets(
        &block,
        block.block_hash(),
        150,
        &BTreeSet::from([replay_id]),
    )
    .await;
    assert_eq!(
        captured(wm.get_wallet_info(&replay_id).unwrap()),
        vec![claimed]
    );
}

#[test]
fn a_host_without_core_block_spends_gets_the_round_without_only_its_block_spends() {
    let wallet_id = [0x2Bu8; 32];
    let bare = CoreChangeSet {
        synced_height: Some(500),
        last_processed_height: Some(501),
        last_applied_chain_lock: Some(ChainLock::dummy(400)),
        sweeps: vec![SweepBatch {
            txids: vec![Txid::from_byte_array([1; 32])],
            superseded_by: Txid::from_byte_array([2; 32]),
            winner_mined_height: Some(450),
            released_outpoints: Vec::new(),
        }],
        ..CoreChangeSet::default()
    };
    let round = CoreChangeSet {
        block_spends: vec![spend(3, 450)],
        block_spends_truncated_above: Some(449),
        ..bare.clone()
    };
    let sweeps = PersistenceCapabilities::CORE_SWEEP_REMOVAL;
    for (capabilities, expected) in [
        (sweeps, &bare),
        (
            sweeps.union(PersistenceCapabilities::CORE_BLOCK_SPENDS),
            &round,
        ),
    ] {
        let persister = RecordingPersister::new().attesting(capabilities);
        let batch = WalletBatch {
            core: round.clone(),
            ..WalletBatch::default()
        };
        let diag = commit_batch(
            &persister,
            BTreeMap::from([(wallet_id, batch)]),
            1,
            &mut AdapterFaultState::default(),
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            &mut Vec::new(),
        );
        assert_eq!(diag.persisted, Some(500), "the watermark is not held back");
        let stored = persister.stored_changesets();
        let stored = stored[0].core.as_ref().expect("a core round");
        assert_eq!(format!("{stored:?}"), format!("{expected:?}"));
    }
}

#[test]
fn merge_appends_block_spends_and_counts_them_as_content() {
    let mut older = CoreChangeSet {
        block_spends: vec![spend(1, 10)],
        ..CoreChangeSet::default()
    };
    let newer = CoreChangeSet {
        block_spends: vec![spend(2, 11), spend(1, 12)],
        ..CoreChangeSet::default()
    };
    assert!(!Merge::is_empty(&newer));
    assert!(!newer.is_empty_no_records());
    older.merge(newer);
    assert_eq!(
        older.block_spends,
        vec![spend(1, 10), spend(2, 11), spend(1, 12)]
    );
    assert_eq!(older.block_spends_truncated_above, None);
}

#[test]
fn merge_rows_then_a_truncation_drops_the_rows_above_it() {
    let mut older = CoreChangeSet {
        block_spends: vec![spend(1, 100), spend(2, 101), spend(3, 102)],
        ..CoreChangeSet::default()
    };
    older.merge(CoreChangeSet {
        block_spends_truncated_above: Some(100),
        ..CoreChangeSet::default()
    });
    assert_eq!(older.block_spends, vec![spend(1, 100)]);
    assert_eq!(older.block_spends_truncated_above, Some(100));
}

#[test]
fn merge_a_truncation_then_rows_keeps_the_rows() {
    let mut older = CoreChangeSet {
        block_spends_truncated_above: Some(100),
        ..CoreChangeSet::default()
    };
    assert!(!Merge::is_empty(&older));
    older.merge(CoreChangeSet {
        block_spends: vec![spend(4, 101)],
        ..CoreChangeSet::default()
    });
    older.merge(CoreChangeSet {
        block_spends_truncated_above: Some(105),
        block_spends: vec![spend(5, 106)],
        ..CoreChangeSet::default()
    });
    assert_eq!(older.block_spends, vec![spend(4, 101), spend(5, 106)]);
    assert_eq!(older.block_spends_truncated_above, Some(100));
}

/// The manager sweeps a wallet's payment also in a block fetched only for another wallet, and when
/// a ChainLock settles a conflict.
mod fetched_for_another_wallet {
    use key_wallet::test_utils::sign_owned_inputs;

    use super::*;

    /// Insert a wallet holding one coin, funded at 100 from `outside(marker)`,
    /// and an unconfirmed payment of it recorded in `context`.
    async fn insert_paying_wallet(
        wm: &mut WalletManager<PlatformWalletInfo>,
        context: TransactionContext,
        marker: u8,
    ) -> (WalletId, OutPoint, Transaction) {
        let (wallet, core_wallet, address) = wallet_with_receive_address();
        let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
        info.core_wallet = core_wallet;
        let wallet_id = wm.insert_wallet(wallet, info).expect("insert");
        let funding = spend_of(&[outside(marker)], vec![pay(50_000, &address)]);
        let coin = OutPoint {
            txid: funding.txid(),
            vout: 0,
        };
        let (wallet, info) = wm.get_wallet_mut_and_info_mut(&wallet_id).expect("wallet");
        let payment = sign_owned_inputs(
            wallet,
            &info.core_wallet,
            spend_of(&[coin], vec![pay(40_000, &foreign_address(8))]),
            &[&funding],
        )
        .await;
        for (tx, context) in [(&funding, in_block(100)), (&payment, context)] {
            assert!(
                info.check_core_transaction(tx, context, wallet, true, true)
                    .await
                    .is_relevant
            );
        }
        info.drain_block_spends();
        (wallet_id, coin, payment)
    }

    /// A manager holding a paying wallet (see [`insert_paying_wallet`]) and
    /// an empty one the blocks are fetched for, and its persistence channel.
    async fn paying_wallet_beside_a_fetched_one(
        context: TransactionContext,
    ) -> (
        WalletManager<PlatformWalletInfo>,
        WalletId,
        WalletId,
        OutPoint,
        Transaction,
        tokio::sync::mpsc::UnboundedReceiver<WalletEvent>,
    ) {
        let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
        let events = wm.take_persistence_receiver().expect("receiver");
        let (held, coin, payment) = insert_paying_wallet(&mut wm, context, 0xF3).await;
        let other = new_wallet();
        let other_info = PlatformWalletInfo::from_wallet(&other, 0);
        let fetched = wm.insert_wallet(other, other_info).expect("insert");
        (wm, held, fetched, coin, payment, events)
    }

    /// The txids each `TransactionsSwept` of `wallet_id` removed.
    fn swept_of(
        events: &mut tokio::sync::mpsc::UnboundedReceiver<WalletEvent>,
        wallet_id: &WalletId,
    ) -> Vec<Vec<Txid>> {
        let mut swept = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let WalletEvent::TransactionsSwept {
                wallet_id: id,
                txids,
                ..
            } = event
            {
                if id == *wallet_id {
                    swept.push(txids);
                }
            }
        }
        swept
    }

    /// A ChainLocked block fetched only for another wallet: the manager
    /// sweeps this wallet's payment through the forwarded sweep, and the coin
    /// the winner took is captured with the winner's block and txid.
    #[tokio::test]
    async fn a_chain_locked_winner_in_a_block_not_fetched_for_the_wallet_captures_its_coin() {
        let (mut wm, held, fetched, coin, payment, mut events) =
            paying_wallet_beside_a_fetched_one(TransactionContext::Mempool).await;
        wm.apply_chain_lock(ChainLock::dummy(200));
        let winner = spending(coin);
        let block = dashcore::Block::dummy(150, vec![winner.clone()]);
        wm.process_block_for_wallets(&block, block.block_hash(), 150, &BTreeSet::from([fetched]))
            .await;

        assert_eq!(swept_of(&mut events, &held), vec![vec![payment.txid()]]);
        assert_eq!(
            wm.get_wallet_info(&held).unwrap().drain_block_spends(),
            vec![BlockSpend {
                outpoint: coin,
                height: 150,
                block_hash: block.block_hash(),
                spender_txid: winner.txid(),
            }]
        );
        assert_ne!(winner.txid(), payment.txid());
        assert!(captured(wm.get_wallet_info(&fetched).unwrap()).is_empty());
    }

    /// The ChainLock path: a plain block's winner cannot beat an
    /// InstantSend-locked payment, so the payment is swept only when a
    /// ChainLock covers the winner's block. The coin's block spend is in the
    /// winner's block, not the ChainLock's.
    #[tokio::test]
    async fn a_chain_lock_sweep_captures_the_coin_in_the_winners_own_block() {
        let (mut wm, held, fetched, coin, payment, mut events) =
            paying_wallet_beside_a_fetched_one(TransactionContext::InstantSend(
                InstantLock::default(),
            ))
            .await;
        let winner = spending(coin);
        let block = dashcore::Block::dummy(150, vec![winner.clone()]);
        wm.process_block_for_wallets(&block, block.block_hash(), 150, &BTreeSet::from([fetched]))
            .await;
        assert!(swept_of(&mut events, &held).is_empty());
        wm.get_wallet_info(&held).unwrap().drain_block_spends();

        let chain_lock = ChainLock {
            block_hash: BlockHash::from_byte_array([0xCC; 32]),
            ..ChainLock::dummy(160)
        };
        wm.apply_chain_lock(chain_lock);

        assert_eq!(swept_of(&mut events, &held), vec![vec![payment.txid()]]);
        assert_eq!(
            wm.get_wallet_info(&held).unwrap().drain_block_spends(),
            vec![BlockSpend {
                outpoint: coin,
                height: 150,
                block_hash: block.block_hash(),
                spender_txid: winner.txid(),
            }]
        );
    }

    /// An input of the winner funded by a transaction the same sweep removes
    /// is nobody's coin: it gets no block spend.
    #[tokio::test]
    async fn the_forwarded_sweep_captures_no_output_of_a_transaction_it_removes() {
        let (mut wm, held, _, coin, payment, _events) =
            paying_wallet_beside_a_fetched_one(TransactionContext::Mempool).await;
        let dead = OutPoint {
            txid: payment.txid(),
            vout: 0,
        };
        let winner = spend_of(&[coin, dead], vec![pay(1_001, &foreign_address(9))]);
        let block = BlockInfo::new(150, BlockHash::from_byte_array(BLOCK_HASH), 1_700_000_000);
        let info = wm.get_wallet_info_mut(&held).unwrap();

        let sweep =
            info.sweep_conflicts_only(&winner, &TransactionContext::InChainLockedBlock(block));

        assert_eq!(sweep.txids, vec![payment.txid()]);
        assert_eq!(
            info.drain_block_spends(),
            vec![BlockSpend {
                outpoint: coin,
                height: 150,
                block_hash: BlockHash::from_byte_array(BLOCK_HASH),
                spender_txid: winner.txid(),
            }]
        );
    }

    /// A sweep whose context names no block writes no block spend, and does
    /// not release the coin the winner takes either.
    #[tokio::test]
    async fn the_forwarded_sweep_without_a_block_captures_nothing_and_keeps_the_coin_spent() {
        let (mut wm, held, _, coin, payment, _events) =
            paying_wallet_beside_a_fetched_one(TransactionContext::Mempool).await;
        let info = wm.get_wallet_info_mut(&held).unwrap();

        let sweep = info.sweep_conflicts_only(
            &spending(coin),
            &TransactionContext::InstantSend(InstantLock::default()),
        );

        assert_eq!(sweep.txids, vec![payment.txid()]);
        assert!(!sweep.released_outpoints.contains(&coin));
        assert!(info.drain_block_spends().is_empty());
        assert!(!info
            .get_spendable_utxos()
            .iter()
            .any(|utxo| utxo.outpoint == coin));
    }

    /// Two wallets, each swept through the forwarded call by a block fetched
    /// only for the other: each captures its own coin, with its own winner
    /// and block.
    #[tokio::test]
    async fn each_wallet_captures_the_coin_a_block_fetched_for_the_other_took() {
        let mut wm = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
        let mut events = wm.take_persistence_receiver().expect("receiver");
        let (a, coin_a, payment_a) =
            insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF4).await;
        let (b, coin_b, payment_b) =
            insert_paying_wallet(&mut wm, TransactionContext::Mempool, 0xF5).await;
        let (winner_a, winner_b) = (spending(coin_a), spending(coin_b));
        let block_a = dashcore::Block::dummy(150, vec![winner_a.clone()]);
        let block_b = dashcore::Block::dummy(151, vec![winner_b.clone()]);
        wm.process_block_for_wallets(&block_a, block_a.block_hash(), 150, &BTreeSet::from([b]))
            .await;
        wm.process_block_for_wallets(&block_b, block_b.block_hash(), 151, &BTreeSet::from([a]))
            .await;

        let mut seen = Vec::new();
        while let Ok(event) = events.try_recv() {
            if let WalletEvent::TransactionsSwept {
                wallet_id, txids, ..
            } = event
            {
                seen.push((wallet_id, txids));
            }
        }
        assert_eq!(
            seen,
            vec![(a, vec![payment_a.txid()]), (b, vec![payment_b.txid()])]
        );
        for (wallet_id, coin, winner, block, height) in [
            (a, coin_a, &winner_a, &block_a, 150),
            (b, coin_b, &winner_b, &block_b, 151),
        ] {
            assert_eq!(
                wm.get_wallet_info(&wallet_id).unwrap().drain_block_spends(),
                vec![BlockSpend {
                    outpoint: coin,
                    height,
                    block_hash: block.block_hash(),
                    spender_txid: winner.txid(),
                }]
            );
        }
    }
}
