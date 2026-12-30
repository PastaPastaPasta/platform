//! A block is processed again for addresses a later block derives
//! (dash-spv's filter rescan), and a transaction can confirm after its
//! pools grew. Every coin those passes credit reaches the changesets, and
//! a coin spent before its block is replayed does not come back unspent.

use std::collections::HashSet;

use super::*;
use crate::test_support::block_rescan::{
    external_addresses, external_gap_limit, new_wallet, process_block_once,
    process_block_with_rescans, transaction_paying, wallet_manager_with_events,
};
use crate::test_support::prelude::*;
use dashcore::Transaction;
use key_wallet::{Utxo, Wallet};
use key_wallet_manager::{WalletId, WalletInterface};

const VALUE: u64 = 10_000_000;
/// Coins past the account's external gap limit.
const PAST_GAP: u32 = 25;

fn coinjoin_account_0() -> AccountType {
    AccountType::CoinJoin {
        index: ChildIndex::ZERO,
    }
}

/// Projects and folds every event the manager queued since the last
/// drain, as the adapter does for one drain.
async fn drain(
    manager: &Arc<RwLock<WalletManager<PlatformWalletInfo>>>,
    receiver: &mut mpsc::UnboundedReceiver<WalletEvent>,
) -> CoreChangeSet {
    let mut cs = CoreChangeSet::default();
    while let Ok(event) = receiver.try_recv() {
        cs.merge(build_core_changeset(manager, &event).await);
    }
    cs
}

/// Every coin the changeset sends as unspent.
fn sent(cs: &CoreChangeSet) -> impl Iterator<Item = &Utxo> {
    cs.new_utxos.iter()
}

fn credited_vouts(cs: &CoreChangeSet, txid: dashcore::Txid) -> BTreeSet<u32> {
    sent(cs)
        .filter(|u| u.outpoint.txid == txid)
        .map(|u| u.outpoint.vout)
        .collect()
}

/// A transaction paying `account`'s external index 0 and a far index
/// past the gap (vout 1), and one paying a near index that extends the
/// pool over the far one.
fn far_and_extending_transactions(
    wallet: &Wallet,
    account: AccountType,
    height: u32,
) -> (Transaction, Transaction) {
    let gap = external_gap_limit(wallet, account);
    let (near, far) = (2 * gap / 3, gap + gap / 3);
    let addresses = external_addresses(wallet, account, far + 1);
    let paying_far = transaction_paying(
        &[addresses[0].clone(), addresses[far as usize].clone()],
        VALUE,
        height,
    );
    let extending = transaction_paying(&[addresses[near as usize].clone()], VALUE, height + 1);
    (paying_far, extending)
}

/// A block at `height` holding both transactions of
/// [`far_and_extending_transactions`]. key-wallet checks the block again
/// once the second derives the far address, so one call of
/// `process_block_for_wallets` credits the far output.
fn far_output_block(
    wallet: &Wallet,
    account: AccountType,
    height: u32,
) -> (dashcore::Block, Transaction) {
    let (paying_far, extending) = far_and_extending_transactions(wallet, account, height);
    (
        dashcore::Block::dummy(height, vec![paying_far.clone(), extending]),
        paying_far,
    )
}

/// Block `height` holds the transaction paying index 0 and the far
/// index; block `height + 1` holds the one extending the pool. The
/// funding block's own pass credits only vout 0. The far output is
/// credited when dash-spv re-scans the funding block for the addresses
/// the later block derived, on the record the wallet already holds, so
/// that pass reports the record as updated, never inserted.
fn far_output_blocks(
    wallet: &Wallet,
    account: AccountType,
    height: u32,
) -> (dashcore::Block, dashcore::Block, Transaction) {
    let (paying_far, extending) = far_and_extending_transactions(wallet, account, height);
    (
        dashcore::Block::dummy(height, vec![paying_far.clone()]),
        dashcore::Block::dummy(height + 1, vec![extending]),
        paying_far,
    )
}

/// Whether `account` of the wallet holds `outpoint` as a coin.
async fn holds(
    manager: &Arc<RwLock<WalletManager<PlatformWalletInfo>>>,
    wallet_id: WalletId,
    account: AccountType,
    outpoint: OutPoint,
) -> bool {
    manager
        .read()
        .await
        .get_wallet_info(&wallet_id)
        .expect("wallet")
        .core_wallet
        .accounts
        .funds_account(&account)
        .expect("account")
        .utxos
        .contains_key(&outpoint)
}

async fn one_transaction_past_the_gap_credits_every_coin(account: AccountType) {
    let wallet = new_wallet();
    let count = external_gap_limit(&wallet, account) + PAST_GAP;
    let addresses = external_addresses(&wallet, account, count);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let block = dashcore::Block::dummy(100, vec![transaction_paying(&addresses, VALUE, 100)]);

    let passes = process_block_with_rescans(&manager, wallet_id, &block, 100).await;
    assert!(
        passes > 1,
        "the block is re-scanned for the addresses it derives"
    );
    let held = manager
        .read()
        .await
        .get_wallet_info(&wallet_id)
        .expect("wallet")
        .core_wallet
        .accounts
        .funds_account(&account)
        .expect("account")
        .utxos
        .len();
    assert_eq!(held, count as usize, "the wallet credits every coin");

    let cs = drain(&manager, &mut receiver).await;
    assert_eq!(
        credited_vouts(&cs, block.txdata[0].txid()),
        (0..count).collect::<BTreeSet<_>>(),
        "the changesets carry every coin the passes credited"
    );
    assert!(cs.utxo_credit_verdicts.is_empty());
}

#[tokio::test]
async fn coinjoin_coins_past_the_gap_in_one_transaction_all_reach_the_changesets() {
    one_transaction_past_the_gap_credits_every_coin(coinjoin_account_0()).await;
}

#[tokio::test]
async fn bip44_coins_past_the_gap_in_one_transaction_all_reach_the_changesets() {
    one_transaction_past_the_gap_credits_every_coin(fixtures::BIP44).await;
}

/// A coin only a re-scan pass of its block credits is spent in a later
/// block before the bridge projects any of their events (one drain, as a
/// catch-up produces). The changesets carry the other coin as unspent
/// and the spent one only as spent, and the re-scanned record, which now
/// owns the spent output, carries its `ObservedSpent` verdict.
#[tokio::test]
async fn a_coin_spent_before_the_bridge_sees_its_block_is_not_credited() {
    let account = coinjoin_account_0();
    let wallet = new_wallet();
    let (funding, extending, paying_far) = far_output_blocks(&wallet, account, 100);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let funding_txid = paying_far.txid();
    let spent = OutPoint {
        txid: funding_txid,
        vout: 1,
    };
    let spend = Transaction {
        version: 2,
        lock_time: 0,
        input: vec![dashcore::TxIn {
            previous_output: spent,
            script_sig: dashcore::ScriptBuf::new(),
            sequence: u32::MAX,
            witness: dashcore::Witness::new(),
        }],
        output: vec![TxOut {
            value: VALUE - 1_000,
            script_pubkey: dashcore::Address::dummy(key_wallet::Network::Testnet, 7)
                .script_pubkey(),
        }],
        special_transaction_payload: None,
    };

    process_block_once(&manager, wallet_id, &funding, 100).await;
    assert!(
        !holds(&manager, wallet_id, account, spent).await,
        "the funding block's own pass does not reach the far output"
    );
    process_block_with_rescans(&manager, wallet_id, &extending, 101).await;
    process_block_once(&manager, wallet_id, &funding, 100).await;
    assert!(
        holds(&manager, wallet_id, account, spent).await,
        "the re-scan of the funding block credits the far output"
    );
    let spending = dashcore::Block::dummy(102, vec![spend]);
    process_block_with_rescans(&manager, wallet_id, &spending, 102).await;
    let cs = drain(&manager, &mut receiver).await;

    assert_eq!(credited_vouts(&cs, funding_txid), BTreeSet::from([0]));
    assert!(
        !sent(&cs).any(|u| u.outpoint == spent),
        "the spent coin is not sent as unspent"
    );
    assert!(cs.spent_utxos.iter().any(|u| u.outpoint == spent));
    assert!(
        cs.account_records.iter().any(|r| {
            r.txid == funding_txid && r.output_details.iter().any(|d| d.index == spent.vout)
        }),
        "the re-scanned record owns the far output"
    );
    assert_eq!(
        cs.utxo_credit_verdicts.get(&spent),
        Some(&UtxoCreditVerdict::ObservedSpent { height: 102 }),
        "the record owning the spent output carries its spend"
    );
}

/// BIP44 receive addresses the second transaction of a block pays.
const BIP44_PAID: u32 = 5;

/// One pass of `block`, without the re-scans its derivations ask for.
/// A transaction seen in the mempool credits the outputs its pools
/// reach; the block that confirms it also grows them over its far
/// output, and credits that one on a record the wallet already holds.
/// Every output reaches the block's changesets as a confirmed coin.
#[tokio::test]
async fn a_mempool_transaction_confirmed_after_its_pools_grew_credits_every_coin() {
    let account = coinjoin_account_0();
    let wallet = new_wallet();
    let (block, paying_far) = far_output_block(&wallet, account, 100);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let txid = paying_far.txid();

    manager
        .write()
        .await
        .process_mempool_transaction(&paying_far, None)
        .await;
    let seen = drain(&manager, &mut receiver).await;
    assert_eq!(
        credited_vouts(&seen, txid),
        BTreeSet::from([0]),
        "the mempool sighting credits the output the pool reached"
    );

    process_block_with_rescans(&manager, wallet_id, &block, 100).await;
    let confirmed = drain(&manager, &mut receiver).await;
    let confirmed_vouts: BTreeSet<u32> = sent(&confirmed)
        .filter(|u| u.outpoint.txid == txid && u.is_confirmed && u.height == 100)
        .map(|u| u.outpoint.vout)
        .collect();
    assert_eq!(
        confirmed_vouts,
        BTreeSet::from([0, 1]),
        "the block's changesets carry every coin as confirmed"
    );
    assert!(confirmed.utxo_credit_verdicts.is_empty());
}

/// One block pays two funds accounts: CoinJoin with an output only a
/// re-scan pass of the block reaches, BIP44 within its gap. The re-scan
/// pass re-sends the BIP44 coins held at the same height exactly as first
/// sent, and every coin of both reaches the changesets.
#[tokio::test]
async fn coins_of_a_second_account_at_the_same_height_are_resent_unchanged() {
    let wallet = new_wallet();
    let (coinjoin_block, extending, paying_far) =
        far_output_blocks(&wallet, coinjoin_account_0(), 100);
    let bip44_addresses = external_addresses(&wallet, fixtures::BIP44, BIP44_PAID);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let within_gap = transaction_paying(&bip44_addresses, VALUE, 2);
    let mut txdata = coinjoin_block.txdata;
    txdata.push(within_gap.clone());
    let block = dashcore::Block::dummy(100, txdata);
    let far = OutPoint {
        txid: paying_far.txid(),
        vout: 1,
    };

    process_block_once(&manager, wallet_id, &block, 100).await;
    assert!(
        !holds(&manager, wallet_id, coinjoin_account_0(), far).await,
        "the block's own pass does not reach the far output"
    );
    process_block_with_rescans(&manager, wallet_id, &extending, 101).await;
    process_block_once(&manager, wallet_id, &block, 100).await;
    let cs = drain(&manager, &mut receiver).await;

    assert_eq!(
        credited_vouts(&cs, paying_far.txid()),
        BTreeSet::from([0, 1])
    );
    assert_eq!(
        credited_vouts(&cs, within_gap.txid()),
        (0..BIP44_PAID).collect::<BTreeSet<_>>()
    );
    let sends: Vec<&Utxo> = sent(&cs)
        .filter(|u| u.outpoint.txid == within_gap.txid())
        .collect();
    let first: BTreeMap<OutPoint, &Utxo> = sends.iter().rev().map(|u| (u.outpoint, *u)).collect();
    for sent in &sends {
        let original = first[&sent.outpoint];
        assert_eq!(
            (&sent.txout, sent.height, sent.is_confirmed),
            (&original.txout, original.height, original.is_confirmed),
            "a re-sent coin matches its first send"
        );
    }
    assert!(cs.utxo_credit_verdicts.is_empty());
}

/// Block 101 spends one coin of block 100 and derives the address of
/// another, and the bridge projects each block's events as they arrive.
/// The re-scan pass of block 100 that follows sends the coins of block
/// 100 the wallet still holds, never the spent one, and no coin of
/// another block.
#[tokio::test]
async fn a_rescan_pass_after_a_later_spend_does_not_resend_the_spent_coin() {
    let account = coinjoin_account_0();
    let wallet = new_wallet();
    let (funding, extending, paying_far) = far_output_blocks(&wallet, account, 100);
    let change = external_addresses(&wallet, fixtures::BIP44, 1).remove(0);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let funding_txid = paying_far.txid();
    let spent = OutPoint {
        txid: funding_txid,
        vout: 0,
    };
    let spend = Transaction {
        version: 2,
        lock_time: 0,
        input: vec![dashcore::TxIn {
            previous_output: spent,
            script_sig: dashcore::ScriptBuf::new(),
            sequence: u32::MAX,
            witness: dashcore::Witness::new(),
        }],
        output: vec![
            TxOut {
                value: VALUE / 2,
                script_pubkey: dashcore::Address::dummy(key_wallet::Network::Testnet, 7)
                    .script_pubkey(),
            },
            TxOut {
                value: VALUE / 2 - 1_000,
                script_pubkey: change.script_pubkey(),
            },
        ],
        special_transaction_payload: None,
    };

    process_block_once(&manager, wallet_id, &funding, 100).await;
    let first = drain(&manager, &mut receiver).await;
    assert_eq!(
        credited_vouts(&first, funding_txid),
        BTreeSet::from([0]),
        "the first pass credits the output the pool reached"
    );

    let spending = dashcore::Block::dummy(101, vec![spend, extending.txdata[0].clone()]);
    process_block_with_rescans(&manager, wallet_id, &spending, 101).await;
    let spent_drain = drain(&manager, &mut receiver).await;
    assert!(spent_drain.spent_utxos.iter().any(|u| u.outpoint == spent));

    process_block_once(&manager, wallet_id, &funding, 100).await;
    let rescanned = drain(&manager, &mut receiver).await;
    assert_eq!(
        credited_vouts(&rescanned, funding_txid),
        BTreeSet::from([1])
    );
    assert!(
        !sent(&rescanned).any(|u| u.outpoint == spent),
        "the spent coin is not re-sent as unspent"
    );
    let block_100: HashSet<dashcore::Txid> = funding.txdata.iter().map(|t| t.txid()).collect();
    assert!(
        sent(&rescanned).all(|u| block_100.contains(&u.outpoint.txid)),
        "a pass of block 100 sends no coin of another block"
    );
}

/// The funding block is under a ChainLock before dash-spv re-scans it,
/// so the re-scan credits the far output of a finalized transaction.
/// The far coin reaches the changesets as a confirmed coin of the
/// funding block, and nothing is sent as spent.
#[tokio::test]
async fn a_rescan_of_a_chain_locked_block_credits_the_far_coin() {
    use dashcore::bls_sig_utils::BLSSignature;
    use dashcore::ephemerealdata::chain_lock::ChainLock;

    let account = coinjoin_account_0();
    let wallet = new_wallet();
    let (funding, extending, paying_far) = far_output_blocks(&wallet, account, 100);
    let (manager, wallet_id, mut receiver) = wallet_manager_with_events(wallet);
    let txid = paying_far.txid();
    let far = OutPoint { txid, vout: 1 };

    process_block_once(&manager, wallet_id, &funding, 100).await;
    process_block_with_rescans(&manager, wallet_id, &extending, 101).await;
    manager.write().await.apply_chain_lock(ChainLock {
        block_height: 101,
        block_hash: dashcore::BlockHash::all_zeros(),
        signature: BLSSignature::from([0u8; 96]),
    });
    let locked = drain(&manager, &mut receiver).await;
    assert_eq!(credited_vouts(&locked, txid), BTreeSet::from([0]));

    process_block_once(&manager, wallet_id, &funding, 100).await;
    assert!(
        holds(&manager, wallet_id, account, far).await,
        "the re-scan credits the far output of the finalized transaction"
    );
    let rescanned = drain(&manager, &mut receiver).await;
    let far_sends: Vec<&Utxo> = sent(&rescanned).filter(|u| u.outpoint == far).collect();
    assert!(!far_sends.is_empty(), "the far coin reaches the changesets");
    assert!(
        far_sends.iter().all(|u| u.is_confirmed && u.height == 100),
        "as a confirmed coin of the funding block"
    );
    assert!(rescanned.spent_utxos.is_empty(), "nothing is sent as spent");
}
