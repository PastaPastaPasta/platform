//! A transaction the wallet swept as a conflict loser stays dismissed
//! across a restart: the event adapter stores the dismissal with its sweep,
//! and a reload hands it back to key-wallet, so a peer delivering the loser
//! again does not credit it.

use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use crate::common::fresh_persister;
use dashcore::{Address, OutPoint};
use key_wallet::account::{AccountType, StandardAccountType};
use key_wallet::bip32::ChildIndex;
use key_wallet::managed_account::managed_account_trait::ManagedAccountTrait;
use key_wallet::test_utils::sign_owned_inputs;
use key_wallet::wallet::initialization::WalletAccountCreationOptions;
use key_wallet::wallet::managed_wallet_info::wallet_info_interface::WalletInfoInterface;
use key_wallet::wallet::ManagedWalletInfo;
use key_wallet::Wallet;
use platform_wallet::changeset::{
    spawn_wallet_event_adapter, AccountAddressPoolEntry, AccountRegistrationEntry,
    PlatformWalletChangeSet, PlatformWalletPersistence, WalletMetadataEntry,
};
use platform_wallet::key_wallet_manager::{WalletEvent, WalletInterface, WalletManager};
use platform_wallet::test_support::core_fixtures::{foreign_address, outside, pay, spend_of};
use platform_wallet::wallet::platform_wallet::{PlatformWalletInfo, WalletId};
use platform_wallet_storage::{SqlitePersister, SqlitePersisterConfig};
use tokio::sync::{mpsc, RwLock};

pub(crate) type Manager = Arc<RwLock<WalletManager<PlatformWalletInfo>>>;

const VALUE: u64 = 10_000_000;
const CHANGE: u64 = VALUE / 2 - 1_000;

fn bip44_account_0() -> AccountType {
    AccountType::Standard {
        index: ChildIndex::ZERO,
        standard_account_type: StandardAccountType::BIP44Account,
    }
}

pub(crate) fn register(persister: &SqlitePersister, wallet_id: WalletId, wallet: &Wallet) {
    let account_registrations = wallet
        .accounts
        .all_accounts()
        .into_iter()
        .map(|account| AccountRegistrationEntry {
            account_type: account.account_type,
            account_xpub: account.account_xpub,
        })
        .collect();
    let account_address_pools = ManagedWalletInfo::from_wallet(wallet, 0)
        .accounts
        .all_funding_accounts()
        .into_iter()
        .flat_map(|account| {
            let account_type = account.managed_account_type().to_account_type();
            account
                .managed_account_type()
                .address_pools()
                .into_iter()
                .map(move |pool| AccountAddressPoolEntry {
                    account_type,
                    pool_type: pool.pool_type(),
                    addresses: pool.addresses().values().cloned().collect(),
                })
                .collect::<Vec<_>>()
        })
        .collect();
    persister
        .store(
            wallet_id,
            PlatformWalletChangeSet {
                wallet_metadata: Some(WalletMetadataEntry {
                    network: key_wallet::Network::Testnet,
                    wallet_group_id: [0u8; 32],
                    birth_height: 0,
                }),
                account_registrations,
                account_address_pools,
                ..Default::default()
            },
        )
        .expect("register the wallet");
}

/// A manager holding `wallet`, with `core_wallet` as its managed state.
pub(crate) fn manager_with(
    wallet: Wallet,
    core_wallet: ManagedWalletInfo,
) -> (Manager, WalletId, mpsc::UnboundedReceiver<WalletEvent>) {
    let mut info = PlatformWalletInfo::from_wallet(&wallet, 0);
    info.core_wallet = core_wallet;
    let mut manager = WalletManager::<PlatformWalletInfo>::new(key_wallet::Network::Testnet);
    let wallet_id = manager.insert_wallet(wallet, info).expect("insert wallet");
    let receiver = manager.take_persistence_receiver().expect("receiver");
    (Arc::new(RwLock::new(manager)), wallet_id, receiver)
}

/// Every event the manager queued, stored through the event adapter.
pub(crate) async fn persist_queued(
    manager: &Manager,
    queued: &mut mpsc::UnboundedReceiver<WalletEvent>,
    persister: &Arc<SqlitePersister>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    while let Ok(event) = queued.try_recv() {
        tx.send(event).expect("adapter channel");
    }
    drop(tx);
    let adapter = spawn_wallet_event_adapter(
        Arc::clone(manager),
        Arc::downgrade(persister),
        rx,
        Arc::new(AtomicBool::new(false)),
        tokio_util::sync::CancellationToken::new(),
    );
    tokio::time::timeout(Duration::from_secs(60), adapter)
        .await
        .expect("the adapter drains")
        .expect("the adapter task");
}

/// Processes `block` again while a pass derives a script it pays, as
/// dash-spv's filter sync does.
pub(crate) async fn process_block(
    manager: &Manager,
    wallet_id: WalletId,
    block: &dashcore::Block,
    height: u32,
) {
    let paid: HashSet<_> = block
        .txdata
        .iter()
        .flat_map(|tx| tx.output.iter().map(|output| &output.script_pubkey))
        .collect();
    let wallets = BTreeSet::from([wallet_id]);
    loop {
        let result = manager
            .write()
            .await
            .process_block_for_wallets(block, block.block_hash(), height, &wallets)
            .await;
        let again = result
            .new_scripts
            .get(&wallet_id)
            .is_some_and(|scripts| scripts.iter().any(|script| paid.contains(script)));
        if !again {
            return;
        }
    }
}

pub(crate) fn external_addresses(wallet: &Wallet) -> Vec<Address> {
    ManagedWalletInfo::from_wallet(wallet, 0)
        .accounts
        .funds_account(&bip44_account_0())
        .expect("bip44 account")
        .managed_account_type()
        .address_pools()[0]
        .addresses()
        .values()
        .map(|info| info.address.clone())
        .collect()
}

async fn holds(manager: &Manager, wallet_id: WalletId, outpoint: OutPoint) -> bool {
    manager
        .read()
        .await
        .get_wallet_info(&wallet_id)
        .expect("wallet")
        .core_wallet
        .accounts
        .all_funding_accounts()
        .into_iter()
        .any(|account| account.utxos.contains_key(&outpoint))
}

async fn balance(manager: &Manager, wallet_id: WalletId) -> u64 {
    manager
        .read()
        .await
        .get_wallet_info(&wallet_id)
        .expect("wallet")
        .core_wallet
        .balance
        .total()
}

pub(crate) fn reload(path: &std::path::Path, wallet_id: WalletId) -> ManagedWalletInfo {
    SqlitePersister::open(SqlitePersisterConfig::new(path))
        .expect("reopen")
        .load()
        .expect("load")
        .wallets
        .remove(&wallet_id)
        .expect("the wallet loads")
        .wallet_info
}

/// A block mines a spend of the wallet's coin that beats a pending spend
/// paying change back. The loser is swept and dismissed, both are stored,
/// and after a restart a peer delivering the loser again credits nothing.
#[tokio::test]
async fn a_swept_loser_delivered_again_after_a_restart_is_not_credited() {
    let (persister, _tmp, path) = fresh_persister();
    let persister = Arc::new(persister);
    let wallet = Wallet::new_random(
        key_wallet::Network::Testnet,
        WalletAccountCreationOptions::Default,
    )
    .expect("wallet");
    let addresses = external_addresses(&wallet);
    let funding = spend_of(&[outside(0xF0)], vec![pay(VALUE, &addresses[0])]);
    let coin = OutPoint::new(funding.txid(), 0);
    let winner = spend_of(&[coin], vec![pay(VALUE - 1_000, &foreign_address(8))]);

    let (manager, wallet_id, mut queued) =
        manager_with(wallet.clone(), ManagedWalletInfo::from_wallet(&wallet, 0));
    register(&persister, wallet_id, &wallet);
    process_block(
        &manager,
        wallet_id,
        &dashcore::Block::dummy(1, vec![funding.clone()]),
        1,
    )
    .await;
    let unsigned = spend_of(
        &[coin],
        vec![
            pay(VALUE / 2, &foreign_address(7)),
            pay(CHANGE, &addresses[1]),
        ],
    );
    let loser = sign_owned_inputs(
        &wallet,
        &manager
            .read()
            .await
            .get_wallet_info(&wallet_id)
            .expect("wallet")
            .core_wallet,
        unsigned,
        &[&funding],
    )
    .await;
    let change = OutPoint::new(loser.txid(), 1);
    manager
        .write()
        .await
        .process_mempool_transaction(&loser, None)
        .await;
    assert!(
        holds(&manager, wallet_id, change).await,
        "the loser pays change back"
    );
    process_block(
        &manager,
        wallet_id,
        &dashcore::Block::dummy(2, vec![winner]),
        2,
    )
    .await;
    assert!(
        manager.read().await.is_dismissed(&loser.txid()),
        "the mined winner sweeps the loser"
    );
    persist_queued(&manager, &mut queued, &persister).await;
    drop(persister);

    let (manager, wallet_id, _queued) = manager_with(wallet, reload(&path, wallet_id));
    assert!(
        manager.read().await.is_dismissed(&loser.txid()),
        "the reload dismisses the loser again"
    );
    manager
        .write()
        .await
        .process_mempool_transaction(&loser, None)
        .await;
    assert!(!holds(&manager, wallet_id, change).await);
    assert_eq!(balance(&manager, wallet_id).await, 0);
}
