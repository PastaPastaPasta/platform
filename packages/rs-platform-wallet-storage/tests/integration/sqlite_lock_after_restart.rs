//! An InstantSend lock that arrives after a restart for a payment stored before it: the wallet
//! holds no record of the payment then, and the store must read it as locked all the same.

use std::sync::Arc;

use crate::common::fresh_persister;
use crate::sqlite_dismissal_restart::{
    external_addresses, manager_with, persist_queued, process_block, register, reload,
};
use dashcore::{InstantLock, OutPoint, Transaction};
use key_wallet::test_utils::sign_owned_inputs;
use key_wallet::transaction_checking::TransactionContext;
use key_wallet::wallet::initialization::WalletAccountCreationOptions;
use key_wallet::wallet::ManagedWalletInfo;
use key_wallet::Wallet;
use platform_wallet::changeset::PlatformWalletPersistence;
use platform_wallet::key_wallet_manager::WalletInterface;
use platform_wallet::test_support::core_fixtures::{foreign_address, outside, pay, spend_of};
use platform_wallet_storage::{SqlitePersister, SqlitePersisterConfig};

const VALUE: u64 = 10_000_000;

#[derive(Clone, Copy, Debug)]
enum Payment {
    Received,
    SentWithChange,
}

async fn stored_context_of_a_lock_after_a_restart(kind: Payment) -> TransactionContext {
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
    let away = pay(VALUE / 2, &foreign_address(7));
    let payment: Transaction = match kind {
        Payment::Received => spend_of(&[outside(0xF1)], vec![pay(VALUE, &addresses[1])]),
        Payment::SentWithChange => {
            let outputs = vec![away, pay(VALUE / 2 - 1_000, &addresses[1])];
            let wm = manager.read().await;
            let info = &wm.get_wallet_info(&wallet_id).expect("wallet").core_wallet;
            sign_owned_inputs(&wallet, info, spend_of(&[coin], outputs), &[&funding]).await
        }
    };
    manager
        .write()
        .await
        .process_mempool_transaction(&payment, None)
        .await;
    persist_queued(&manager, &mut queued, &persister).await;
    let stored = persister
        .get_core_tx_record(wallet_id, &payment.txid())
        .expect("read")
        .expect("the payment is stored");
    assert_eq!(stored.context, TransactionContext::Mempool);
    drop(persister);

    let (manager, wallet_id, mut queued) = manager_with(wallet, reload(&path, wallet_id));
    let persister = Arc::new(
        SqlitePersister::open(SqlitePersisterConfig::new(&path)).expect("reopen after the load"),
    );
    let lock = InstantLock {
        txid: payment.txid(),
        inputs: vec![payment.input[0].previous_output],
        ..InstantLock::default()
    };
    manager
        .write()
        .await
        .process_mempool_instant_send_lock(&payment, lock)
        .await;
    persist_queued(&manager, &mut queued, &persister).await;
    persister
        .get_core_tx_record(wallet_id, &payment.txid())
        .expect("read")
        .expect("the payment is still stored")
        .context
}

#[tokio::test]
async fn should_store_the_lock_of_a_received_payment_that_arrives_after_a_restart() {
    let context = stored_context_of_a_lock_after_a_restart(Payment::Received).await;
    assert!(matches!(context, TransactionContext::InstantSend(_)));
}

#[tokio::test]
async fn should_store_the_lock_of_a_sent_payment_with_change_that_arrives_after_a_restart() {
    let context = stored_context_of_a_lock_after_a_restart(Payment::SentWithChange).await;
    assert!(matches!(context, TransactionContext::InstantSend(_)));
}
