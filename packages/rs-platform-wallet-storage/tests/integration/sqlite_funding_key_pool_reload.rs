//! A reload restores the asset-lock funding key pools from their stored rows.
//!
//! These keys pay credit outputs inside an asset lock's payload, never a
//! coin, so the stored pool is the only record of which were handed out. A
//! reload that kept only the first gap window of such a pool could not find
//! the key of any lock past it (a queued shield never resumes: "Address ...
//! not found in funding account AssetLockShieldedAddressTopUp"), and would
//! hand out a used key again for the next lock.

use crate::common;

use common::{fresh_persister, register, wid};
use dashcore::blockdata::transaction::special_transaction::asset_lock::AssetLockPayload;
use dashcore::blockdata::transaction::special_transaction::TransactionPayload;
use dashcore::{BlockHash, OutPoint, ScriptBuf, Transaction, TxIn, TxOut, Txid};
use key_wallet::account::AccountType;
use key_wallet::managed_account::address_pool::AddressPool;
use key_wallet::managed_account::managed_account_trait::ManagedAccountTrait;
use key_wallet::transaction_checking::{BlockInfo, TransactionContext, WalletTransactionChecker};
use key_wallet::wallet::initialization::WalletAccountCreationOptions;
use key_wallet::wallet::managed_wallet_info::asset_lock_builder::AssetLockFundingType;
use key_wallet::wallet::managed_wallet_info::ManagedWalletInfo;
use key_wallet::wallet::Wallet;
use key_wallet::Address;
use platform_wallet::changeset::{
    AccountAddressPoolEntry, AssetLockChangeSet, AssetLockEntry, PlatformWalletChangeSet,
    PlatformWalletPersistence,
};
use platform_wallet::wallet::asset_lock::tracked::AssetLockStatus;
use platform_wallet::wallet::platform_wallet::WalletId;
use platform_wallet_storage::{LoadSite, SqlitePersister, SqlitePersisterConfig};

/// More shields than the account's whole first gap window, several times over.
const SHIELDS: u32 = 30;
const CREDIT: u64 = 40_000_000;

fn shielded_pool(info: &ManagedWalletInfo) -> &AddressPool {
    info.accounts
        .asset_lock_shielded_address_topup
        .as_ref()
        .expect("shielded top-up account")
        .managed_account_type()
        .address_pools()
        .into_iter()
        .next()
        .expect("shielded top-up pool")
}

/// The asset-lock pool snapshot a funded build persists once it marked its
/// credit key used.
fn funding_pool_snapshot(info: &ManagedWalletInfo) -> PlatformWalletChangeSet {
    let pool = shielded_pool(info);
    PlatformWalletChangeSet {
        account_address_pools: vec![AccountAddressPoolEntry {
            account_type: AccountType::AssetLockShieldedAddressTopUp,
            pool_type: pool.pool_type(),
            addresses: pool.addresses().values().cloned().collect(),
        }],
        ..Default::default()
    }
}

fn in_block(height: u32) -> TransactionContext {
    TransactionContext::InBlock(BlockInfo::new(
        height,
        BlockHash::from_byte_array([7; 32]),
        1_700_000_000,
    ))
}

fn shield_lock(n: u32, credit_address: &Address) -> Transaction {
    Transaction {
        version: 3,
        lock_time: 0,
        input: vec![TxIn {
            previous_output: OutPoint {
                txid: Txid::from_byte_array([n as u8 + 1; 32]),
                vout: 0,
            },
            ..Default::default()
        }],
        output: vec![TxOut {
            value: CREDIT,
            script_pubkey: ScriptBuf::new_op_return(&[]),
        }],
        special_transaction_payload: Some(TransactionPayload::AssetLockPayloadType(
            AssetLockPayload::new(vec![TxOut {
                value: CREDIT,
                script_pubkey: credit_address.script_pubkey(),
            }]),
        )),
    }
}

/// The credit address a lock's resume re-derives its key from.
fn credit_address(lock: &Transaction) -> Address {
    let Some(TransactionPayload::AssetLockPayloadType(payload)) = &lock.special_transaction_payload
    else {
        panic!("an asset lock");
    };
    Address::from_script(
        &payload.credit_outputs[0].script_pubkey,
        key_wallet::Network::Testnet,
    )
    .expect("a P2PKH credit output")
}

/// One session's shields, stored as the funded builds store them.
struct Session {
    path: std::path::PathBuf,
    _tmp: tempfile::TempDir,
    wallet_id: WalletId,
    /// The in-session wallet info after the last build.
    info: ManagedWalletInfo,
    /// Every credit key handed out, in order: index `i` is key `i`.
    used: Vec<Address>,
    /// The last lock: broadcast, never seen, still to be consumed.
    queued: Transaction,
    queued_out_point: OutPoint,
}

/// Shield `SHIELDS` times in one session, each lock seen on chain but the
/// last, which stays queued. Every build takes the first generated unused
/// key with no key source, as the builder does, and stores the pool.
async fn shield_session() -> Session {
    let (persister, tmp, path) = fresh_persister();
    let w = wid(0x75);
    let mut wallet = Wallet::from_seed_bytes(
        [0x42; 64],
        key_wallet::Network::Testnet,
        WalletAccountCreationOptions::Default,
    )
    .expect("wallet from seed");
    register(&persister, w, &wallet);
    let mut info = ManagedWalletInfo::from_wallet(&wallet, 0);
    let first_window = shielded_pool(&info).addresses().len() as u32;
    assert!(
        first_window < SHIELDS,
        "precondition: more shields than the first gap window ({first_window})"
    );

    let mut used = Vec::new();
    let mut queued = None;
    for n in 0..SHIELDS {
        let account = info
            .accounts
            .asset_lock_shielded_address_topup
            .as_mut()
            .expect("shielded top-up account");
        let address = account
            .next_address(None)
            .unwrap_or_else(|e| panic!("in-session shield {n} has no credit key: {e}"));
        account.mark_address_used(&address);
        persister
            .store(w, funding_pool_snapshot(&info))
            .expect("persist the funding pool");
        let lock = shield_lock(n, &address);
        used.push(address);
        if n + 1 == SHIELDS {
            queued = Some(lock);
            break;
        }
        let seen = info
            .check_core_transaction(&lock, in_block(1_000 + n), &mut wallet, true, true)
            .await;
        assert!(seen.is_relevant, "shield {n}'s lock is the wallet's");
    }
    let queued = queued.expect("the last lock is queued");
    let queued_out_point = OutPoint {
        txid: queued.txid(),
        vout: 0,
    };
    let mut locks = AssetLockChangeSet::default();
    locks.asset_locks.insert(
        queued_out_point,
        AssetLockEntry {
            out_point: queued_out_point,
            transaction: queued.clone(),
            account_index: 0,
            funding_type: AssetLockFundingType::AssetLockShieldedAddressTopUp,
            identity_index: 0,
            operation_id: None,
            shielded_recipient: None,
            amount_duffs: CREDIT,
            status: AssetLockStatus::Broadcast,
            proof: None,
        },
    );
    persister
        .store(
            w,
            PlatformWalletChangeSet {
                asset_locks: Some(locks),
                ..Default::default()
            },
        )
        .expect("persist the queued lock");
    persister.flush(w).expect("flush");
    drop(persister);
    Session {
        path,
        _tmp: tmp,
        wallet_id: w,
        info,
        used,
        queued,
        queued_out_point,
    }
}

/// After the reload every used credit key resolves to its path and stays
/// used, the queued lock's key resolves for its resume and the lock is still
/// matched to the shield account, and the next shield takes a fresh key.
#[tokio::test]
async fn shield_keys_past_the_gap_window_resolve_after_a_reload() {
    let session = shield_session().await;
    let reloaded =
        SqlitePersister::open(SqlitePersisterConfig::new(&session.path)).expect("reopen");
    let state = reloaded.load().expect("load");
    let slice = state.wallets.get(&session.wallet_id).expect("wallet slice");
    let restored = slice
        .wallet_info
        .accounts
        .asset_lock_shielded_address_topup
        .as_ref()
        .expect("shielded top-up account");

    for (index, address) in session.used.iter().enumerate() {
        let path = restored
            .address_derivation_path(address)
            .unwrap_or_else(|| {
                panic!("credit key {index} ({address}) is not in the reloaded shield account")
            });
        assert_eq!(
            path,
            shielded_pool(&session.info).addresses()[&(index as u32)].path,
            "credit key {index} resolves to its own path"
        );
    }
    for (index, address) in session.used.iter().enumerate() {
        let row = shielded_pool(&slice.wallet_info)
            .address_info(address)
            .expect("restored row");
        assert!(row.is_used(), "credit key {index} stays used");
    }

    let tracked = slice
        .unused_asset_locks
        .values()
        .find_map(|locks| locks.get(&session.queued_out_point))
        .expect("the queued lock is tracked after the reload");
    let queued_address = credit_address(&tracked.transaction);
    assert_eq!(
        restored.address_derivation_path(&queued_address),
        Some(
            shielded_pool(&session.info).addresses()[&(SHIELDS - 1)]
                .path
                .clone()
        ),
        "the queued lock's credit key resolves, so its resume can sign"
    );
    assert!(
        slice.funding_issuance_floors.is_empty(),
        "every stored row was restored: {:?}",
        slice.funding_issuance_floors
    );
    let degradation = reloaded.last_load_degradation();
    for site in [
        LoadSite::OrphanedUtxoOwner,
        LoadSite::UnresolvedUtxoAddress,
        LoadSite::RehydrationEnsureDerived,
    ] {
        assert!(
            !degradation.by_site.contains_key(&site),
            "the restored shield keys are not reported as {site}: {:?}",
            degradation.by_site
        );
    }

    // Ownership: the queued lock seen again after the reload is still matched
    // to the shield account, as the in-session checks matched every lock.
    let mut restored_wallet = slice.wallet.clone();
    let mut restored_info = slice.wallet_info.clone();
    let seen = restored_info
        .check_core_transaction(
            &session.queued,
            in_block(1_000 + SHIELDS),
            &mut restored_wallet,
            true,
            true,
        )
        .await;
    assert!(
        seen.is_relevant,
        "the queued lock is still the wallet's after the reload"
    );

    let next = restored_info
        .accounts
        .asset_lock_shielded_address_topup
        .as_mut()
        .expect("shielded top-up account")
        .next_address(None)
        .expect("the next shield has a credit key");
    assert!(
        !session.used.contains(&next),
        "the next shield must not reuse a credit key"
    );
    assert_eq!(
        shielded_pool(&restored_info).address_index(&next),
        Some(SHIELDS),
        "the next shield takes the key after the last one handed out"
    );
}

/// A damaged store: a row lost below the highest one comes back used, and a
/// row whose script its index does not derive floors the account at the
/// highest stored index and is reported, so no key that may be in a lock is
/// handed out again.
#[tokio::test]
async fn damaged_shield_pool_rows_floor_the_account_after_a_reload() {
    const LOST: u32 = 10;
    const FOREIGN: u32 = 20;
    let session = shield_session().await;
    let highest = shielded_pool(&session.info)
        .highest_generated()
        .expect("derived keys");
    {
        let conn = rusqlite::Connection::open(&session.path).expect("open the store");
        let pool_row = "wallet_id = ?1 AND account_type = 'asset_lock_shielded_topup' \
                        AND address_index = ?2";
        let deleted = conn
            .execute(
                &format!("DELETE FROM core_address_pool WHERE {pool_row}"),
                rusqlite::params![session.wallet_id.as_slice(), LOST],
            )
            .expect("lose a row");
        assert_eq!(deleted, 1, "precondition: the row was stored");
        let foreign = session.used[0].script_pubkey();
        let updated = conn
            .execute(
                &format!("UPDATE core_address_pool SET script = ?3 WHERE {pool_row}"),
                rusqlite::params![session.wallet_id.as_slice(), FOREIGN, foreign.as_bytes()],
            )
            .expect("damage a row");
        assert_eq!(updated, 1, "precondition: the row was stored");
    }

    let reloaded =
        SqlitePersister::open(SqlitePersisterConfig::new(&session.path)).expect("reopen");
    let state = reloaded.load().expect("a damaged pool degrades the load");
    let slice = state.wallets.get(&session.wallet_id).expect("wallet slice");
    let pool = shielded_pool(&slice.wallet_info);
    let lost = pool
        .address_at_index(LOST)
        .expect("the lost index is derived");
    assert!(
        pool.address_info(&lost).is_some_and(|row| row.is_used()),
        "a lost row below the highest one comes back used"
    );
    assert_eq!(
        slice
            .funding_issuance_floors
            .get(&AccountType::AssetLockShieldedAddressTopUp),
        Some(&highest),
        "the damaged account is floored at its highest stored index"
    );
    assert_eq!(
        reloaded
            .last_load_degradation()
            .by_site
            .get(&LoadSite::RehydrationEnsureDerived),
        Some(&1),
        "the damaged pool is reported"
    );
}
