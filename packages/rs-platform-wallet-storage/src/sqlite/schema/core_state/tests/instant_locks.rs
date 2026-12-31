//! How final a stored transaction is on every read path, by the InstantSend lock the store holds
//! of it.

use super::*;
use dashcore::InstantLock;

fn lock_of(record: &TransactionRecord) -> InstantLock {
    InstantLock {
        txid: record.txid,
        inputs: (record.transaction.input.iter())
            .map(|input| input.previous_output)
            .collect(),
        ..InstantLock::default()
    }
}

fn store(conn: &mut Connection, wallet_id: &[u8; 32], cs: &CoreChangeSet) {
    let tx = conn.transaction().unwrap();
    apply(&tx, wallet_id, cs).unwrap();
    tx.commit().unwrap();
}

fn plant_lock_row(conn: &Connection, wallet_id: &[u8; 32], txid: &Txid, lock: &InstantLock) {
    conn.execute(
        "INSERT INTO core_instant_locks (wallet_id, txid, islock_blob) VALUES (?1, ?2, ?3)",
        params![
            &wallet_id[..],
            AsRef::<[u8]>::as_ref(txid),
            blob::encode(lock).unwrap()
        ],
    )
    .unwrap();
}

/// How final each read path finds a stored transaction spending one coin: the bulk load's record,
/// a point read's record, the lock its coins are restored with, and whether its input counts as a
/// stored claim for the sweep.
#[derive(Debug, PartialEq)]
struct Finality {
    loaded: TransactionContext,
    read: TransactionContext,
    coin_lock: Option<InstantLock>,
    claims_its_input: bool,
}

fn finality(conn: &mut Connection, wallet_id: &[u8; 32], record: &TransactionRecord) -> Finality {
    let (loaded, _) = load_state(
        conn,
        wallet_id,
        dashcore::Network::Testnet,
        &LoadCtx::strict(),
    )
    .unwrap();
    let loaded_context = (loaded.records.iter())
        .find(|r| r.txid == record.txid)
        .expect("loaded record")
        .context
        .clone();
    let read = stored_record(conn, wallet_id, &record.txid).context;
    let tx = conn.transaction().unwrap();
    let claims = surviving_stored_input_claims(&tx, wallet_id, &HashSet::new()).unwrap();
    Finality {
        loaded: loaded_context,
        read,
        coin_lock: loaded
            .instant_locks_for_non_final_records
            .get(&record.txid)
            .cloned(),
        claims_its_input: claims.contains(&record.transaction.input[0].previous_output),
    }
}

fn mempool_finality() -> Finality {
    Finality {
        loaded: TransactionContext::Mempool,
        read: TransactionContext::Mempool,
        coin_lock: None,
        claims_its_input: false,
    }
}

fn locked_finality(lock: &InstantLock) -> Finality {
    Finality {
        loaded: TransactionContext::InstantSend(lock.clone()),
        read: TransactionContext::InstantSend(lock.clone()),
        coin_lock: Some(lock.clone()),
        claims_its_input: true,
    }
}

fn coin(byte: u8) -> OutPoint {
    OutPoint::new(Txid::from_byte_array([byte; 32]), 0)
}

/// The round a lock and its record are stored in: the bridge sends the record again in its locked
/// context with the lock.
fn locked_round(record: &TransactionRecord, coins: Vec<Utxo>) -> (CoreChangeSet, InstantLock) {
    let lock = lock_of(record);
    let mut locked = record.clone();
    locked.context = TransactionContext::InstantSend(lock.clone());
    let mut cs = round(vec![locked], coins);
    cs.instant_locks_for_non_final_records
        .insert(record.txid, lock.clone());
    (cs, lock)
}

#[test]
fn should_read_a_record_as_locked_with_its_lock_stored_in_either_order() {
    for lock_first in [true, false] {
        let w = [0xC2u8; 32];
        let mut conn = wallet_db(&w);
        let mempool = spend(&[coin(0x04)], TransactionContext::Mempool);
        let utxo = sample_utxo(mempool.txid, 0, false);
        let lock = if lock_first {
            let (cs, lock) = locked_round(&mempool, vec![utxo]);
            store(&mut conn, &w, &cs);
            lock
        } else {
            store(&mut conn, &w, &round(vec![mempool.clone()], vec![utxo]));
            assert_eq!(finality(&mut conn, &w, &mempool), mempool_finality());
            let (cs, lock) = locked_round(&mempool, vec![]);
            store(&mut conn, &w, &cs);
            lock
        };

        assert_eq!(
            finality(&mut conn, &w, &mempool),
            locked_finality(&lock),
            "lock first: {lock_first}"
        );
    }
}

/// A lock can be stored with no record beside it: heard while its wallet was closed, or after the
/// wallet lost sight of the payment.
#[test]
fn should_read_a_record_as_locked_by_a_lock_stored_without_it() {
    let w = [0xC3u8; 32];
    let mut conn = wallet_db(&w);
    let record = spend(&[coin(0x05)], TransactionContext::Mempool);
    let utxo = sample_utxo(record.txid, 0, false);
    store(&mut conn, &w, &round(vec![record.clone()], vec![utxo]));
    let lock = lock_of(&record);
    let mut alone = CoreChangeSet::default();
    alone
        .instant_locks_for_non_final_records
        .insert(record.txid, lock.clone());
    store(&mut conn, &w, &alone);

    assert_eq!(finality(&mut conn, &w, &record), locked_finality(&lock));
}

/// A record written locked whose lock the store does not hold is not final.
#[test]
fn should_read_a_record_as_unconfirmed_without_a_stored_lock() {
    let w = [0xC7u8; 32];
    let mut conn = wallet_db(&w);
    let mut record = spend(&[coin(0x0C)], TransactionContext::Mempool);
    record.context = TransactionContext::InstantSend(lock_of(&record));
    store(&mut conn, &w, &round(vec![record.clone()], vec![]));

    assert_eq!(finality(&mut conn, &w, &record), mempool_finality());
    let written = get_stored_tx_record(&conn, &w, &record.txid, &LoadCtx::strict())
        .unwrap()
        .unwrap();
    assert_eq!(written.context, record.context, "the blob stays as written");
}

#[test]
fn should_not_trust_a_stored_lock_naming_another_transaction() {
    let w = [0xC4u8; 32];
    let mut conn = wallet_db(&w);
    let record = spend(&[coin(0x06)], TransactionContext::Mempool);
    store(&mut conn, &w, &round(vec![record.clone()], vec![]));
    let other = InstantLock {
        txid: Txid::from_byte_array([0x07; 32]),
        ..lock_of(&record)
    };
    plant_lock_row(&conn, &w, &record.txid, &other);

    assert_eq!(finality(&mut conn, &w, &record), mempool_finality());
}

/// A mined record stands on its block, lock row or not.
#[test]
fn should_read_a_mined_record_on_its_block_whatever_its_lock_row() {
    let w = [0xC5u8; 32];
    let mut conn = wallet_db(&w);
    let mined = TransactionContext::InBlock(BlockInfo::new(
        90,
        BlockHash::from_byte_array([0x09; 32]),
        1_700_000_000,
    ));
    let record = spend(&[coin(0x08)], mined.clone());
    store(&mut conn, &w, &round(vec![record.clone()], vec![]));
    plant_lock_row(&conn, &w, &record.txid, &lock_of(&record));

    let seen = finality(&mut conn, &w, &record);
    assert_eq!((seen.loaded, seen.read), (mined.clone(), mined));
    assert!(seen.claims_its_input);
}

/// A file with the `verified` column a downstream build added, holding a lock of each value and
/// records written locked: opening it leaves no lock and nothing locked, and a lock handed over
/// after that is stored beside the column and counts.
#[test]
fn should_drop_the_locks_of_a_file_with_a_verified_column_and_store_new_ones() {
    let w = [0xC6u8; 32];
    let mut conn = Connection::open_in_memory().unwrap();
    migrations::runner()
        .set_target(refinery::Target::Version(31))
        .run(&mut conn)
        .unwrap();
    conn.execute_batch(
        "ALTER TABLE core_instant_locks
             ADD COLUMN verified INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1));",
    )
    .unwrap();
    migrations::insert_test_wallet(&conn, &w, 0);
    let mempool = [0x0Au8, 0x0B].map(|byte| spend(&[coin(byte)], TransactionContext::Mempool));
    for (verified, record) in mempool.iter().enumerate() {
        let lock = lock_of(record);
        let mut locked = record.clone();
        locked.context = TransactionContext::InstantSend(lock.clone());
        let txid: &[u8] = record.txid.as_ref();
        conn.execute(
            "INSERT INTO core_transactions (wallet_id, txid, finalized, record_blob) \
             VALUES (?1, ?2, 0, ?3)",
            params![&w[..], txid, blob::encode(&locked).unwrap()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO core_instant_locks (wallet_id, txid, islock_blob, verified) \
             VALUES (?1, ?2, ?3, ?4)",
            params![&w[..], txid, blob::encode(&lock).unwrap(), verified as i64],
        )
        .unwrap();
    }

    migrations::run_for_open(&mut conn, LoadPolicy::Strict).unwrap();

    for record in &mempool {
        assert_eq!(finality(&mut conn, &w, record), mempool_finality());
    }

    let (cs, lock) = locked_round(&mempool[0], vec![]);
    store(&mut conn, &w, &cs);
    assert_eq!(finality(&mut conn, &w, &mempool[0]), locked_finality(&lock));
    assert_eq!(finality(&mut conn, &w, &mempool[1]), mempool_finality());
}
