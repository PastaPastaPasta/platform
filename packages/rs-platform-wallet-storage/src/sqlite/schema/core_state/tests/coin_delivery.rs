//! What a coin's delivery makes of what the store knows of its spend.

use super::*;
use platform_wallet::changeset::changeset::SweepBatch;

fn store(conn: &mut Connection, wallet_id: &[u8; 32], cs: &CoreChangeSet) {
    let tx = conn.transaction().unwrap();
    apply(&tx, wallet_id, cs).unwrap();
    tx.commit().unwrap();
}

/// The coin credited again by a block the wallet had before.
fn delivery(coin: &Utxo) -> CoreChangeSet {
    CoreChangeSet {
        new_utxos: vec![coin.clone()],
        recredited_outpoints: [coin.outpoint].into(),
        ..Default::default()
    }
}

fn coin(byte: u8) -> Utxo {
    sample_utxo(Txid::from_byte_array([byte; 32]), 500, true)
}

fn stored_spent(conn: &Connection, wallet_id: &[u8; 32], coin: &Utxo) -> bool {
    conn.query_row(
        "SELECT spent FROM core_utxos WHERE wallet_id = ?1 AND outpoint = ?2",
        params![
            &wallet_id[..],
            blob::encode_outpoint(&coin.outpoint).unwrap()
        ],
        |row| row.get(0),
    )
    .unwrap()
}

fn loads_unspent(conn: &Connection, wallet_id: &[u8; 32]) -> bool {
    let (state, _) = load_state(
        conn,
        wallet_id,
        dashcore::Network::Testnet,
        &LoadCtx::strict(),
    )
    .unwrap();
    !state.new_utxos.is_empty()
}

#[test]
fn a_coin_delivered_with_its_spend_loads_spent() {
    let wallet_id = [0x4B; 32];
    let mut conn = wallet_db(&wallet_id);
    let coin = coin(0x87);
    let cs = CoreChangeSet {
        spent_utxos: vec![coin.clone()],
        ..delivery(&coin)
    };
    store(&mut conn, &wallet_id, &cs);
    assert!(stored_spent(&conn, &wallet_id, &coin));
    assert!(!loads_unspent(&conn, &wallet_id));
}

/// The store holds no row for the coin: a mempool transaction that spends it, in the same
/// changeset, makes the new row a spent one.
#[test]
fn a_coin_is_stored_spent_when_its_spender_arrives_in_the_same_changeset() {
    let wallet_id = [0x4C; 32];
    let mut conn = wallet_db(&wallet_id);
    let coin = coin(0x88);
    let cs = CoreChangeSet {
        records: vec![spend(&[coin.outpoint], TransactionContext::Mempool)],
        ..delivery(&coin)
    };
    store(&mut conn, &wallet_id, &cs);
    assert!(stored_spent(&conn, &wallet_id, &coin));
    assert!(!loads_unspent(&conn, &wallet_id));
}

/// The indexed inputs of a transaction go with its row.
#[test]
fn a_coin_is_stored_unspent_once_its_spenders_row_is_deleted() {
    let wallet_id = [0x4D; 32];
    let mut conn = wallet_db(&wallet_id);
    crate::sqlite::conn::enforce_foreign_keys(&conn).unwrap();
    let coin = coin(0x89);
    let spender = spend(&[coin.outpoint], TransactionContext::Mempool);
    store(&mut conn, &wallet_id, &round(vec![spender.clone()], vec![]));
    let deleted = conn
        .execute(
            "DELETE FROM core_transactions WHERE wallet_id = ?1 AND txid = ?2",
            params![&wallet_id[..], AsRef::<[u8]>::as_ref(&spender.txid)],
        )
        .unwrap();
    assert_eq!(deleted, 1);
    store(&mut conn, &wallet_id, &delivery(&coin));
    assert!(!stored_spent(&conn, &wallet_id, &coin));
}

/// A sweep holds the coin for the winner that took it. A delivery keeps it spent when the store
/// has the winner's record.
#[test]
fn a_coin_held_for_a_stored_winner_stays_spent_when_delivered_again() {
    let wallet_id = [0x4E; 32];
    let mut conn = wallet_db(&wallet_id);
    crate::sqlite::conn::enforce_foreign_keys(&conn).unwrap();
    let coin = coin(0x8A);
    let loser = spend(&[coin.outpoint], TransactionContext::Mempool);
    let mut winner = loser.clone();
    winner.transaction.lock_time = 1;
    winner.txid = winner.transaction.txid();
    let cs = round(vec![loser.clone()], vec![coin.clone()]);
    store(&mut conn, &wallet_id, &cs);
    let cs = CoreChangeSet {
        records: vec![winner.clone()],
        sweeps: vec![SweepBatch {
            txids: vec![loser.txid],
            superseded_by: winner.txid,
            winner_mined_height: None,
            released_outpoints: vec![],
        }],
        ..Default::default()
    };
    store(&mut conn, &wallet_id, &cs);
    assert!(stored_spent(&conn, &wallet_id, &coin));
    store(&mut conn, &wallet_id, &delivery(&coin));
    assert!(stored_spent(&conn, &wallet_id, &coin));
    assert!(!loads_unspent(&conn, &wallet_id));
}

/// A coin the wallet takes in with a transaction new to it is the wallet's word: the payment that
/// spent it can have lost since.
#[test]
fn a_coin_delivered_with_a_new_transaction_follows_the_wallet() {
    let wallet_id = [0x4F; 32];
    let mut conn = wallet_db(&wallet_id);
    let coin = coin(0x8B);
    let payment = spend(&[coin.outpoint], TransactionContext::Mempool);
    let cs = CoreChangeSet {
        spent_utxos: vec![coin.clone()],
        ..round(vec![payment], vec![coin.clone()])
    };
    store(&mut conn, &wallet_id, &cs);
    assert!(stored_spent(&conn, &wallet_id, &coin));

    store(&mut conn, &wallet_id, &delivery(&coin));
    assert!(stored_spent(&conn, &wallet_id, &coin), "credited again");
    store(&mut conn, &wallet_id, &round(vec![], vec![coin.clone()]));
    assert!(!stored_spent(&conn, &wallet_id, &coin));
    assert!(loads_unspent(&conn, &wallet_id));
}
