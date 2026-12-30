//! `core_block_spends`: written with the round, kept out of the load,
//! never released by a sweep, and removed only by a truncation, a
//! header mismatch, a rewind, a reset or the wallet's deletion.

use super::*;
use crate::sqlite::schema::core_block_spends::{
    clear, delete_above, delete_off_chain, load, record,
};
use platform_wallet::changeset::changeset::SweepBatch;
use platform_wallet::changeset::BlockSpend;

fn store(conn: &mut Connection, w: &[u8; 32], cs: &CoreChangeSet) {
    let tx = conn.transaction().unwrap();
    apply(&tx, w, cs).unwrap();
    tx.commit().unwrap();
}

fn block_spend(byte: u8, height: u32) -> BlockSpend {
    BlockSpend {
        outpoint: OutPoint {
            txid: Txid::from_byte_array([byte; 32]),
            vout: 0,
        },
        height,
        block_hash: BlockHash::from_byte_array([byte; 32]),
        spender_txid: Txid::from_byte_array([byte ^ 0xFF; 32]),
    }
}

fn stored_heights(conn: &Connection, w: &[u8; 32]) -> Vec<(u8, u32)> {
    load(conn, w)
        .unwrap()
        .values()
        .map(|s| (AsRef::<[u8]>::as_ref(&s.outpoint.txid)[0], s.height))
        .collect()
}

fn is_spent(conn: &Connection, w: &[u8; 32], outpoint: &OutPoint) -> bool {
    conn.query_row(
        "SELECT spent FROM core_utxos WHERE wallet_id = ?1 AND outpoint = ?2",
        params![&w[..], blob::encode_outpoint(outpoint).unwrap()],
        |row| row.get(0),
    )
    .unwrap()
}

fn unspent_loaded(conn: &Connection, w: &[u8; 32]) -> Vec<OutPoint> {
    let (loaded, _) = load_state(conn, w, dashcore::Network::Testnet, &LoadCtx::strict()).unwrap();
    loaded.new_utxos.iter().map(|u| u.outpoint).collect()
}

/// A sweep whose losing `loser` gave up `coin`: what a drop or a
/// conflict's sweep stores.
fn sweep_releasing(loser: Txid, coin: &OutPoint) -> CoreChangeSet {
    CoreChangeSet {
        sweeps: vec![SweepBatch {
            txids: vec![loser],
            superseded_by: Txid::from_byte_array([0xAB; 32]),
            winner_mined_height: Some(95),
            released_outpoints: vec![*coin],
        }],
        ..Default::default()
    }
}

/// A held coin, spent by a foreign transaction in the block at
/// `height` and stored as such.
fn held_coin_spent_in_block(
    conn: &mut Connection,
    w: &[u8; 32],
    byte: u8,
    height: u32,
) -> (Utxo, BlockSpend) {
    let held = sample_utxo(Txid::from_byte_array([byte; 32]), 90, true);
    store(conn, w, &round(vec![], vec![held.clone()]));
    let spend = BlockSpend {
        outpoint: held.outpoint,
        ..block_spend(byte, height)
    };
    store(
        conn,
        w,
        &CoreChangeSet {
            block_spends: vec![spend],
            ..Default::default()
        },
    );
    (held, spend)
}

#[test]
fn block_spends_upsert_by_outpoint_and_keep_their_coin_out_of_the_load() {
    let w = [0x81u8; 32];
    let mut conn = wallet_db(&w);
    let held = sample_utxo(Txid::from_byte_array([1; 32]), 90, true);
    store(&mut conn, &w, &round(vec![], vec![held.clone()]));
    let first = block_spend(1, 100);
    let mut again = block_spend(1, 101);
    again.block_hash = BlockHash::from_byte_array([0x22; 32]);
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            block_spends: vec![first, block_spend(2, 100), again],
            ..Default::default()
        },
    );
    let rows = load(&conn, &w).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[&held.outpoint], again, "the last capture wins");
    assert!(is_spent(&conn, &w, &held.outpoint));
    assert!(
        unspent_loaded(&conn, &w).is_empty(),
        "a block-spent coin never loads unspent"
    );
    conn.execute(
        "UPDATE core_utxos SET spent = 0 WHERE wallet_id = ?1",
        params![&w[..]],
    )
    .unwrap();
    assert!(
        unspent_loaded(&conn, &w).is_empty(),
        "not even when its row says unspent"
    );
    assert!(list_unspent_utxos(&conn, &w).unwrap().is_empty());
}

#[test]
fn a_found_block_spend_marks_its_coin_spent_by_its_spender_in_one_write() {
    let w = [0x85u8; 32];
    let mut conn = wallet_db(&w);
    let held = sample_utxo(Txid::from_byte_array([1; 32]), 90, true);
    store(&mut conn, &w, &round(vec![], vec![held.clone()]));
    let found = block_spend(1, 100);
    let tx = conn.transaction().unwrap();
    record(&tx, &w, &found).unwrap();
    tx.commit().unwrap();
    let (spent, spender): (bool, Vec<u8>) = conn
        .query_row(
            "SELECT spent, spent_in_txid FROM core_utxos WHERE wallet_id = ?1",
            params![&w[..]],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert!(spent);
    assert_eq!(spender, AsRef::<[u8]>::as_ref(&found.spender_txid).to_vec());
    assert_eq!(load(&conn, &w).unwrap()[&held.outpoint], found);
}

/// A coin a recorded payment already spent keeps that spender when
/// the one-time check finds a block spend of it; the row is still
/// written and keeps the coin out of the load.
#[test]
fn a_found_block_spend_keeps_the_spender_of_an_already_spent_coin() {
    let w = [0x89u8; 32];
    let mut conn = wallet_db(&w);
    let held = sample_utxo(Txid::from_byte_array([0x89; 32]), 90, true);
    store(&mut conn, &w, &round(vec![], vec![held.clone()]));
    let payment = super::spend(&[held.outpoint], TransactionContext::Mempool);
    let mut loser = super::spend(&[held.outpoint], TransactionContext::Mempool);
    loser.transaction.lock_time = 1;
    loser.txid = loser.transaction.txid();
    store(
        &mut conn,
        &w,
        &round(vec![payment.clone(), loser.clone()], vec![]),
    );
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            sweeps: vec![SweepBatch {
                txids: vec![loser.txid],
                superseded_by: payment.txid,
                winner_mined_height: None,
                released_outpoints: vec![],
            }],
            ..Default::default()
        },
    );
    let spender = |conn: &Connection| -> (bool, Option<Vec<u8>>) {
        conn.query_row(
            "SELECT spent, spent_in_txid FROM core_utxos \
             WHERE wallet_id = ?1 AND outpoint = ?2",
            params![&w[..], blob::encode_outpoint(&held.outpoint).unwrap()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap()
    };
    let before = spender(&conn);
    assert_eq!(
        before,
        (true, Some(AsRef::<[u8]>::as_ref(&payment.txid).to_vec()))
    );

    let found = BlockSpend {
        outpoint: held.outpoint,
        ..block_spend(0x89, 100)
    };
    let tx = conn.transaction().unwrap();
    record(&tx, &w, &found).unwrap();
    tx.commit().unwrap();

    assert_eq!(spender(&conn), before, "the recorded spender stays");
    assert_eq!(load(&conn, &w).unwrap()[&held.outpoint], found);
    assert!(unspent_loaded(&conn, &w).is_empty());
    assert!(list_unspent_utxos(&conn, &w).unwrap().is_empty());
}

#[test]
fn a_truncation_deletes_block_spends_above_it_before_the_rounds_own_rows() {
    let w = [0x82u8; 32];
    let mut conn = wallet_db(&w);
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            block_spends: vec![
                block_spend(1, 100),
                block_spend(2, 101),
                block_spend(3, 102),
            ],
            ..Default::default()
        },
    );
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            block_spends_truncated_above: Some(100),
            block_spends: vec![block_spend(4, 101)],
            ..Default::default()
        },
    );
    assert_eq!(stored_heights(&conn, &w), vec![(1, 100), (4, 101)]);
}

#[test]
fn block_spend_deletes_touch_only_their_wallet() {
    let (w, other) = ([0x83u8; 32], [0x84u8; 32]);
    let mut conn = wallet_db(&w);
    insert_test_wallet(&conn, &other, 0);
    for id in [&w, &other] {
        store(
            &mut conn,
            id,
            &CoreChangeSet {
                block_spends: vec![block_spend(1, 100), block_spend(2, 102)],
                ..Default::default()
            },
        );
    }
    assert_eq!(delete_above(&conn, &w, 101).unwrap(), 1);
    assert_eq!(stored_heights(&conn, &w), vec![(1, 100)]);
    assert_eq!(clear(&conn, &w).unwrap(), 1);
    assert!(stored_heights(&conn, &w).is_empty());
    assert_eq!(stored_heights(&conn, &other), vec![(1, 100), (2, 102)]);
    let chain = BTreeMap::from([(100, Some(BlockHash::from_byte_array([0xEE; 32])))]);
    assert_eq!(delete_off_chain(&conn, &w, &chain).unwrap(), 0);
    assert_eq!(stored_heights(&conn, &other), vec![(1, 100), (2, 102)]);
}

#[test]
fn a_sweep_never_releases_a_coin_with_a_block_spend_row() {
    for (byte, row) in [(0x71u8, false), (0x72, true)] {
        let w = [byte; 32];
        let mut conn = wallet_db(&w);
        let held = sample_utxo(Txid::from_byte_array([byte; 32]), 90, true);
        store(&mut conn, &w, &round(vec![], vec![held.clone()]));
        let loser = spend(&[held.outpoint], TransactionContext::Mempool);
        store(
            &mut conn,
            &w,
            &CoreChangeSet {
                records: vec![loser.clone()],
                spent_utxos: vec![held.clone()],
                ..Default::default()
            },
        );
        if row {
            store(
                &mut conn,
                &w,
                &CoreChangeSet {
                    block_spends: vec![BlockSpend {
                        outpoint: held.outpoint,
                        ..block_spend(byte, 96)
                    }],
                    ..Default::default()
                },
            );
        }
        assert!(is_spent(&conn, &w, &held.outpoint));
        store(&mut conn, &w, &sweep_releasing(loser.txid, &held.outpoint));
        assert_eq!(is_spent(&conn, &w, &held.outpoint), row, "row {row}");
        assert_eq!(unspent_loaded(&conn, &w).is_empty(), row, "row {row}");
    }
}

/// No ChainLock floor: every row is checked against the header
/// chain, so a row at or below the stored ChainLock whose known
/// header differs goes, and a matching or unknown header keeps it.
#[test]
fn the_header_check_covers_rows_at_or_below_the_chain_lock() {
    let w = [0x86u8; 32];
    let mut conn = wallet_db(&w);
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            block_spends: vec![
                block_spend(1, 100),
                block_spend(2, 101),
                block_spend(3, 102),
                block_spend(4, 103),
            ],
            last_applied_chain_lock: Some(sample_chain_lock(200)),
            ..Default::default()
        },
    );
    let replaced = BlockHash::from_byte_array([0xEE; 32]);
    let chain = BTreeMap::from([
        (100, Some(replaced)),
        (101, Some(BlockHash::from_byte_array([2; 32]))),
        (102, None),
    ]);
    assert_eq!(delete_off_chain(&conn, &w, &chain).unwrap(), 1);
    assert_eq!(
        stored_heights(&conn, &w),
        vec![(2, 101), (3, 102), (4, 103)],
        "a mismatch below the ChainLock goes; matching, unknown and unnamed stay"
    );
}

/// Rows outlive what a drop and finality do: a sweep that drops the
/// spending payment, a ChainLock past the row, and a height advance
/// leave the row and keep its coin spent.
#[test]
fn a_row_outlives_a_drop_sweep_and_the_chain_lock_past_it() {
    let w = [0x87u8; 32];
    let mut conn = wallet_db(&w);
    let (held, spend) = held_coin_spent_in_block(&mut conn, &w, 0x87, 100);
    let payment = super::spend(&[held.outpoint], TransactionContext::Mempool);
    store(&mut conn, &w, &round(vec![payment.clone()], vec![]));
    store(
        &mut conn,
        &w,
        &sweep_releasing(payment.txid, &held.outpoint),
    );
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            last_applied_chain_lock: Some(sample_chain_lock(150)),
            synced_height: Some(150),
            last_processed_height: Some(150),
            ..Default::default()
        },
    );
    assert_eq!(
        load(&conn, &w).unwrap(),
        BTreeMap::from([(held.outpoint, spend)])
    );
    assert!(is_spent(&conn, &w, &held.outpoint));
    assert!(unspent_loaded(&conn, &w).is_empty());
}

/// A coin whose row a header check removed is released by the next
/// sweep like any other coin: the check is what lets a stale row's
/// coin come back.
#[test]
fn a_coin_comes_back_through_the_release_once_its_stale_row_is_gone() {
    let w = [0x88u8; 32];
    let mut conn = wallet_db(&w);
    let (held, spend) = held_coin_spent_in_block(&mut conn, &w, 0x88, 100);
    store(
        &mut conn,
        &w,
        &CoreChangeSet {
            last_applied_chain_lock: Some(sample_chain_lock(200)),
            ..Default::default()
        },
    );
    let chain = BTreeMap::from([(spend.height, Some(BlockHash::from_byte_array([0xEE; 32])))]);
    assert_eq!(delete_off_chain(&conn, &w, &chain).unwrap(), 1);
    store(
        &mut conn,
        &w,
        &sweep_releasing(Txid::from_byte_array([0x99; 32]), &held.outpoint),
    );
    assert!(!is_spent(&conn, &w, &held.outpoint));
    assert_eq!(unspent_loaded(&conn, &w), vec![held.outpoint]);
}
