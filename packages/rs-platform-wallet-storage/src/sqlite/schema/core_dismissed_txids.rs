//! `core_dismissed_txids`, the unconfirmed transactions a wallet dropped as dead
//! ([`CoreChangeSet::dismissal_changes`](platform_wallet::changeset::CoreChangeSet::dismissal_changes)):
//! abandoned payments and swept conflict losers. key-wallet ignores one that a peer delivers again,
//! and its own memory of them ends with the process.
//!
//! `id` keeps their order. `abandoned` tells the two kinds apart, as key-wallet keeps two sets: a
//! transaction in both has a row of each, and each kind has its own bound, so sweeps never push an
//! abandon out.

use std::collections::{HashSet, VecDeque};

use dashcore::hashes::Hash;
use rusqlite::{params, Connection, Transaction};

use platform_wallet::changeset::DismissalChange;
use platform_wallet::wallet::platform_wallet::WalletId;

use crate::sqlite::error::WalletStorageError;
use crate::sqlite::schema::blob;

/// Not a numbered migration: downstream builds shipped this table under a number that names another
/// migration here. Run on every open, so a file that has it keeps it with its rows.
pub(crate) const CREATE_TABLE_SQL: &str = "\
CREATE TABLE IF NOT EXISTS core_dismissed_txids (
    id INTEGER PRIMARY KEY,
    wallet_id BLOB NOT NULL,
    txid BLOB NOT NULL,
    abandoned INTEGER NOT NULL DEFAULT 0 CHECK (abandoned IN (0, 1)),
    UNIQUE (wallet_id, txid, abandoned),
    FOREIGN KEY (wallet_id) REFERENCES wallets(wallet_id) ON DELETE CASCADE
);";

/// The bound on a wallet's kept dismissals of each kind, as key-wallet's own.
const MAX_DISMISSED: usize = 4_096;

/// One kind of a wallet's kept dismissals, oldest first, as key-wallet's set.
#[derive(Default)]
struct DismissalSet {
    rows: VecDeque<(i64, Vec<u8>)>,
    held: HashSet<Vec<u8>>,
}

/// Mirror the changes to the wallet's dismissed transactions, one row per
/// set key-wallet holds the transaction in, replaying its sets change by
/// change from the rows a load would hand it (a settled one is deleted
/// first). A sweep adds a swept row and an abandon an abandoned one, each
/// leaving the other kind's row alone; one already held keeps its place, and
/// past [`MAX_DISMISSED`] of its kind the oldest goes, as key-wallet pushes it
/// out without a report while the other set still holds it. A forgetting
/// deletes both.
pub(crate) fn apply(
    tx: &Transaction<'_>,
    wallet_id: &WalletId,
    changes: &[DismissalChange],
) -> Result<(), WalletStorageError> {
    if changes.is_empty() {
        return Ok(());
    }
    tx.execute(
        &format!(
            "DELETE FROM core_dismissed_txids AS d WHERE d.wallet_id = ?1 AND {SETTLED_DISMISSAL}"
        ),
        params![wallet_id.as_slice()],
    )?;
    let mut sets = [DismissalSet::default(), DismissalSet::default()];
    {
        let mut stmt = tx.prepare_cached(
            "SELECT id, txid, abandoned FROM core_dismissed_txids WHERE wallet_id = ?1 ORDER BY id",
        )?;
        let mut rows = stmt.query(params![wallet_id.as_slice()])?;
        while let Some(row) = rows.next()? {
            let txid: Vec<u8> = row.get(1)?;
            let set = &mut sets[usize::from(row.get::<_, bool>(2)?)];
            set.held.insert(txid.clone());
            set.rows.push_back((row.get(0)?, txid));
        }
    }
    let mut insert = tx.prepare_cached(
        "INSERT INTO core_dismissed_txids (wallet_id, txid, abandoned) VALUES (?1, ?2, ?3)",
    )?;
    let mut delete_row = tx.prepare_cached("DELETE FROM core_dismissed_txids WHERE id = ?1")?;
    let mut delete =
        tx.prepare_cached("DELETE FROM core_dismissed_txids WHERE wallet_id = ?1 AND txid = ?2")?;
    for change in changes {
        let (txid, abandoned) = match change {
            DismissalChange::Dismissed(txid) => (txid, false),
            DismissalChange::Abandoned(txid) => (txid, true),
            DismissalChange::Forgotten(txid) => {
                let txid: &[u8] = txid.as_ref();
                delete.execute(params![wallet_id.as_slice(), txid])?;
                for set in &mut sets {
                    if set.held.remove(txid) {
                        set.rows.retain(|(_, held)| held.as_slice() != txid);
                    }
                }
                continue;
            }
        };
        let txid = AsRef::<[u8]>::as_ref(txid).to_vec();
        let set = &mut sets[usize::from(abandoned)];
        if !set.held.insert(txid.clone()) {
            continue;
        }
        insert.execute(params![wallet_id.as_slice(), txid, abandoned])?;
        set.rows.push_back((tx.last_insert_rowid(), txid));
        while set.rows.len() > MAX_DISMISSED {
            let Some((id, oldest)) = set.rows.pop_front() else {
                break;
            };
            set.held.remove(&oldest);
            delete_row.execute([id])?;
        }
    }
    Ok(())
}

/// A `core_dismissed_txids` row `d` whose transaction the store holds
/// mined or InstantSend-locked: it is not dead. The store is handed verified
/// locks only.
const SETTLED_DISMISSAL: &str = "(EXISTS (SELECT 1 FROM core_transactions t \
       WHERE t.wallet_id = d.wallet_id AND t.txid = d.txid AND t.height IS NOT NULL) \
     OR EXISTS (SELECT 1 FROM core_instant_locks l \
       WHERE l.wallet_id = d.wallet_id AND l.txid = d.txid))";

/// Delete the kept dismissals of every wallet whose transaction the store
/// holds mined or locked. A write that settled one while its
/// forgetting was lost leaves such a row; the load skips them too
/// ([`load`]). Takes the write lock only when there is one.
pub(crate) fn drop_settled(conn: &mut Connection) -> Result<(), WalletStorageError> {
    let any: bool = conn.query_row(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM core_dismissed_txids AS d WHERE {SETTLED_DISMISSAL})"
        ),
        [],
        |r| r.get(0),
    )?;
    if !any {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute(
        &format!("DELETE FROM core_dismissed_txids AS d WHERE {SETTLED_DISMISSAL}"),
        [],
    )?;
    tx.commit()?;
    Ok(())
}

/// The wallet's kept dismissals, swept and abandoned, each oldest first,
/// but for any whose transaction the store holds mined or locked.
pub(crate) fn load(
    conn: &Connection,
    wallet_id: &WalletId,
) -> Result<(Vec<dashcore::Txid>, Vec<dashcore::Txid>), WalletStorageError> {
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT d.abandoned, length(d.txid), d.txid FROM core_dismissed_txids d \
         WHERE d.wallet_id = ?1 AND NOT ({SETTLED_DISMISSAL}) ORDER BY d.id"
    ))?;
    let mut rows = stmt.query(params![wallet_id.as_slice()])?;
    let (mut swept, mut abandoned) = (Vec::new(), Vec::new());
    while let Some(row) = rows.next()? {
        blob::check_fixed_width(row.get::<_, i64>(1)?, 32, "core_dismissed_txids.txid")?;
        let bytes: Vec<u8> = row.get(2)?;
        let txid = dashcore::Txid::from_slice(&bytes)?;
        if row.get::<_, bool>(0)? {
            abandoned.push(txid);
        } else {
            swept.push(txid);
        }
    }
    Ok((swept, abandoned))
}
