//! `core_block_spends`, the wallet's coins that processed blocks spent
//! ([`CoreChangeSet::block_spends`]), and `core_block_spends_migrated`, the wallets whose block
//! spends from before the table were recovered.
//!
//! A coin with a row stays spent: a sweep does not release it and `load_state` does not hand it
//! back, whatever its `core_utxos.spent` says. A row outlives ChainLocks and the removal of the
//! wallet's own payments. It goes with its block, with a reset of the wallet's chain data by the
//! host, or with its wallet.

use std::collections::{BTreeMap, HashSet};

use dashcore::{BlockHash, OutPoint, Txid};
use rusqlite::{params, Connection};

use platform_wallet::changeset::{BlockSpend, CoreChangeSet};
use platform_wallet::wallet::platform_wallet::WalletId;

use crate::sqlite::error::WalletStorageError;
use crate::sqlite::schema::blob;
use crate::sqlite::util::safe_cast::i64_to_u32;

/// Not a numbered migration: downstream builds shipped these tables under numbers that name other
/// migrations here. Run on every open, so a file that has them keeps them with their rows.
pub(crate) const CREATE_TABLES_SQL: &str = "\
CREATE TABLE IF NOT EXISTS core_block_spends (
    wallet_id BLOB NOT NULL,
    outpoint BLOB NOT NULL,
    height INTEGER NOT NULL,
    block_hash BLOB NOT NULL,
    spender_txid BLOB NOT NULL,
    PRIMARY KEY (wallet_id, outpoint),
    FOREIGN KEY (wallet_id) REFERENCES wallets(wallet_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_core_block_spends_height
    ON core_block_spends(wallet_id, height);

CREATE TABLE IF NOT EXISTS core_block_spends_migrated (
    wallet_id BLOB NOT NULL PRIMARY KEY,
    migrated_at INTEGER NOT NULL DEFAULT (unixepoch()),
    FOREIGN KEY (wallet_id) REFERENCES wallets(wallet_id) ON DELETE CASCADE
);";

/// Delete what the round's truncation replaced, then record its block spends.
pub(crate) fn apply(
    conn: &Connection,
    wallet_id: &WalletId,
    cs: &CoreChangeSet,
) -> Result<(), WalletStorageError> {
    if let Some(fork) = cs.block_spends_truncated_above {
        delete_above(conn, wallet_id, fork)?;
    }
    for spend in &cs.block_spends {
        record(conn, wallet_id, spend)?;
    }
    Ok(())
}

/// Store `spend`, replacing an earlier one of the same coin, and mark the coin spent by its
/// spender. A coin that is spent already keeps the spender it names.
pub(crate) fn record(
    conn: &Connection,
    wallet_id: &WalletId,
    spend: &BlockSpend,
) -> Result<(), WalletStorageError> {
    let outpoint = blob::encode_outpoint(&spend.outpoint)?;
    let spender: &[u8] = spend.spender_txid.as_ref();
    conn.prepare_cached(
        "INSERT INTO core_block_spends (wallet_id, outpoint, height, block_hash, spender_txid) \
         VALUES (?1, ?2, ?3, ?4, ?5) \
         ON CONFLICT(wallet_id, outpoint) DO UPDATE SET \
            height = excluded.height, \
            block_hash = excluded.block_hash, \
            spender_txid = excluded.spender_txid",
    )?
    .execute(params![
        wallet_id.as_slice(),
        &outpoint[..],
        spend.height,
        AsRef::<[u8]>::as_ref(&spend.block_hash),
        spender,
    ])?;
    conn.prepare_cached(
        "UPDATE core_utxos SET spent = 1, spent_in_txid = ?3 \
         WHERE wallet_id = ?1 AND outpoint = ?2 AND spent = 0",
    )?
    .execute(params![wallet_id.as_slice(), &outpoint[..], spender])?;
    Ok(())
}

/// Take the coins a processed block spent out of what a sweep releases: the wallet computes a
/// release from what it still holds in memory, and the block's spend outlives that.
pub(crate) fn keep_spent(
    conn: &Connection,
    wallet_id: &WalletId,
    released: &mut HashSet<OutPoint>,
) -> Result<(), WalletStorageError> {
    let mut stmt = conn
        .prepare_cached("SELECT 1 FROM core_block_spends WHERE wallet_id = ?1 AND outpoint = ?2")?;
    for outpoint in released.clone() {
        let key = blob::encode_outpoint(&outpoint)?;
        if stmt.exists(params![wallet_id.as_slice(), &key[..]])? {
            released.remove(&outpoint);
        }
    }
    Ok(())
}

/// Every block spend stored for `wallet_id`, by outpoint.
pub(crate) fn load(
    conn: &Connection,
    wallet_id: &WalletId,
) -> Result<BTreeMap<OutPoint, BlockSpend>, WalletStorageError> {
    let mut stmt = conn.prepare_cached(
        "SELECT length(outpoint), outpoint, height, length(block_hash), block_hash, \
                length(spender_txid), spender_txid \
         FROM core_block_spends WHERE wallet_id = ?1",
    )?;
    let mut rows = stmt.query(params![wallet_id.as_slice()])?;
    let mut spends = BTreeMap::new();
    while let Some(row) = rows.next()? {
        blob::check_size(row.get(0)?)?;
        blob::check_fixed_width(row.get(3)?, 32, "core_block_spends.block_hash")?;
        blob::check_fixed_width(row.get(5)?, 32, "core_block_spends.spender_txid")?;
        let outpoint = blob::decode_outpoint(&row.get::<_, Vec<u8>>(1)?)?;
        spends.insert(
            outpoint,
            BlockSpend {
                outpoint,
                height: i64_to_u32("core_block_spends.height", row.get(2)?)?,
                block_hash: BlockHash::from_slice(&row.get::<_, Vec<u8>>(4)?)?,
                spender_txid: Txid::from_slice(&row.get::<_, Vec<u8>>(6)?)?,
            },
        );
    }
    Ok(spends)
}

/// Delete the block spends above `height`; returns how many.
pub(crate) fn delete_above(
    conn: &Connection,
    wallet_id: &WalletId,
    height: u32,
) -> Result<usize, WalletStorageError> {
    Ok(conn
        .prepare_cached("DELETE FROM core_block_spends WHERE wallet_id = ?1 AND height > ?2")?
        .execute(params![wallet_id.as_slice(), height])?)
}

/// Delete every block spend of the wallet; returns how many.
pub(crate) fn clear(conn: &Connection, wallet_id: &WalletId) -> Result<usize, WalletStorageError> {
    Ok(conn.execute(
        "DELETE FROM core_block_spends WHERE wallet_id = ?1",
        params![wallet_id.as_slice()],
    )?)
}

/// Delete the block spends in a block other than the one `chain` has at their height; returns how
/// many. A ChainLock exempts none: one captured on another branch is stale at any height. Without
/// a known header nothing shows that a block was replaced, and the row stays.
pub(crate) fn delete_off_chain(
    conn: &Connection,
    wallet_id: &WalletId,
    chain: &BTreeMap<u32, Option<BlockHash>>,
) -> Result<usize, WalletStorageError> {
    let mut delete = conn.prepare_cached(
        "DELETE FROM core_block_spends \
         WHERE wallet_id = ?1 AND height = ?2 AND block_hash <> ?3",
    )?;
    let mut deleted = 0;
    for (height, hash) in chain {
        if let Some(hash) = hash {
            let hash: &[u8] = hash.as_ref();
            deleted += delete.execute(params![wallet_id.as_slice(), height, hash])?;
        }
    }
    Ok(deleted)
}

/// Whether the wallet's block spends from before the table were recovered.
pub(crate) fn migration_done(
    conn: &Connection,
    wallet_id: &WalletId,
) -> Result<bool, WalletStorageError> {
    Ok(conn
        .prepare_cached("SELECT 1 FROM core_block_spends_migrated WHERE wallet_id = ?1")?
        .exists(params![wallet_id.as_slice()])?)
}

/// Mark the wallet's block spends from before the table recovered.
pub(crate) fn mark_migration_done(
    conn: &Connection,
    wallet_id: &WalletId,
) -> Result<(), WalletStorageError> {
    conn.execute(
        "INSERT OR IGNORE INTO core_block_spends_migrated (wallet_id) VALUES (?1)",
        params![wallet_id.as_slice()],
    )?;
    Ok(())
}
