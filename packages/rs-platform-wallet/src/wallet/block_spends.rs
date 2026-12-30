//! Which of the wallet's coins a processed block spent, kept until the event bridge stores it as
//! [`CoreChangeSet::block_spends`](crate::changeset::CoreChangeSet::block_spends).
//!
//! key-wallet notes such a spend in memory and forgets it once the block is final. When the wallet
//! keeps no record of the spender either, nothing is left to hold the coin spent.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Mutex, PoisonError};

use dashcore::{BlockHash, OutPoint, Transaction, Txid};
use key_wallet::managed_account::managed_account_trait::ManagedAccountTrait;
use key_wallet::transaction_checking::{BlockInfo, TransactionCheckResult};

use super::platform_wallet::PlatformWalletInfo;
use crate::changeset::BlockSpend;

#[derive(Debug, Default)]
pub(crate) struct BlockSpendCapture {
    /// Every outpoint the host restored a spent claim on. Only grows: key-wallet does not tell
    /// which claims it released, and one kept too long can only add a spend that did happen.
    restored_claims: BTreeSet<OutPoint>,
    /// The inputs of the unconfirmed records, read once for the block being processed. Within a
    /// block the live set only shrinks, so the snapshot never misses one.
    unconfirmed_inputs: Option<(BlockHash, BTreeSet<OutPoint>)>,
    /// A mutex so that the event bridge can drain it under the manager's read lock.
    pending: Mutex<PendingBlockSpends>,
}

#[derive(Debug, Default)]
struct PendingBlockSpends {
    queued: Vec<BlockSpend>,
    /// One entry per truncation whose `ChainTruncated` the bridge has not projected yet, oldest
    /// first: the spends captured after it and before the next.
    after_truncations: VecDeque<Vec<BlockSpend>>,
}

impl BlockSpendCapture {
    pub(super) fn forget_unconfirmed_inputs(&mut self) {
        self.unconfirmed_inputs = None;
    }

    /// The one way in, so that no spend misses the replay after a truncation. A spend is queued
    /// once: a ChainLock's sweep finds one again that its block's own pass captured.
    fn capture(
        &mut self,
        outpoints: impl IntoIterator<Item = OutPoint>,
        block: &BlockInfo,
        spender_txid: Txid,
    ) {
        let pending = self
            .pending
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for outpoint in outpoints {
            let spend = BlockSpend {
                outpoint,
                height: block.height(),
                block_hash: block.block_hash(),
                spender_txid,
            };
            let lists = [
                Some(&mut pending.queued),
                pending.after_truncations.back_mut(),
            ];
            for list in lists.into_iter().flatten() {
                if !list.contains(&spend) {
                    list.push(spend);
                }
            }
        }
    }

    /// Follow a truncation at `height` that succeeded.
    pub(super) fn truncate_above(&mut self, height: u32) {
        self.forget_unconfirmed_inputs();
        let pending = self
            .pending
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        pending.queued.retain(|spend| spend.height <= height);
        for after in &mut pending.after_truncations {
            after.retain(|spend| spend.height <= height);
        }
        pending.after_truncations.push_back(Vec::new());
    }
}

impl PlatformWalletInfo {
    /// Restore spent claims as
    /// [`ManagedWalletInfo::restore_spent_outpoints`](key_wallet::wallet::ManagedWalletInfo::restore_spent_outpoints)
    /// does, and remember the outpoints, so that a block spending one of them is captured as a
    /// [`BlockSpend`] although the wallet holds neither the coin nor its claimant's record.
    pub fn restore_spent_outpoints(
        &mut self,
        outpoints: &[(OutPoint, Option<Txid>)],
    ) -> Vec<OutPoint> {
        self.block_spends
            .restored_claims
            .extend(outpoints.iter().map(|(outpoint, _)| *outpoint));
        self.core_wallet.restore_spent_outpoints(outpoints)
    }

    /// Take every captured block spend not drained yet, in capture order.
    pub fn drain_block_spends(&self) -> Vec<BlockSpend> {
        let mut pending = self
            .block_spends
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut pending.queued)
    }

    /// The spends to store again after the oldest unprojected truncation: every one captured after
    /// it that no later truncation dropped. An event projected late, or the host, may have stored
    /// them before the truncation deletes them. To be called once per projected `ChainTruncated`.
    pub(crate) fn take_truncation_replay(&self) -> Vec<BlockSpend> {
        let mut pending = self
            .block_spends
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(oldest) = pending.after_truncations.pop_front() else {
            return Vec::new();
        };
        oldest
            .into_iter()
            .chain(pending.after_truncations.iter().flatten().copied())
            .collect()
    }

    /// The inputs of `tx`, mined in `block`, that the wallet holds, spends in an unconfirmed record
    /// or has a restored claim on. To be read before the transaction is checked, which may remove
    /// the coin or the record.
    pub(super) fn tracked_inputs(&mut self, tx: &Transaction, block: &BlockInfo) -> Vec<OutPoint> {
        let hash = block.block_hash();
        let unconfirmed = match self.block_spends.unconfirmed_inputs.take() {
            Some((read_for, inputs)) if read_for == hash => inputs,
            _ => self.unconfirmed_record_inputs(),
        };
        let accounts = self.core_wallet.accounts.all_accounts();
        let tracked = tx
            .input
            .iter()
            .map(|input| input.previous_output)
            .filter(|outpoint| {
                unconfirmed.contains(outpoint)
                    || self.block_spends.restored_claims.contains(outpoint)
                    || accounts
                        .iter()
                        .filter_map(|account| account.as_funds())
                        .any(|funds| funds.utxos.contains_key(outpoint))
            })
            .collect();
        self.block_spends.unconfirmed_inputs = Some((hash, unconfirmed));
        tracked
    }

    /// Queue a block spend of each of the `tracked` inputs of `tx`, of each input its records name
    /// as the wallet's, and of every input when it beat a transaction of the wallet. An output of a
    /// beaten transaction is nobody's coin.
    pub(super) fn capture_block_spends(
        &mut self,
        tx: &Transaction,
        block: &BlockInfo,
        tracked: Vec<OutPoint>,
        result: &TransactionCheckResult,
    ) {
        let txid = tx.txid();
        let recorded = result
            .new_records
            .iter()
            .chain(&result.updated_records)
            .filter(|record| record.txid == txid)
            .flat_map(|record| &record.input_details)
            .filter_map(|detail| tx.input.get(detail.index as usize))
            .map(|input| input.previous_output);
        let tracked = tracked.into_iter().chain(recorded).collect();
        self.capture_swept_block_spends(tx, block, tracked, &result.swept_transactions);
    }

    /// Queue a block spend of each of the `tracked` inputs of `tx`, and of every input when it beat
    /// the wallet's transactions `swept`. An output of a beaten transaction is nobody's coin.
    pub(super) fn capture_swept_block_spends(
        &mut self,
        tx: &Transaction,
        block: &BlockInfo,
        tracked: Vec<OutPoint>,
        swept: &[Txid],
    ) {
        let mut spent = BTreeSet::from_iter(tracked);
        if !swept.is_empty() {
            spent.extend(tx.input.iter().map(|input| input.previous_output));
        }
        spent.retain(|outpoint| !swept.contains(&outpoint.txid));
        self.block_spends.capture(spent, block, tx.txid());
    }

    /// The outpoints the wallet's unconfirmed records spend, InstantSend-locked ones included.
    pub(crate) fn unconfirmed_record_inputs(&self) -> BTreeSet<OutPoint> {
        self.core_wallet
            .accounts
            .all_accounts()
            .into_iter()
            .filter_map(|account| account.as_funds())
            .flat_map(|funds| funds.transactions().values())
            .filter(|record| !record.is_confirmed())
            .flat_map(|record| &record.transaction.input)
            .map(|input| input.previous_output)
            .collect()
    }
}
