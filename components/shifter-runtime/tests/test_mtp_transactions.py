"""Speculative protocol checks independent of model arithmetic and CUDA."""
from types import SimpleNamespace
from threading import RLock
import numpy as np
import pytest
from shifter.recipes.shifter.qwen3_5.mtp import MtpExecution

class Program:
    def __init__(self):self.calls=[]
    def draft(self,slot,pending,count):self.calls.append(('draft',slot,pending,count));return [2,3,4][:count]
    def verify(self,slot,ids):self.calls.append(('verify',slot,ids));return np.zeros((len(ids),8),np.float32),0.
    def commit(self,slot,count):self.calls.append(('commit',slot,count))
    def abort(self,slot):self.calls.append(('abort',slot))

@pytest.fixture
def admitted():
    backend=SimpleNamespace(_lock=RLock(),closed=False,vocabulary=8,program=Program(),resources=SimpleNamespace(_live={0}))
    execution=MtpExecution(backend,3)
    session=execution.admit(0,'default');session.accept_initial(1)
    return execution,session,backend.program

def test_verification_cannot_be_committed_twice(admitted):
    execution,s,p=admitted
    proposal=s.propose(1,3,None);verification=s.verify(proposal)
    s.commit(verification,[2,6],1,True)
    assert p.calls[-1]==('commit',0,2)
    with pytest.raises(ValueError):s.commit(verification,[2,6],1,True)
    assert s.pending==6
    s.close();s.close()
    assert not execution._admitted
    assert p.calls.count(('abort',0))==1

def test_invalid_accepted_prefix_does_not_enter_native_commit(admitted):
    _,s,p=admitted;v=s.verify(s.propose(1,2,None))
    with pytest.raises(ValueError):s.commit(v,[7,3],1,True)
    assert not any(call[0]=='commit' for call in p.calls)
    s.close()

def test_cancellation_abandons_pending_verification(admitted):
    execution,s,p=admitted;s.verify(s.propose(1,3,None));s.close()
    assert p.calls[-1]==('abort',0)
    assert not execution._admitted
    with pytest.raises(RuntimeError):s.propose(1,1,None)

def test_admission_requires_exclusive_live_lease(admitted):
    e,s,p=admitted
    with pytest.raises(ValueError):e.admit(0,'default')
    with pytest.raises(ValueError):e.admit(1,'default')
    with pytest.raises(ValueError):e.admit(0,'other')
    s.close()


class BatchProgram(Program):
    def draft_batch(self, slots, pending, count, overlapped=False):
        self.calls.append(('draft_batch', tuple(slots), tuple(pending), count))
        return [[2, 3, 4][:count] for _ in slots]
    def commit_batch(self, slots, counts):
        self.calls.append(('commit_batch', tuple(slots), tuple(counts)))
    def verify_batch(self, slots, ids):
        self.calls.append(('verify_batch', tuple(slots), ids))
        return np.zeros((len(slots)*len(ids[0]), 8), np.float32), 0.


def batch_sessions():
    backend=SimpleNamespace(_lock=RLock(),closed=False,vocabulary=8,program=BatchProgram(),
                            resources=SimpleNamespace(_live={0,1},capacity=2))
    owner=MtpExecution(backend,3)
    sessions=[owner.admit(slot,'default') for slot in (0,1)]
    for session in sessions:session.accept_initial(1)
    return owner,sessions,backend.program


def test_fused_batch_preserves_per_session_commits_and_cancellation():
    owner,sessions,program=batch_sessions()
    proposals,checks=owner.propose_verify_batch(sessions,[1,1],[3,3],[None,None])
    assert [call[0] for call in program.calls]==['draft_batch','verify_batch']
    assert owner.statistics['drafted']==6
    assert checks[0].proposal is proposals[0] and checks[1].proposal is proposals[1]
    sessions[0].close()
    sessions[1].commit(checks[1],[2,6],1,True)
    assert program.calls[-1]==('commit',1,2)
    assert sessions[1].pending==6
    assert owner._admitted=={1}
    sessions[1].close()


@pytest.mark.parametrize('pending,counts', [([1,7],[3,3]),([1,1],[3,2]),([1,1],[4,4])])
def test_invalid_batch_is_rejected_before_any_native_proposal(pending,counts):
    owner,sessions,program=batch_sessions()
    with pytest.raises(ValueError):owner.propose_verify_batch(sessions,pending,counts,[None,None])
    assert program.calls==[]
    assert all(session.proposal is None for session in sessions)
    for session in sessions:session.close()


def test_joint_commit_retains_independent_decisions_and_skips_cancelled_row():
    owner,sessions,program=batch_sessions()
    proposals,checks=owner.propose_verify_batch(sessions,[1,1],[3,3],[None,None])
    owner.commit_batch(sessions,checks,(([2,6],1,True),None))
    assert program.calls[-1]==('commit_batch',(0,1),(2,0))
    assert sessions[0].pending==6 and sessions[1].pending is None
    assert sessions[0].proposal is None and sessions[1].verification is None
    assert owner.statistics['rounds']==1 and owner.statistics['accepted']==1
    for session in sessions:session.close()


def test_joint_commit_validates_every_row_before_state_publication():
    owner,sessions,program=batch_sessions()
    proposals,checks=owner.propose_verify_batch(sessions,[1,1],[3,3],[None,None])
    before=list(program.calls)
    with pytest.raises(ValueError):owner.commit_batch(sessions,checks,(([2,6],1,True),([7,6],1,True)))
    assert program.calls==before
    assert all(session.verification is not None for session in sessions)
    for session in sessions:session.close()


class CombinedBatchProgram(BatchProgram):
    def propose_verify_batch(self, slots, pending, count, output=0):
        self.calls.append(('propose_verify_batch', tuple(slots), tuple(pending), count))
        drafts = [[2, 3, 4][:count] for _ in slots]
        return drafts, (np.zeros((len(slots)*(count+1), 8), np.float32), 0.)


@pytest.mark.parametrize('count', [0, 1, 2, 3])
def test_native_combined_handoff_does_not_verify_twice(count):
    owner, sessions, _ = batch_sessions()
    owner.backend.program = program = CombinedBatchProgram()
    proposals, checks = owner.propose_verify_batch(sessions, [1, 1], [count, count], [None, None])
    assert program.calls == [('propose_verify_batch', (0, 1), (1, 1), count)]
    assert [p.tokens for p in proposals] == [(2, 3, 4)[:count]] * 2
    assert all(check.scores.shape == (count+1, 8) for check in checks)
    owner.commit_batch(sessions, checks, (([6], 0, True), ([7], 0, True)))
    assert [s.pending for s in sessions] == [6, 7]
    for session in sessions:session.close()


def test_single_session_uses_the_same_combined_native_handoff(admitted):
    owner, session, _ = admitted
    owner.backend.program = program = CombinedBatchProgram()
    proposal, check = session.propose_verify(1, 3, None)
    assert program.calls == [('propose_verify_batch', (0,), (1,), 3)]
    assert proposal.tokens == (2, 3, 4)
    session.commit(check, [2, 6], 1, True)
    assert program.calls[-1] == ('commit', 0, 2)
    session.close()
