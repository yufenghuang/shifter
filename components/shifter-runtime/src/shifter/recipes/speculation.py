"""Speculative rounds of a target program as the scheduler drives them: propose, verify, commit. For any backend and model.

The program drafts and verifies windows of sequence slots (`draft_batch`, `verify_batch`, `commit_batch`, `abort`; optional faster
combinations are looked up by name). Its scores are FP32 rows on the host, or, if the execution sets ``device_scores``, a buffer
from ``backend._score_buffer(rows)`` that this module only passes on: it has ``data_ptr()``, ``view(*shape)`` and
``prefix(*shape)``. Calls that need a device's streams or its own drafter belong to that backend's subclass
(`shifter.recipes.types.cuda.speculation`), which overrides `_draft_and_verify` and `_draft_and_verify_one`.
"""
from time import perf_counter

import numpy as np

from shifter.recipes.contracts import ExecutionBatch,OperationRefused,SpeculativeProposal,SpeculativeVerification
from shifter.recipes.proposals import Acceptance,Draft,trees_of


def _program(backend):
    """The program speculation drives: a backend may put a drafter adapter in front of its native program."""
    return getattr(backend, 'speculative_program', None) or backend.program


def device_candidates(sampler):
    """Whether the 32 best penalized scores of each row decide this request's sampling exactly."""
    check = getattr(sampler, 'device_candidates', None)
    return bool(callable(check) and check(32))


class SerialSpeculation:
    """Admit native proposal sessions that verify and commit one sequence at a time."""
    def __init__(self,backend,depth,*,method="mtp",external=None):
        self.method = method
        self.external = external        # ExternalVerification: the rounds `verify_given` takes, None if it takes none
        self.backend=backend;self.depth=depth;self.capacity=int(getattr(backend.resources,'capacity',1));self._admitted=set();self.statistics=dict(rounds=0,drafted=0,accepted=0)
    def admit(self,slot,mode):
        with self.backend._lock:
            if mode!='default' or slot not in self.backend.resources._live or slot in self._admitted or len(self._admitted)>=self.capacity:
                raise ValueError('invalid speculative state lease')
            self._admitted.add(slot)
            return SpeculationSession(self,slot)
    def _draft_and_verify_one(self,session,count):
        """Draft and verify in one native call: (tokens, scores), or None if this backend has no such call."""
        return None


class OverlappedRound:
    """One verification round whose windows run on the other stage's worker (see `BatchedSpeculation.begin_round`)."""
    __slots__ = ("sessions", "proposals", "scores", "future")

    def __init__(self, sessions, proposals, scores, future):
        self.sessions, self.proposals, self.scores, self.future = sessions, proposals, scores, future


class BatchedSpeculation(SerialSpeculation):
    width_rule = None       # proposals.SharedWidth, for a method that leaves the width of a shared round to the engine

    def _adapt(self, sessions, counts):
        """The proposals of the next round: sequences that share it take the one width, or no draft, that commits most for its cost.
        A subclass may choose otherwise."""
        if self.width_rule is None or len(sessions) < 2 or not counts[0]:
            return counts
        for session in sessions:
            if session.acceptance is None:
                session.acceptance = Acceptance(self.depth, self._typical_acceptance)
        return (self.width_rule.plan([session.acceptance.curve() for session in sessions], counts[0]),) * len(counts)

    _typical_acceptance = None      # over all sequences: what a new one starts from

    def _observe(self, sessions, verifications, decisions):
        if self.width_rule is None:
            return
        if self._typical_acceptance is None:
            self._typical_acceptance = Acceptance(self.depth)
        for session, verification, decision in zip(sessions, verifications, decisions):
            drafted = len(verification.proposal.tokens)
            if decision is None or not drafted or not decision[2]:      # a finished answer cuts its window short
                continue
            for seen in (session.acceptance, self._typical_acceptance):
                if seen is not None:
                    seen.observe(drafted, decision[1])

    @property
    def supports_overlapped_rounds(self):
        program = _program(self.backend)
        return bool((getattr(self.backend, 'device_scores', False) or getattr(program, 'host_scores', False))
                    and getattr(program, 'overlapped', False)
                    and callable(getattr(program, 'verify_async', None))
                    and callable(getattr(program, 'commit_overlapped', None)))

    @property
    def overlap_cohorts(self):
        return int(getattr(_program(self.backend), 'overlap_cohorts', 2))

    def begin_round(self, sessions, pending, counts, samplers):
        """First half of `propose_verify_batch` for overlapped rounds: draft on this stage, queue the verification windows
        on the other stage's worker and return without waiting for them. `finish_round` waits. Rounds of disjoint
        sequences may be in flight together; each must be finished, then committed with `commit_round`."""
        del samplers
        with self.backend._lock:
            sessions=self._validate_batch(sessions);pending=tuple(pending);counts=tuple(counts)
            if len(pending)!=len(sessions) or len(counts)!=len(sessions) or len(set(counts))!=1:
                raise ValueError('invalid batched proposal windows')
            for session,token in zip(sessions,pending):
                if token!=session.pending or session.proposal is not None or session.verification is not None:
                    raise ValueError('invalid batched proposal lifecycle')
            count=self._adapt(sessions,counts)[0]
            if self.width_rule is not None:count=max(count,1)        # an overlapped round always carries a draft
            if type(count) is not int or not 0<count<=self.depth:raise ValueError('invalid proposal depth')
            slots=[s.slot for s in sessions]
            later=getattr(_program(self.backend),'draft_verify_async',None)
            if callable(later) and getattr(_program(self.backend),'drafts_concurrently',False):
                # The drafter's worker drafts and queues the windows; finish_round collects the proposals.
                scores=self.backend._score_buffer(len(sessions)*(count+1))
                return OverlappedRound(sessions,None,scores,later(slots,list(pending),count,scores.data_ptr()))
            drafts=_program(self.backend).draft_batch(slots,list(pending),count,overlapped=True)
            # A drafter may verify a shorter window than asked (DFlash2's window policy); the round's windows are uniform.
            count=len(drafts[0])
            if count<1 or any(len(tokens)!=count for tokens in drafts):raise ValueError('drafter returned uneven windows')
            proposals=[]
            for session,tokens in zip(sessions,drafts):
                session.proposal=SpeculativeProposal(tuple(tokens),state=session,tree=getattr(tokens,'tree',()))
                proposals.append(session.proposal)
                self.statistics['drafted']+=len(tokens)
            width=count+1
            ids=[[session.pending,*proposal.tokens] for session,proposal in zip(sessions,proposals)]
            if not getattr(self.backend,'device_scores',False):     # the last stage writes FP32 rows to host memory
                future=_program(self.backend).verify_async(slots,ids,None,**trees_of(proposals))
                return OverlappedRound(sessions,tuple(proposals),future.scores.reshape(len(sessions),width,-1),future)
            scores=self.backend._score_buffer(len(sessions)*width)
            future=_program(self.backend).verify_async(slots,ids,scores.data_ptr(),**trees_of(proposals))
            return OverlappedRound(sessions,tuple(proposals),scores.view(len(sessions),width,self.backend.vocabulary),future)

    def finish_round(self, handle):
        """Wait until the windows of the round ran and their scores were handed to the consumer stage."""
        if handle.proposals is None:
            drafts,queued=handle.future.result()
            queued.result()
            with self.backend._lock:
                proposals=[]
                for session,tokens in zip(handle.sessions,drafts):
                    session.proposal=SpeculativeProposal(tuple(tokens),state=session,tree=getattr(tokens,'tree',()))
                    proposals.append(session.proposal)
                    self.statistics['drafted']+=len(tokens)
                width=len(drafts[0])+1
                scores=handle.scores.prefix(len(handle.sessions),width,self.backend.vocabulary)
                return tuple(proposals),self._complete_verification(handle.sessions,tuple(proposals),scores)
        handle.future.result()
        return handle.proposals,self._complete_verification(handle.sessions,handle.proposals,handle.scores)

    def commit_round(self, sessions, verifications, decisions):
        """`commit_batch` for an overlapped round: the consumer stage commits now, the producer stage rolls back its
        rejected rows before it verifies those sequences again. Returns what tells when every stage has committed
        (``done``, ``result``); no token of the round may be delivered before that."""
        return self._commit_decisions(sessions,verifications,decisions,_program(self.backend).commit_overlapped)

    def abandon_rounds(self):
        """A round failed: release what waits for the commit of an earlier round, so the queued work can drain."""
        _program(self.backend).abandon_overlapped()

    def flush_rounds(self):
        """Complete everything queued on the producer stage (before a sequence is released or another kind of work runs)."""
        _program(self.backend).flush_overlapped()

    def _validate_batch(self,sessions):
        sessions=tuple(sessions)
        if not sessions or len(sessions)>self.capacity or len({s.slot for s in sessions})!=len(sessions):
            raise ValueError('invalid speculative batch geometry')
        for session in sessions:
            session._open()
            if session.owner is not self or session.slot not in self._admitted:
                raise ValueError('speculative batch mixes preparations or leases')
        return sessions
    def verify_batch(self,sessions,proposals):
        with self.backend._lock:
            sessions=self._validate_batch(sessions);proposals=tuple(proposals)
            if len(proposals)!=len(sessions):raise ValueError('proposal batch size differs')
            widths={len(p.tokens)+1 for p in proposals}
            if len(widths)!=1:raise ValueError('speculative batch windows differ')
            width=widths.pop()
            for session,proposal in zip(sessions,proposals):
                if proposal is not session.proposal or session.verification is not None:
                    raise ValueError('invalid batched verification lifecycle')
            ids=[[session.pending,*proposal.tokens] for session,proposal in zip(sessions,proposals)]
            trees=trees_of(proposals)
            if getattr(self.backend,'device_scores',False):
                scores=self.backend._score_buffer(len(sessions)*width)
                _program(self.backend).verify_batch([s.slot for s in sessions],ids,scores.data_ptr(),**trees)
                scores=scores.view(len(sessions),width,self.backend.vocabulary)
            else:
                scores,_=_program(self.backend).verify_batch([s.slot for s in sessions],ids,**trees)
                scores=scores.reshape(len(sessions),width,self.backend.vocabulary)
            return self._complete_verification(sessions,proposals,scores)
    def _complete_verification(self,sessions,proposals,scores,winners=None):
        results=[]
        for row,(session,proposal) in enumerate(zip(sessions,proposals)):
            logits = scores[row] if scores is not None else None
            greedy = None
            if winners is not None:
                greedy = tuple(winners[row])
            elif not getattr(self.backend, 'device_scores', False) and not hasattr(logits, 'ids'):
                greedy = logits.argmax(-1).astype(np.int32)
            session.verification=SpeculativeVerification(proposal,logits,state=session,greedy_tokens=greedy)
            results.append(session.verification)
        return tuple(results)
    def propose_verify_batch(self,sessions,pending,counts,samplers,given=None):
        """`given`: the tokens to verify for each session, in place of drafts."""
        with self.backend._lock:
            sessions=self._validate_batch(sessions);pending=tuple(pending);counts=tuple(counts)
            if len(pending)!=len(sessions) or len(counts)!=len(sessions) or len(set(counts))!=1:
                raise ValueError('invalid batched proposal windows')
            if given is None:counts=self._adapt(sessions,counts)
            count=counts[0]
            if type(count) is not int or not (0<=count<=self.depth or given is not None):raise ValueError('invalid proposal depth')
            for session,token in zip(sessions,pending):
                if token!=session.pending or session.proposal is not None or session.verification is not None:
                    raise ValueError('invalid batched proposal lifecycle')
            combined=getattr(_program(self.backend),'propose_verify_batch',None)
            scores = winners = None
            drafts = {} if given is None else {'drafts': [Draft(tokens,getattr(tokens,'tree',())) for tokens in given]}
            greedy = getattr(_program(self.backend), 'propose_verify_greedy_batch', None)
            sampled = getattr(_program(self.backend), 'propose_verify_sampled_batch', None)
            if (callable(greedy) and samplers is not None and len(samplers) == len(sessions) and
                    all(getattr(sampler, 'can_reuse_argmax', False) for sampler in samplers)):
                drafts, winners = greedy([s.slot for s in sessions], list(pending), count, **drafts)
            elif (callable(sampled) and samplers is not None and len(samplers) == len(sessions) and
                    all(device_candidates(sampler) for sampler in samplers)):
                # The device keeps each row's best penalized scores; the host draws from those candidates.
                penalties = [(float(s.policy.presence_penalty), float(s.policy.frequency_penalty)) for s in samplers]
                drafts, scores = sampled([s.slot for s in sessions], list(pending), count, penalties, **drafts)
            elif given is not None:
                drafts = drafts['drafts']
            elif callable(combined):
                drafts,scores=self._draft_and_verify(combined,[s.slot for s in sessions],list(pending),count)
            else:
                drafts=_program(self.backend).draft_batch([s.slot for s in sessions],list(pending),count)
            proposals=[]
            for session,tokens in zip(sessions,drafts):
                session.proposal=SpeculativeProposal(tuple(tokens),state=session,tree=getattr(tokens,'tree',()))
                proposals.append(session.proposal)
                self.statistics['drafted']+=len(tokens)
            checks = (self.verify_batch(sessions, proposals) if scores is None and winners is None else
                      self._complete_verification(sessions, proposals, scores, winners))
            return tuple(proposals),checks

    def _draft_and_verify(self,combined,slots,pending,count):
        """One native call for the whole round: the drafts, and the scores [sequence][row][vocabulary]."""
        drafts,(scores,_)=combined(slots,pending,count)
        return drafts,scores.reshape(len(slots),count+1,self.backend.vocabulary)

    def commit_batch(self,sessions,verifications,decisions):
        self._commit_decisions(sessions,verifications,decisions,_program(self.backend).commit_batch)
    def _commit_decisions(self,sessions,verifications,decisions,commit):
        with self.backend._lock:
            sessions=self._validate_batch(sessions)
            if len(verifications)!=len(sessions) or len(decisions)!=len(sessions):
                raise ValueError('commit batch size differs')
            counts,paths=[],[]
            for session,verification,decision in zip(sessions,verifications,decisions):
                if verification is not session.verification:raise ValueError('invalid batched commit lifecycle')
                if decision is None:counts.append(0);paths.append(None);continue
                tokens,accepted,continuing=decision
                paths.append(session._validate_commit(verification,tokens,accepted))
                counts.append(len(tokens))
            self._observe(sessions,verifications,decisions)
            completion=commit([s.slot for s in sessions],counts,**({'paths':paths} if any(paths) else {}))
            for session,decision in zip(sessions,decisions):
                if decision is None:
                    session.pending=None;session.proposal=None;session.verification=None
                else:session._adopt_commit(*decision)
            return completion


class AdaptiveDepthSpeculation(BatchedSpeculation):
    """Choose the draft length from measured token throughput for each batch size.

    ``trial_depths``: the draft lengths worth comparing, which the recipe declares; without them the depth stays as it is."""

    BLOCK, PERIOD = 16, 256         # rounds of one trial, and between the starts of two series of trials

    def __init__(self, backend, depth, *, adaptive_depth, trial_depths=(), **options):
        super().__init__(backend, depth, **options)
        self._trial_depths = tuple(sorted(set(trial_depths)))
        if self._trial_depths and (self._trial_depths[0] < 1 or self.BLOCK * len(self._trial_depths) >= self.PERIOD):
            raise ValueError("invalid draft lengths to compare")
        self._adaptive_depth = adaptive_depth and len(self._trial_depths) > 1 and self._trial_depths[-1] == depth
        # Rounds of disjoint sequences can be in flight together: each batch is keyed by its first slot.
        self._rounds = {}
        self._measurements = [
            {length: [0., 0.] for length in self._trial_depths} for _ in range(self.capacity + 1)
        ]
        self._trials = [0] * (self.capacity + 1)

    def _adapt(self, sessions, counts):
        if self.width_rule is not None:
            return super()._adapt(sessions, counts)
        key = sessions[0].slot
        self._rounds.pop(key, None)
        rows = len(sessions)
        if self._adaptive_depth and 2 <= rows <= self.capacity and tuple(counts) == (self.depth,) * rows:
            # Sample both widths in short blocks. Recheck occasionally so the
            # policy can respond to changing acceptance and context lengths.
            trial = self._trials[rows] % self.PERIOD
            measurements = self._measurements[rows]
            if trial < self.BLOCK * len(self._trial_depths):
                width = self._trial_depths[-1 - trial // self.BLOCK]
            else:
                width = max(self._trial_depths, key=lambda length: measurements[length][0] /
                            measurements[length][1] if measurements[length][1] else 0.)
            self._trials[rows] += 1
            self._rounds[key] = rows, width, perf_counter(), trial
            counts = (width,) * rows
        return counts

    def commit_batch(self, sessions, verifications, decisions):
        super().commit_batch(sessions, verifications, decisions)
        self._record(sessions, decisions)

    def commit_round(self, sessions, verifications, decisions):
        completion = super().commit_round(sessions, verifications, decisions)
        self._record(sessions, decisions)
        return completion

    def _record(self, sessions, decisions):
        current = self._rounds.pop(sessions[0].slot, None)
        if current is None or any(decision is None for decision in decisions):
            return
        rows, width, started, trial = current
        if trial < self.BLOCK * len(self._trial_depths) and trial % self.BLOCK < 2:
            return  # Ignore lazy graph creation at the start of each sample block.
        tokens, elapsed = self._measurements[rows][width]
        self._measurements[rows][width] = [
            .98 * tokens + sum(len(decision[0]) for decision in decisions),
            .98 * elapsed + perf_counter() - started,
        ]


class SpeculationSession:
    def __init__(self,owner,slot):
        self.owner=owner;self.backend=owner.backend;self.slot=slot
        self.depth=owner.depth;self.vocabulary=self.backend.vocabulary
        self.closed=False;self.pending=None;self.proposal=None;self.verification=None
        self.acceptance=None        # proposals.Acceptance, where the engine chooses the width
    def _open(self):
        if self.closed or self.backend.closed:raise RuntimeError('speculative session is closed')
    def prefill_chunk(self,tokens,start,final):
        with self.backend._lock:
            self._open()
            if self.pending is not None or self.proposal is not None:raise ValueError('prefill after decoding began')
            count=len(tokens);out=np.zeros(count,np.int8)
            if not count:raise ValueError('prefill requires tokens')
            out[-1]=bool(final)
            r=self.backend.execute_batch(ExecutionBatch(np.asarray(tokens,np.int32),np.arange(start,start+count,dtype=np.int32),np.full(count,self.slot,np.int32),out),mode='default')
            return r.scores[-1] if final else None
    def prefill(self,tokens):
        if not tokens:raise ValueError('prefill requires tokens')
        width=self.backend.resources.batch_size
        scores=None
        for start in range(0,len(tokens),width):
            part=tokens[start:start+width]
            scores=self.prefill_chunk(part,start,start+len(part)==len(tokens))
        return scores
    def accept_initial(self,token):
        with self.backend._lock:
            self._open()
            if self.pending is not None or not 0<=int(token)<self.vocabulary:raise ValueError('invalid initial token')
            self.pending=int(token)
    def propose(self,pending,count,sampler,given=None):
        # Native proposal head is deterministic; the runtime applies target sampling.
        del sampler
        with self.backend._lock:
            self._open()
            if pending!=self.pending or self.proposal is not None:raise ValueError('invalid proposal lifecycle')
            tokens=_program(self.backend).draft(self.slot,int(pending),int(count)) if given is None else given
            self.owner.statistics['drafted']+=len(tokens)
            self.proposal=SpeculativeProposal(tuple(tokens),state=self,tree=getattr(tokens,'tree',()))
            return self.proposal
    def verify(self,proposal):
        with self.backend._lock:
            self._open()
            if proposal is not self.proposal or self.verification is not None:raise ValueError('invalid verification lifecycle')
            tree={'tree':proposal.tree} if proposal.tree else {}
            if getattr(self.backend,'device_scores',False):
                scores=self.backend._score_buffer(len(proposal.tokens)+1)
                _program(self.backend).verify(self.slot,[self.pending,*proposal.tokens],scores.data_ptr(),**tree)
                greedy=None
            else:
                scores,_=_program(self.backend).verify(self.slot,[self.pending,*proposal.tokens],**tree)
                greedy=scores.argmax(axis=-1).astype(np.int32)
            self.verification=SpeculativeVerification(proposal,scores,state=self,greedy_tokens=greedy)
            return self.verification
    def propose_verify(self,pending,count,sampler):
        with self.backend._lock:
            self._open()
            if pending!=self.pending or self.proposal is not None or self.verification is not None:
                raise ValueError('invalid proposal lifecycle')
            native=self.owner._draft_and_verify_one(self,int(count))
            if native is not None:
                tokens,scores=native
                self.owner.statistics['drafted']+=len(tokens)
                self.proposal=SpeculativeProposal(tuple(tokens),state=self)
                self.verification=SpeculativeVerification(self.proposal,scores,state=self,greedy_tokens=None)
                return self.proposal,self.verification
        program=_program(self.backend)
        if (callable(getattr(program,'propose_verify_batch',None)) or
                callable(getattr(program,'propose_verify_sampled_batch',None)) or
                callable(getattr(program,'propose_verify_greedy_batch',None))):
            proposals,checks=self.owner.propose_verify_batch((self,),(pending,),(count,),(sampler,))
            return proposals[0],checks[0]
        proposal=self.propose(pending,count,sampler)
        return proposal,self.verify(proposal)
    def draft(self,pending,count,sampler):
        """Drafts alone, for `verify_given` to verify, or something else in their place."""
        del sampler
        with self.backend._lock:
            self._open()
            if pending!=self.pending or self.proposal is not None:raise ValueError('invalid proposal lifecycle')
            return _program(self.backend).draft(self.slot,int(pending),int(count))
    def verify_given(self,pending,tokens,sampler):
        """A round whose tokens come from elsewhere, such as a copy of earlier text. The drafter catches up when it drafts again."""
        rows,external=len(tokens)+1,self.owner.external
        able=external.rows(getattr(sampler,'can_reuse_argmax',False)) if external is not None else ()
        if rows<2 or (rows>self.depth+1 and rows not in able):       # refused before the target runs anything
            raise OperationRefused(f"this target cannot verify {rows} rows of supplied tokens; it takes {list(able) or f'up to {self.depth+1}'}")
        program=_program(self.backend)
        if any(callable(getattr(program,f'propose_verify_{kind}_batch',None)) for kind in ('sampled','greedy')):
            proposals,checks=self.owner.propose_verify_batch((self,),(pending,),(len(tokens),),(sampler,),given=(tokens,))
            return proposals[0],checks[0]
        proposal=self.propose(pending,len(tokens),sampler,given=tokens)
        return proposal,self.verify(proposal)
    def _validate_commit(self,verification,tokens,accepted):
        self._open()
        if verification is not self.verification or not tokens or not 0<=accepted<=min(len(tokens),len(self.proposal.tokens)):
            raise ValueError('invalid commit lifecycle')
        rows=self.proposal.path(tokens[:accepted])
        if any(not 0<=int(t)<self.vocabulary for t in tokens):raise ValueError('commit token outside vocabulary')
        # The rows to keep, where they are not the first ones of the window.
        return rows[:len(tokens)] if self.proposal.tree else None
    def _adopt_commit(self,tokens,accepted,continuing):
        self.owner.statistics['rounds']+=1;self.owner.statistics['accepted']+=accepted
        self.pending=int(tokens[-1]) if continuing else None
        self.proposal=None;self.verification=None
    def commit(self,verification,tokens,accepted,continuing):
        with self.backend._lock:
            path=self._validate_commit(verification,tokens,accepted)
            following=getattr(_program(self.backend),'expect_next',None)
            if following is not None and continuing:following(self.slot,tokens[-1])
            _program(self.backend).commit(self.slot,len(tokens),**({'path':path} if path else {}))
            self._adopt_commit(tokens,accepted,continuing)
    def begin_next(self,pending,count,sampler):
        """Start the round that `propose_verify` with these arguments will end, so that it runs while the caller publishes the last one.
        False where the program cannot, or the round needs the host's word first."""
        with self.backend._lock:
            self._open()
            begin=getattr(_program(self.backend),'begin_greedy_round',None)
            if begin is None or pending!=self.pending or self.proposal is not None or not getattr(sampler,'can_reuse_argmax',False):
                return False
            return bool(begin(self.slot,int(pending),int(count)))
    def close(self):
        with self.backend._lock:
            if self.closed:return
            if not self.backend.closed:_program(self.backend).abort(self.slot)
            self.closed=True;self.owner._admitted.discard(self.slot)
