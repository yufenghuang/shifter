"""Native speculative-program adapter for the shared scheduler transaction."""
import numpy as np
from shifter.recipes.contracts import ExecutionBatch,SpeculativeProposal,SpeculativeVerification
from shifter.processing.cuda.scores import NativeScores

class SerialMtpExecution:
    """Admit native proposal sessions that verify and commit one sequence at a time."""
    def __init__(self,backend,depth,*,method="mtp"):
        self.method = method
        self.backend=backend;self.depth=depth;self.capacity=int(getattr(backend.resources,'capacity',1));self._admitted=set();self.statistics=dict(rounds=0,drafted=0,accepted=0)
    def admit(self,slot,mode):
        with self.backend._lock:
            if mode!='default' or slot not in self.backend.resources._live or slot in self._admitted or len(self._admitted)>=self.capacity:
                raise ValueError('invalid speculative state lease')
            self._admitted.add(slot)
            return MtpSession(self,slot)


class MtpExecution(SerialMtpExecution):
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
            if getattr(self.backend,'device_scores',False):
                scores=self.backend._score_buffer(len(sessions)*width)
                self.backend.program.verify_batch([s.slot for s in sessions],ids,scores.data_ptr())
                scores=scores.view(len(sessions),width,self.backend.vocabulary)
            else:
                scores,_=self.backend.program.verify_batch([s.slot for s in sessions],ids)
                scores=scores.reshape(len(sessions),width,self.backend.vocabulary)
            return self._complete_verification(sessions,proposals,scores)
    def _complete_verification(self,sessions,proposals,scores,winners=None):
        results=[]
        for row,(session,proposal) in enumerate(zip(sessions,proposals)):
            logits = scores[row] if scores is not None else None
            greedy = None
            if winners is not None:
                greedy = tuple(winners[row])
            elif not getattr(self.backend, 'device_scores', False):
                greedy = logits.argmax(-1).astype(np.int32)
            session.verification=SpeculativeVerification(proposal,logits,state=session,greedy_tokens=greedy)
            results.append(session.verification)
        return tuple(results)
    def propose_verify_batch(self,sessions,pending,counts,samplers):
        with self.backend._lock:
            sessions=self._validate_batch(sessions);pending=tuple(pending);counts=tuple(counts)
            if len(pending)!=len(sessions) or len(counts)!=len(sessions) or len(set(counts))!=1:
                raise ValueError('invalid batched proposal windows')
            count=counts[0]
            if type(count) is not int or not 0<=count<=self.depth:raise ValueError('invalid proposal depth')
            for session,token in zip(sessions,pending):
                if token!=session.pending or session.proposal is not None or session.verification is not None:
                    raise ValueError('invalid batched proposal lifecycle')
            combined=getattr(self.backend.program,'propose_verify_batch',None)
            scores = winners = None
            greedy = getattr(self.backend.program, 'propose_verify_greedy_batch', None)
            if (callable(greedy) and samplers is not None and len(samplers) == len(sessions) and
                    all(getattr(sampler, 'can_reuse_argmax', False) for sampler in samplers)):
                drafts, winners = greedy([s.slot for s in sessions], list(pending), count)
            elif callable(combined):
                width=count+1
                if getattr(self.backend,'device_scores',False):
                    scores=self.backend._score_buffer(len(sessions)*width)
                    stream = self.backend.score_consumer_stream(scores)
                    drafts,_=combined([s.slot for s in sessions],list(pending),count,scores.data_ptr(),stream)
                    scores=scores.view(len(sessions),width,self.backend.vocabulary)
                else:
                    drafts,(scores,_)=combined([s.slot for s in sessions],list(pending),count)
                    scores=scores.reshape(len(sessions),width,self.backend.vocabulary)
            else:
                drafts=self.backend.program.draft_batch([s.slot for s in sessions],list(pending),count)
            proposals=[]
            for session,tokens in zip(sessions,drafts):
                session.proposal=SpeculativeProposal(tuple(tokens),state=session)
                proposals.append(session.proposal)
                self.statistics['drafted']+=len(tokens)
            checks = (self.verify_batch(sessions, proposals) if scores is None and winners is None else
                      self._complete_verification(sessions, proposals, scores, winners))
            return tuple(proposals),checks

    def commit_batch(self,sessions,verifications,decisions):
        with self.backend._lock:
            sessions=self._validate_batch(sessions)
            if len(verifications)!=len(sessions) or len(decisions)!=len(sessions):
                raise ValueError('commit batch size differs')
            counts=[]
            for session,verification,decision in zip(sessions,verifications,decisions):
                if verification is not session.verification:raise ValueError('invalid batched commit lifecycle')
                if decision is None:counts.append(0);continue
                tokens,accepted,continuing=decision
                session._validate_commit(verification,tokens,accepted)
                counts.append(len(tokens))
            self.backend.program.commit_batch([s.slot for s in sessions],counts)
            for session,decision in zip(sessions,decisions):
                if decision is None:
                    session.pending=None;session.proposal=None;session.verification=None
                else:session._adopt_commit(*decision)

class MtpSession:
    def __init__(self,owner,slot):
        self.owner=owner;self.backend=owner.backend;self.slot=slot
        self.depth=owner.depth;self.vocabulary=self.backend.vocabulary
        self.closed=False;self.pending=None;self.proposal=None;self.verification=None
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
    def propose(self,pending,count,sampler):
        # Native proposal head is deterministic; the runtime applies target sampling.
        del sampler
        with self.backend._lock:
            self._open()
            if pending!=self.pending or self.proposal is not None:raise ValueError('invalid proposal lifecycle')
            tokens=self.backend.program.draft(self.slot,int(pending),int(count))
            self.owner.statistics['drafted']+=len(tokens)
            self.proposal=SpeculativeProposal(tuple(tokens),state=self)
            return self.proposal
    def verify(self,proposal):
        with self.backend._lock:
            self._open()
            if proposal is not self.proposal or self.verification is not None:raise ValueError('invalid verification lifecycle')
            if getattr(self.backend,'device_scores',False):
                scores=self.backend._score_buffer(len(proposal.tokens)+1)
                self.backend.program.verify(self.slot,[self.pending,*proposal.tokens],scores.data_ptr())
                greedy=None
            else:
                scores,_=self.backend.program.verify(self.slot,[self.pending,*proposal.tokens])
                greedy=scores.argmax(axis=-1).astype(np.int32)
            self.verification=SpeculativeVerification(proposal,scores,state=self,greedy_tokens=greedy)
            return self.verification
    def propose_verify(self,pending,count,sampler):
        if getattr(self.backend,'device_scores',False) and callable(getattr(self.backend.program,'draft_verify',None)):
            # One native call drafts and launches verification: no host round trip between them.
            with self.backend._lock:
                self._open()
                if pending!=self.pending or self.proposal is not None or self.verification is not None:
                    raise ValueError('invalid proposal lifecycle')
                storage=self.backend._score_buffer(int(count)+1)
                tokens=self.backend.program.draft_verify(self.slot,int(pending),int(count),storage.data_ptr())
                self.owner.statistics['drafted']+=len(tokens)
                self.proposal=SpeculativeProposal(tuple(tokens),state=self)
                scores=NativeScores(storage._lease,(len(tokens)+1,storage.shape[-1]),storage._offset)
                self.verification=SpeculativeVerification(self.proposal,scores,state=self,greedy_tokens=None)
                return self.proposal,self.verification
        if callable(getattr(self.backend.program,'propose_verify_batch',None)):
            proposals,checks=self.owner.propose_verify_batch((self,),(pending,),(count,),(sampler,))
            return proposals[0],checks[0]
        proposal=self.propose(pending,count,sampler)
        return proposal,self.verify(proposal)
    def _validate_commit(self,verification,tokens,accepted):
        self._open()
        if verification is not self.verification or not tokens or not 0<=accepted<=min(len(tokens),len(self.proposal.tokens)):
            raise ValueError('invalid commit lifecycle')
        if list(tokens[:accepted])!=list(self.proposal.tokens[:accepted]):raise ValueError('accepted tokens differ from proposal prefix')
        if any(not 0<=int(t)<self.vocabulary for t in tokens):raise ValueError('commit token outside vocabulary')
    def _adopt_commit(self,tokens,accepted,continuing):
        self.owner.statistics['rounds']+=1;self.owner.statistics['accepted']+=accepted
        self.pending=int(tokens[-1]) if continuing else None
        self.proposal=None;self.verification=None
    def commit(self,verification,tokens,accepted,continuing):
        with self.backend._lock:
            self._validate_commit(verification,tokens,accepted)
            self.backend.program.commit(self.slot,len(tokens))
            self._adopt_commit(tokens,accepted,continuing)
    def close(self):
        with self.backend._lock:
            if self.closed:return
            if not self.backend.closed:self.backend.program.abort(self.slot)
            self.closed=True;self.owner._admitted.discard(self.slot)
