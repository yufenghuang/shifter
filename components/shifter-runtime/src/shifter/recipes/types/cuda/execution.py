"""Prepared CUDA batch execution and recipe-owned state leases."""
from pathlib import Path
from threading import RLock
import json
from numbers import Integral
import numpy as np
from shifter.recipes.contracts import StepResult,BatchFailureScope
from shifter.processing.model import PreparedModelProcessor
from shifter.runtime.cleanup import attempt,or_return,raise_first
from shifter.kernels.cuda import prepared_projection_bindings

class SequenceResources:
    def __init__(self,program,capacity,context_size,batch_size):
        self.program=program;self.capacity=capacity;self.context_size=context_size;self.batch_size=batch_size
        self._live=set();self._lock=RLock()
    def reserve(self,count):
        if not isinstance(count,Integral) or isinstance(count,bool) or count < 0:
            raise ValueError('lease count must be a nonnegative integer')
        with self._lock:
            if count > self.capacity-len(self._live):
                return []
            result=[]
            with or_return(self._return,result):
                for _ in range(count):
                    s=self.program.reserve()
                    if s<0:
                        self._return(result)
                        return []
                    self._live.add(s);result.append(s)
            return result
    def _return(self,slots):
        """A slot whose release fails stays leased: what still runs in it is unknown."""
        errors=[]
        for s in list(slots):
            if attempt(errors,self.program.release,s):self._live.remove(s);slots.remove(s)
        raise_first(errors)
    def release(self,slots):
        slots=list(slots)
        with self._lock:
            if any(not isinstance(s,Integral) or isinstance(s,bool) for s in slots):
                raise ValueError('state slots must be integers')
            slots=list(map(int,slots))
            if len(set(slots)) != len(slots) or any(s not in self._live for s in slots):
                raise ValueError('invalid state lease')
            self._return(slots)
    def frontiers(self):
        with self._lock:return self.program.frontiers()
    def statistics(self):
        with self._lock:return dict(capacity=self.capacity,leased=len(self._live))

class CudaExecution:
    failure_scope=BatchFailureScope.PREPARATION
    mtp=None
    def __init__(self,plan,program,tokenizer_data,*,speculative_factory=None):
        from tokenizers import Tokenizer
        c=plan.configuration
        self.context_size=c['context_size'];self._lock=RLock();self.closed=False
        self.kv_dtype=c.get('kv_dtype','bf16');self.cuda_graphs=c['cuda_graphs'];self.output_capacity=c['output_capacity']
        self.vocabulary=c["vocabulary"]
        self.tokenizer=Tokenizer.from_str(tokenizer_data['tokenizer.json'].decode())
        self.tokenizer_config=json.loads(tokenizer_data['tokenizer_config.json'])
        generation=json.loads(tokenizer_data.get('generation_config.json',b'{}'))
        eos=generation.get('eos_token_id',[]);self.eos=set(eos if isinstance(eos,list) else [eos])
        self.chat_template=tokenizer_data.get('chat_template.jinja',b'').decode()
        from shifter.processing.templates import ChatTemplate
        self._chat=ChatTemplate(self.chat_template,self.tokenizer_config,
                                message_defaults=c.get('chat_message_defaults'))
        self.program=program
        self.vocabulary=self.program.public_vocabulary
        self.device_scores=True
        from shifter.processing.cuda.scores import NativeScorePool
        self._score_pool = NativeScorePool(c['device'], program.cuda_stream, self.vocabulary, getattr(program, '_allocation_budget', None))
        from shifter.processing.cuda.native_sampling import NativeSamplerPool
        self._sampler_pool = NativeSamplerPool(c['capacity'])
        self.resources=SequenceResources(self.program,c['capacity'],self.context_size,c['batch_size'])
        self.resources._lock=self._lock
        if c.get('mtp_depth',0):
            if speculative_factory is None:
                raise ValueError('speculative model program was not bound')
            self.mtp=speculative_factory(self,c['mtp_depth'])
    def _score_buffer(self, count):
        return self._score_pool.allocate(count)

    def score_consumer_stream(self, scores):
        return scores.producer_stream

    def create_sampler(self, policy):
        from shifter.processing.cuda.native_sampling import NativeGenerationSampler
        return NativeGenerationSampler(policy, self.cuda_graphs, getattr(self.program, "_allocation_budget", None),
                                       pool=self._sampler_pool)

    def tokenize(self,text):return self.tokenizer.encode(text,add_special_tokens=False).ids
    def detokenize(self,tokens):return self.tokenizer.decode(list(tokens),skip_special_tokens=False)
    def is_eos(self,token):return int(token) in self.eos
    def format_chat(self,messages,options):return self._chat.render(messages,options)
    def execute_batch(self,batch,*,mode):
        # Validate frontiers and leases under the same lock as the native state write.
        with self._lock:
            return self._execute_batch_locked(batch,mode=mode)
    def _execute_batch_locked(self,batch,*,mode):
        if self.closed:raise RuntimeError('execution is closed')
        if mode!='default':raise ValueError('unknown logical mode')
        arrays=[np.asarray(getattr(batch,n)) for n in ('tokens','positions','sequences','outputs')]
        if any(a.ndim!=1 for a in arrays) or len({a.size for a in arrays})!=1 or not arrays[0].size:raise ValueError('invalid batch geometry')
        tokens,positions,sequences,outputs=arrays
        if any(a.dtype.kind not in 'iub' for a in arrays):raise ValueError('batch values must be integers')
        if tokens.size == 1:
            token = int(tokens[0])
            if not 0 <= token < self.vocabulary:
                raise ValueError('token outside vocabulary')
            sequence, position = int(sequences[0]), int(positions[0])
            if sequence not in self.resources._live or self.resources.batch_size < 1:
                raise ValueError('batch outside prepared state capacity')
            if position != self.resources.frontiers()[sequence]:
                raise ValueError('batch must continue committed sequence frontier')
            if position >= self.context_size:
                raise ValueError('context capacity exceeded')
            rows = [0] if outputs[0] else []
            if len(rows) > self.output_capacity:
                raise ValueError('requested outputs exceed prepared output capacity')
            argmax = None
            if getattr(batch, "request_argmax", False) and getattr(batch, "token_mask", None) is None:
                argmax = getattr(self.program, "execute_with_argmax", None)
            greedy = None
            token_only = (argmax is not None and rows and not getattr(batch, "return_scores", True)
                          and getattr(self.program, "supports_token_only_greedy", False))
            values = None if token_only else self._score_buffer(len(rows))
            if argmax is not None and rows:
                index, elapsed = argmax(token, position, sequence, 0 if token_only else values.data_ptr())
                greedy = (index,)
            else:
                _, elapsed = self.program.execute([token], [position], sequence, rows, False, values.data_ptr())
            return StepResult(np.asarray(rows, dtype=np.int32), None, elapsed, values, greedy_tokens=greedy)
        if np.any(tokens<0) or np.any(tokens>=self.vocabulary):raise ValueError("token outside vocabulary")
        frontiers=self.resources.frontiers()
        groups=[]
        for seq in dict.fromkeys(map(int,sequences)):
            at=np.flatnonzero(sequences==seq)
            if seq not in self.resources._live or at.size>self.resources.batch_size:raise ValueError('batch outside prepared state capacity')
            if not np.array_equal(positions[at],np.arange(frontiers[seq],frontiers[seq]+len(at))):raise ValueError('batch must continue committed sequence frontier')
            if positions[at][-1]>=self.context_size:raise ValueError('context capacity exceeded')
            selected=np.flatnonzero(outputs[at])
            if selected.size>self.output_capacity:raise ValueError("requested outputs exceed prepared output capacity")
            groups.append((seq,at,selected))
        if (len(groups)>1 and self.mtp is None and
                all(len(at)==1 and len(selected)==1 for _,at,selected in groups)):
            values=self._score_buffer(len(groups))
            _,elapsed=self.program.execute_decode_batch(tokens.tolist(),positions.tolist(),
                                                        sequences.tolist(),values.data_ptr())
            return StepResult(np.arange(len(groups),dtype=np.int32),None,elapsed,values)
        rows=[];scores=[];seconds=0.
        with self._lock:
            for seq,at,selected in groups:
                values=self._score_buffer(selected.size)
                _,elapsed=self.program.execute(tokens[at].tolist(),positions[at].tolist(),seq,selected.tolist(),False,values.data_ptr())
                rows.extend(at[selected].tolist());scores.append(values);seconds+=elapsed
        order=np.argsort(rows);rows=np.asarray(rows,dtype=np.int32)[order]
        if rows.size:
            values = scores[0]
            if len(scores) > 1:
                views = [group[i] for group in scores for i in range(len(group))]
                values = tuple(views[i] for i in order)
        else:values=self._score_buffer(0)
        return StepResult(rows,None,seconds,values)
    def capabilities(self,mode):
        return dict(sampling_backend="native",kv_cache_dtype=self.kv_dtype,prefill=True,decode=True,speculative=self.mtp is not None,cuda_graphs=self.cuda_graphs,complete_forward=True,sequence_capacity=self.resources.capacity,batched_decode=self.mtp is None,batched_mtp=self.mtp is not None)
    def component_bindings(self):
        return {'regions': dict(self.program.component_bindings()),
                'kernels': dict(self.program.kernel_bindings()),
                'prepared_projections': prepared_projection_bindings(self.program)}
    def speculative_statistics(self):return None if self.mtp is None else dict(self.mtp.statistics)
    def memory_statistics(self):return {**dict(self.program.memory()),'state_pool':self.resources.statistics()} if not self.closed else {}
    def close(self):
        with self._lock:
            if not self.closed:
                self._sampler_pool.close()
                self.program.close()
                self._score_pool.close()
                self.closed=True
