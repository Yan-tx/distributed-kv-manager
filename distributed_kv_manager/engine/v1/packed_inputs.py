"""One H2D submission for small synchronous Qwen2 decode/verification steps.

Install after cache initialization, before the first graph. All GPU views
keep stable addresses. The fallback still populates them via vLLM's normal
CpuGpuBuffer API. No views or copies of the KV payload are made here.
"""
import os
import numpy as np
import torch

MIRROR_MIN_BYTES = 1 << 20


def shape_for_step(step, batch, counts):
    """Require one committed input plus exactly the scheduled drafts per row."""
    if (step.scheduled_new_reqs or step.preempted_req_ids
            or batch.prev_sampled_token_ids is not None or batch.req_prompt_embeds
            or not 1 <= batch.num_reqs <= 32 or len(counts) != batch.num_reqs):
        return None
    drafts = step.scheduled_spec_decode_tokens
    starts = batch.num_computed_tokens_cpu[:batch.num_reqs]
    if (int(counts.sum()) != step.total_num_scheduled_tokens
            or len(batch.req_ids) != batch.num_reqs or not drafts.keys() <= set(batch.req_ids)):
        return None
    for i, key in enumerate(batch.req_ids):
        extra = drafts.get(key, ())
        pos = int(starts[i])
        if (not 1 <= counts[i] <= 17 or counts[i] != len(extra)+1
                or pos < 0 or pos+1 != batch.num_tokens_no_spec[i]
                or pos+counts[i] > batch.token_ids_cpu.shape[1]):
            return None
        if extra and batch.token_ids_cpu[i, pos+1:pos+counts[i]].tolist() != list(extra):
            return None
    return starts


def transfer_bytes(header, row_bytes, rows, capacity):
    # An omitted row can never be read by this synchronous step. On growth
    # or compaction every active row (including all page IDs) is sent again.
    if not 1 <= rows <= capacity or header < 0 or row_bytes <= 0:
        raise ValueError("invalid active table extent")
    return header + row_bytes * rows


def indices(starts, counts, block_ids):
    """Indices for a TP1, 16-token, full attention table in current batch order."""
    prefix = np.cumsum(counts, dtype=np.int32)
    rows = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    linear = np.arange(int(prefix[-1]), dtype=np.int32)
    offsets = linear - (prefix-counts)[rows]
    pos = starts[rows].astype(np.int64) + offsets
    slot = block_ids[rows, pos//16].astype(np.int64)*16 + pos%16
    return prefix, rows, linear, offsets, pos, slot


class PackedInputs:
    """One bounded, reusable, aligned slab. The scheduler owns all page IDs."""
    fields = ('input_ids','req_indices','query_pos','num_scheduled_tokens',
              'query_start_loc','discard_request_mask','num_accepted_tokens',
              'num_decode_draft_tokens')
    def __init__(self, runner, lease):
        self.r = r = runner
        self.original = r._prepare_inputs
        self.table = b = r.input_batch.block_table[0]
        if (r.use_async_scheduling or r.enable_prompt_embeds or r.uses_mrope
                or r.uses_xdrope_dim or r.lora_config
                or r.mamba_prev_last_scheduled_idx is not None or len(r.input_batch.block_table.block_tables)!=1
                or b.block_size!=16 or b.blocks_per_kv_block != 1 or b.cp_kv_cache_interleave_size!=1
                or b.dcp_world_size!=1 or b.pcp_world_size!=1
                or b.slot_mapping_mode.value!='token_to_kv_slot'
                or r.max_num_reqs>32 or r.max_num_tokens>65536):
            raise ValueError('unsupported packed decode configuration')
        self.verify = os.getenv('DKV_VERIFY_INPUTS')=='1'
        self.stats = lease.packed = dict(steps=0,draft_steps=0,checked=0,fallback=0,
                                         sent_bytes=0, omitted_bytes=0)
        # Keep the CPU mirrors managed by vLLM, so that the stock path,
        # sequence compaction and attention metadata see the same values.
        mapping = {k:(getattr(r,k),'gpu') for k in self.fields}
        mapping.update({k:(r,k) for k in ('positions','seq_lens','num_computed_tokens')})
        mapping.update(table=(b.block_table,'gpu'), slots=(b.slot_mapping,'gpu'))
        self.mapping=mapping
        layout={}
        end=0
        for k,(owner,attr) in mapping.items():
            t=getattr(owner,attr)
            if not t.is_cuda or not t.is_contiguous():
                raise ValueError('expected a contiguous GPU buffer')
            if k == "table":
                continue
            layout[k]=(end,t.shape,t.dtype,t.nbytes)
            end+=(t.nbytes+255)//256*256
        # One target plus at most 16 proposed tokens per live row.
        capacity = 17 * max(4, r.max_num_reqs)
        for k in ('logits','bonus','target','draft','cu_draft','cu_sample'):
            layout[k]=(end,(capacity,),torch.int32,4*capacity)
            end+=(4*capacity+255)//256*256
        # Keep the page table last, so one DMA copies the whole header and
        # only live rows without changing any CUDA graph address.
        table = b.block_table.gpu
        if table.ndim != 2 or table.dtype != torch.int32:
            raise ValueError("expected int32 block table")
        self.header = end
        self.row_bytes = table.stride(0)*table.element_size()
        layout["table"]=(end, table.shape, table.dtype, table.nbytes)
        end += (table.nbytes+255)//256*256
        self.host=torch.zeros(end,dtype=torch.uint8,pin_memory=True)
        self.device=torch.zeros(end,dtype=torch.uint8,device=r.device)
        # Keep the consumer in the contiguous H2D slab for small tables.
        # Only this class can write the separate, optional device snapshot.
        from . import token_scan
        self.scan = None
        self.shadow = None
        if table.nbytes >= MIRROR_MIN_BYTES and os.getenv('DKV_TABLE_MIRROR', '1') == '1':
            self.scan = token_scan.initialize()
            if self.scan is not None:
                try:
                    self.shadow = torch.empty_like(table)
                except torch.cuda.OutOfMemoryError:
                    self.scan = None
        self.known_rows = 0
        self.misses = self.cooldown = 0
        self.stats.update(mirror_hits=0,mirror_bytes=0,mirror_checked=0,
                          mirror_fills=0,mirror_bypass=0)
        self.a={}; self.g={}
        for k,(off,shape,dtype,size) in layout.items():
            self.a[k]=self.host[off:off+size].view(dtype).view(shape).numpy()
            self.g[k]=self.device[off:off+size].view(dtype).view(shape)
            if k in mapping:
                owner,attr=mapping[k]
                self.g[k].copy_(getattr(owner,attr))
                setattr(owner,attr,self.g[k])
        self.stats['bytes_per_step']=end
        self.ready=torch.cuda.Event()
        self.pending=False
        self.committed_rows=0

    def committed_table(self, table):
        # This mirror is valid only for the active synchronous submission.
        base = self.g['table']
        if (not self.committed_rows or table.shape != (self.committed_rows, base.shape[1])
                or table.dtype != base.dtype or table.device != base.device
                or table.data_ptr() != base.data_ptr() or table.stride() != base.stride()):
            return None
        view = self.a['table'][:self.committed_rows]
        view.flags.writeable = False
        return view

    def __call__(self, step, counts):
        self.committed_rows = 0
        r,b=self.r,self.table
        batch=r.input_batch
        starts=shape_for_step(step,batch,counts)
        if (starts is None or batch.block_table[0] is not b
                or any(getattr(obj,attr) is not self.g[k] for k,(obj,attr) in self.mapping.items())):
            self.stats['fallback']+=1
            return self.original(step,counts)
        n=len(counts)
        total=int(counts.sum())
        if np.any(starts+counts>b.num_blocks_per_row[:n]*16):
            raise RuntimeError('incomplete KV block table')
        if self.pending and not self.ready.query():
            self.ready.synchronize()
        a,g=self.a,self.g
        current = b.get_numpy_array()[:n]
        table = a['table'][:n]
        # A row move, append, partial overwrite or padded-column change
        # invalidates a hit. Compare all active bytes even on graph replay.
        eligible = (self.shadow is not None and n*self.row_bytes >= MIRROR_MIN_BYTES
                    and current.dtype==np.int32 and current.flags.c_contiguous)
        if self.cooldown:
            self.cooldown -= 1
            eligible = False
        reused = (eligible and n<=self.known_rows and self.scan.same_table(current, table))
        if eligible and self.known_rows and not reused:
            self.misses += 1
            if self.misses == 2:
                # Repeated churn: resume direct H2D and retry after eight steps.
                self.cooldown = 8
                eligible = False
        else:
            self.misses = 0
        if not reused:
            self.known_rows = 0
            table[:] = current
        cu,rows,linear,qpos,pos,slot=indices(starts,counts,a['table'])
        a['input_ids'][:total]=batch.token_ids_cpu[rows,pos]
        a['req_indices'][:total]=rows
        a['positions'][:total]=pos
        a['query_pos'][:total]=qpos
        a['slots'].fill(-1)
        a['slots'][:total]=slot
        a['num_computed_tokens'][:n]=starts
        a['num_scheduled_tokens'][:n]=counts
        a['num_accepted_tokens'].fill(1)
        if r.num_accepted_tokens_event is not None:
            # Preserve the stock synchronization before reading acceptance
            # counts for this (possibly reordered) persistent input batch.
            r.num_accepted_tokens_event.synchronize()
            a['num_accepted_tokens'][:n]=batch.num_accepted_tokens_cpu[:n]
        a['query_start_loc'][1:n+1]=cu
        a['query_start_loc'][n+1:]=total
        a['seq_lens'][:n]=starts+counts
        a['seq_lens'][n:]=0
        a['discard_request_mask'][:n]=a['seq_lens'][:n]<[r.requests[k].num_tokens for k in batch.req_ids]
        a['logits'][:total]=linear
        a['num_decode_draft_tokens'].fill(-1)
        spec=None
        if step.scheduled_spec_decode_tokens:
            from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
            draft_counts=counts-1
            d=total-n
            a['num_decode_draft_tokens'][:n]=np.where(draft_counts>0,draft_counts,-1)
            a['bonus'][:n]=cu-1
            a['cu_sample'][:n]=cu
            a['cu_draft'][:n]=np.cumsum(draft_counts)
            selected=linear[qpos!=0]
            a['target'][:d]=selected-1
            a['draft'][:d]=a['input_ids'][selected]
            spec=SpecDecodeMetadata(draft_token_ids=g['draft'][:d],
                num_draft_tokens=draft_counts.tolist(),cu_num_draft_tokens=g['cu_draft'][:n],
                cu_num_sampled_tokens=g['cu_sample'][:n],target_logits_indices=g['target'][:d],
                bonus_logits_indices=g['bonus'][:n],logits_indices=g['logits'][:total])
            self.stats['draft_steps']+=1
        if self.verify:
            baseline=self.original(step,counts)
            self._audit(n,total,baseline,spec)
            self.stats['checked']+=1
        for k in self.fields:
            end = total if k in ('input_ids','req_indices','query_pos') else len(a[k])
            getattr(r,k).np[:end]=a[k][:end]
        r.optimistic_seq_lens_cpu.numpy()[:]=a['seq_lens']
        r._compute_prev_positions(n)
        length=transfer_bytes(self.header,self.row_bytes,n,len(a["table"]))
        if reused:
            length = self.header
            self.stats['mirror_hits'] += 1
            self.stats['mirror_bytes'] += n*self.row_bytes
        self.device[:length].copy_(self.host[:length],non_blocking=True)
        if reused:
            # The consumer may have been overwritten by native vLLM. Always
            # refresh the active rows on this stream, even on a mirror hit.
            g['table'][:n].copy_(self.shadow[:n], non_blocking=True)
        elif eligible:
            self.shadow[:n].copy_(g['table'][:n], non_blocking=True)
            self.known_rows = n
            self.stats['mirror_fills'] += 1
        else:
            self.stats['mirror_bypass'] += 1
        if self.verify and self.shadow is not None:
            np.testing.assert_array_equal(g['table'][:n].cpu().numpy(),current)
            self.stats['mirror_checked']+=1
        self.stats["sent_bytes"]+=length
        self.stats["omitted_bytes"]+=self.device.numel()-length
        self.ready.record()
        self.pending=True
        self.committed_rows=n
        self.stats['steps']+=1
        return g['logits'][:total],spec

    def _audit(self,n,total,baseline,spec):
        # In a separate correctness run compare all active slices against
        # the stock runner on the same step. Read before overwriting the slab.
        a=self.a
        for key in self.mapping:
            if key=='num_decode_draft_tokens' and spec is None:
                continue
            end = (total if key in ('input_ids','positions','req_indices','query_pos')
                   else len(a[key]) if key in ('slots','query_start_loc','seq_lens','num_accepted_tokens')
                   else n)
            np.testing.assert_array_equal(a[key][:end],self.g[key][:end].cpu().numpy(),err_msg=key)
        logits,other=baseline
        np.testing.assert_array_equal(logits.cpu().numpy(),a['logits'][:total])
        if spec is None:
            assert other is None
            return
        assert spec.num_draft_tokens==other.num_draft_tokens
        for attr,key in [('cu_num_draft_tokens','cu_draft'),('cu_num_sampled_tokens','cu_sample'),
                         ('target_logits_indices','target'),('bonus_logits_indices','bonus'),
                         ('draft_token_ids','draft')]:
            ref=getattr(other,attr).cpu().numpy()
            np.testing.assert_array_equal(ref,a[key][:len(ref)],err_msg=attr)
