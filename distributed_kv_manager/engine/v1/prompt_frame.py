"""Bounded memoization in the local vLLM 0.26 input thread.

Keep the stock IPC wire format. Reuse decoded integers only for an exact
MessagePack prefix from a previously type-checked single-buffer ADD. All
request parameters and every new ID still pass through the native decoder.
"""
import msgspec


def token_array(data):
    # EngineCoreRequest is array_like. The first two fields must be a
    # string request ID and an array of integers. Any other framing is a miss.
    if len(data)<8192 or len(data)>4*1024**2:
        return None
    t=data[0]
    if t==0xdc:
        length=int.from_bytes(data[1:3],"big")
        p=3
    elif 0x92<=t<=0x9f:
        length=t-0x90
        p=1
    else:
        return None
    if not 9<=length<=64:
        return None
    tag=data[p]
    if 0xa0<=tag<=0xbf:
        p+=1+tag-0xa0
    elif tag in (0xd9,0xda):
        size=1 if tag==0xd9 else 2
        p+=1+size+int.from_bytes(data[p+1:p+1+size],"big")
    else:
        return None
    if p>4096 or data[p] not in (0xdc,0xdd):
        return None
    stop=p+(3 if data[p]==0xdc else 5)
    count=int.from_bytes(data[p+1:stop],"big")
    if 8192<=count<=262144 and len(data)>=stop+count:
        return p,stop,count
    return None


def plain(r):
    return (r.cache_salt is None and r.lora_request is None and not r.mm_features
            and r.prompt_embeds is None and r.prompt_is_token_ids is None
            and not r.resumable and r.pooling_params is None)


class PromptFrame:
    def __init__(self):
        self.saved=None
        self.hits=0

    def decode(self,frames,original):
        if (type(frames) not in (list,tuple) or len(frames)!=1
                or not 8192<=len(frames[0])<=4*1024**2):
            return original(frames)
        data=bytes(frames[0])
        layout=token_array(data)
        if layout is None:
            return original(frames)
        p,start,n=layout
        if self.saved is not None:
            head,ids=self.saved
            left=n-len(ids)
            if 0<=left<=4096 and data.startswith(head,start):
                # A validated list[int] prefix ends at an element boundary.
                # The untouched remainder includes all other fields. Neither
                # auxiliary frames nor an alternative serializer is used.
                short=data[:p]+b'\xdc'+left.to_bytes(2,'big')+data[start+len(head):]
                r=original([short])
                if not plain(r):
                    return original(frames)
                r.prompt_token_ids=ids+r.prompt_token_ids
                self.hits+=1
                return r
        r=original(frames)
        if plain(r) and type(r.prompt_token_ids) is list and len(r.prompt_token_ids)==n:
            ids=r.prompt_token_ids[:-1024]
            encoded=msgspec.msgpack.encode(ids)
            head=encoded[3 if encoded[0]==0xdc else 5:]
            if data.startswith(head,start):
                self.saved=head,ids
        return r


def install():
    from vllm.v1.engine import core,EngineCoreRequest
    decoder=core.MsgpackDecoder
    if getattr(decoder,'_prefix_enabled',False):
        return decoder._counts
    if (not EngineCoreRequest.__struct_config__.array_like or
            EngineCoreRequest.__struct_fields__[:2]!=('request_id','prompt_token_ids')):
        return

    class InputDecoder(decoder):
        _prefix_enabled=True
        _counts={'frames':0,'hits':0}
        def __init__(self,t=None,*args,**kwargs):
            super().__init__(t,*args,**kwargs)
            self.memo=PromptFrame() if t is EngineCoreRequest else None

        def decode(self,frames):
            if self.memo is None:
                return super().decode(frames)
            self._counts['frames']+=1
            old=self.memo.hits
            result=self.memo.decode(frames,super().decode)
            self._counts['hits']+=self.memo.hits-old
            return result
    core.MsgpackDecoder=InputDecoder
    return InputDecoder._counts
