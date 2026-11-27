"""Release-specific frozen four-head projection and fusion."""
import re
from time import perf_counter

import mlx.core as mx
import numpy as np
from scipy.special import softmax

from ._model import Encoder, HEADS
from ._policy import decide

# The lexical cue must express assent to a prior instruction. A pronoun inside
# a standalone object or an explicit revision is insufficient evidence.
ASSENT = re.compile(r"(?:[按照依].{0,6}说的|照(?:你|您|这|那|刚|前|上|方)|按(?:照)?(?:你|您|刚|方|上述|上面|咱|这个|那个)|采纳|据此|依言|如你所说|这一步|那一步|这么办|那样办|照办|对此我同意)|\b(?:go ahead|proceed on|agreed|do (?:it|that)|as (?:you|we) (?:said|discussed)|that (?:proposal|works)|on that basis|accordingly)\b", re.I)
BARE = re.compile(r"^(?:(?:好|行|可以|同意|没问题|继续|就这样|照旧|没错|是的|确认|办吧|依你|照做|执行)[吧啊的了呀]*|(?:ok(?:ay)?|yes|fine|sure|proceed|agreed|go ahead)(?: please)?)[\s.!?,。！？，]*$",re.I)


def gate_value(utterance, tokens, reference, has_context):
    if not has_context:
        return 0.
    if reference > 0 or ASSENT.search(utterance) or (tokens <= 12 and BARE.fullmatch(utterance.strip())):
        return 1.0
    return .005


def mix_probabilities(u, c, tu, tc, alpha):
    return (1-alpha)*softmax(u/tu,axis=-1) + alpha*softmax(c/tc,axis=-1)


class Heart:
    depth = 16

    def __init__(self, weights, backbone):
        with np.load(weights, allow_pickle=False) as archive:
            self.weights = w = {k: v.astype("float32") for k, v in archive.items()}
        size=sum(map(len,HEADS.values()))
        matrix=np.zeros((8192,2*size+3),dtype="float32")
        bias=np.zeros(2*size+3,dtype="float32")
        matrix[:2048,:size]=np.concatenate([w["u_"+h] for h in HEADS],axis=1)
        matrix[2048:,size:2*size]=np.concatenate([w["c_"+h] for h in HEADS],axis=1)
        matrix[:2048,-3]=w["ref_w"]
        matrix[:,-2]=w["coupled_w"]
        matrix[:2048,-1]=w["ku_w"]
        bias[:size]=np.concatenate([w["ub_"+h] for h in HEADS])
        bias[size:2*size]=np.concatenate([w["cb_"+h] for h in HEADS])
        bias[-3:]=[w["ref_b"],w["coupled_b"],w["ku_b"]]
        self.projection=mx.array(matrix),mx.array(bias)
        mx.eval(*self.projection)
        self.encoder=Encoder(backbone)

    def infer(self,context,utterance,killed=False,local_read=False):
        start=perf_counter()
        text=context.strip()+"\n"+utterance.strip()
        scores,length=self.encoder.pool([text],cached=True,projection=self.projection)
        u,c=np.split(scores[0,:-3],2)
        ref5,ref6,ku_score=map(float,scores[0,-3:])
        a=gate_value(utterance,length,max(ref5,ref6),bool(context.strip()))
        eligible=promoted=False
        heads={}
        offset=0
        for i,(h,labels) in enumerate(HEADS.items()):
            stop=offset+len(labels)
            p=mix_probabilities(u[offset:stop],c[offset:stop],self.weights["tu"][i],self.weights["tc"][i],a)
            if h=="commitment":
                base=softmax(u[offset:stop]/self.weights["tu"][i])
                keep,update,clarify,casual=(labels.index(k) for k in ("keep","update","clarify","casual"))
                eligible=(a<.5 and tuple(np.argsort(-base)[:2])==(keep,update)
                          and base[clarify]<.15 and base[casual]<.15 and int(p.argmax())==keep)
                promoted=bool(eligible and ku_score>0)
                if promoted:
                    p[[keep,update]]=p[[update,keep]]
            index=int(p.argmax())
            heads[h]=dict(label=labels[index],confidence=float(p[index]),probabilities=dict(zip(labels,map(float,p))))
            offset=stop
        decision=decide(text,heads,killed,local_read)
        return dict(heads=heads,gate=decision,refinement=dict(eligible=bool(eligible),promoted=promoted,score=ku_score,ref_v5=ref5,ref_v6=ref6),alpha=dict.fromkeys(HEADS,a),latency_ms=1000*(perf_counter()-start))
