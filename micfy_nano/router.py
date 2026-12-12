"""A trained linear request classifier for the six-operation release scope."""
from collections import Counter
import math,re

def features(text):
    words=re.findall(r'[a-z]+|[0-9]+',text.lower())
    feats=Counter('w:'+w for w in words)
    feats.update('p:'+a+' '+b for a,b in zip(words,words[1:]))
    for word in words:
        pad='^'+word+'$'
        feats.update('c:'+pad[i:i+n] for n in (3,4,5) for i in range(len(pad)-n+1))
    # Bind each content word to the nearest explicit operand on its left.
    # Left/right aliases have the same position meaning as first/second.
    roles={'first':'1','left':'1','second':'2','right':'2','lhs':'1','rhs':'2'}
    active=None
    for w in words:
        if w in roles:
            active=roles[w]
        elif active:
            feats['operand:'+active+':'+w]+=2
    return feats

def vector(text,weights):
    f=features(text)
    values={k:(1+math.log(v))*weights[k] for k,v in f.items() if k in weights}
    norm=math.sqrt(sum(v*v for v in values.values())) or 1.
    return {k:v/norm for k,v in values.items()}

def route(text,model):
    f=vector(text,model['idf'])
    scores=[sum(model['coef'][k][i]*v for k,v in f.items())+b for i,b in enumerate(model['bias'])]
    return model['classes'][max(range(len(scores)),key=scores.__getitem__)]
