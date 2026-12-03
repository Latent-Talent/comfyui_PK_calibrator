"""Reproducible CPU dataset preparation, independent of collection and processing."""
from collections import Counter, defaultdict, deque
import hashlib
import random
from .pipeline import normalized, words, length_bin, popularity, summary
from .word_tags import WordTags, word_tag_configuration
from .semantic_pairs import student_row, FORMAT

PRESETS = {
    "Balanced lengths": {"balance": True, "popular": False},
    "Random sample": {"balance": False, "popular": False},
    "Popular + balanced": {"balance": True, "popular": True},
    "Custom": {},
}
MAX_CANDIDATES = 200000


def integer(data, key, default, low, high):
    value = data.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}.")
    return value


def config(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid preparation settings.")
    sources = data.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 50:
        raise ValueError("Select between 1 and 50 input sets.")
    weights = {}
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("name"), str):
            raise ValueError("Invalid source.")
        name = source["name"]
        if name in weights:
            raise ValueError("Duplicate source selection.")
        weights[name] = integer(source, "weight", 1, 1, 100)
    total = integer(data, "total", 2000, 20, 50000)
    # Upstream caps validation at floor(total/10); preserve the requested split exactly.
    val = integer(data, "validation", min(150,total//10), 1, total//10)
    out = dict(weights=weights,total=total,validation=val,
               seed=integer(data,"seed",42,0,2147483647),
               min_words=integer(data,"min_words",1,0,50000),
               max_words=integer(data,"max_words",0,0,50000),
               ratings=integer(data,"ratings",31,0,31))
    for key, default in (("balance",True),("popular",False),("include_unknown",True)):
        value = data.get(key,default)
        if type(value) is not bool: raise ValueError("Invalid toggle: "+key)
        out[key]=value
    if out["max_words"] and out["max_words"] < out["min_words"]:
        raise ValueError("Maximum words must be at least minimum words.")
    out["word_tags"]=word_tag_configuration(data)
    semantic=data.get("semantic_pairs",False)
    if type(semantic) is not bool: raise ValueError("Invalid semantic pair mode.")
    if semantic: out["semantic_pairs"]=True
    if "allocation" in data:
        raw=data["allocation"]
        if not isinstance(raw,dict) or set(raw)!=set(weights):
            raise ValueError("Allocation must include every selected source exactly once.")
        allocation={name:integer(raw,name,0,0,total) for name in weights}
        if sum(allocation.values())>total:
            raise ValueError("Source allocation exceeds the target prompt count.")
        out["allocation"]=allocation
    return out


def quotas(total, weights):
    denominator=sum(weights.values())
    result={k:total*v//denominator for k,v in weights.items()}
    order=sorted(weights,key=lambda k:(-(total*weights[k]%denominator),k))
    for k in order[:total-sum(result.values())]: result[k]+=1
    return result


def eligible(row,cfg):
    text=row["prompt"]
    if not normalized(text): return False
    count=len(words(text))
    if count<cfg["min_words"] or (cfg["max_words"] and count>cfg["max_words"]): return False
    rating=row.get("rating_bits")
    if type(rating) is int and 1<=rating<=31:
        return (rating & cfg["ratings"])==rating
    return cfg["include_unknown"]


def order_rows(rows, cfg, name):
    # Separate per-source seed, stable even when source order changes.
    seed=int.from_bytes(hashlib.sha256(f'{cfg["seed"]}:{name}'.encode()).digest()[:8],"big")
    rng=random.Random(seed)
    rows=list(rows)
    rng.shuffle(rows)
    if cfg["popular"]: rows.sort(key=popularity,reverse=True)
    if not cfg["balance"]: return rows
    buckets=defaultdict(deque)
    for row in rows: buckets[length_bin(len(words(row["prompt"])))].append(row)
    order=[]
    while buckets:
        for key in sorted(buckets):
            order.append(buckets[key].popleft())
            if not buckets[key]: del buckets[key]
    return order


def source_rows(library,cfg):
    """Use identical source bounds for vocabulary inspection and preparation."""
    size=0
    for name in sorted(cfg["weights"]):
        rows=library.rows(name)
        size+=len(rows)
        if size>MAX_CANDIDATES:
            raise ValueError("Select at most 200,000 candidate memberships per preparation.")
        yield name,rows


class EligiblePool:
    """Shared pre-sampling restrictions and pool coverage."""
    def __init__(self,cfg,query=None):
        self.cfg=cfg
        self.tags=WordTags(cfg,query)
        self.before=set()
        self.after=set()

    def accept(self,row):
        if not eligible(row,self.cfg):
            return False
        key=normalized(row["prompt"])
        self.before.add(key)
        if not self.tags.accept(row["prompt"]):
            return False
        self.after.add(key)
        return True

    def coverage(self):
        before=len(self.before)
        after=len(self.after)
        return {"before_memberships":self.tags.base,"after_memberships":self.tags.matched,
                "before_unique":before,"after_unique":after,
                "retained_pct":round(100*after/before,2) if before else 0.0}


def inspect_words(library,data):
    """Read-only scan; no sampling, summaries, writes or model loads."""
    if not isinstance(data,dict):
        raise ValueError("Invalid preparation settings.")
    # Autocomplete does not depend on requested quota or validation split.
    cfg=config(dict({k:v for k,v in data.items() if k!="allocation"},total=20,validation=1))
    pool=EligiblePool(cfg,data.get("word_query",""))
    capacities={}
    for name,rows in source_rows(library,cfg):
        unique=set()
        for row in rows:
            candidate=student_row(row) if cfg.get("semantic_pairs") else row
            if candidate is not None and pool.accept(candidate):
                unique.add(normalized(candidate["prompt"]))
        capacities[name]=len(unique)
    return {"word_search":pool.tags.search_result(),"word_filter":pool.coverage(),
            "eligible_by_set":capacities}


def overlap_assignment(pools,desired):
    """Find maximum feasible exact-quota assignment of unique prompt texts.

    Group texts by identical source membership, avoiding a flow node for
    every prompt. Seeded per-source order determines which texts are chosen.
    Never transfer a quota to another source without user approval.
    """
    names=sorted(name for name in desired if desired[name]>0)
    membership={}
    for idx,name in enumerate(names):
        for key in pools[name]:
            membership[key]=membership.get(key,0)|(1<<idx)
    groups=defaultdict(list)
    for key,mask in membership.items():
        groups[mask].append(key)
    masks=sorted(groups)
    sink=1+len(names)+len(masks)
    graph=[[] for _ in range(sink+1)]

    def edge(a,b,capacity):
        forward=[b,capacity,len(graph[b])]
        reverse=[a,0,len(graph[a])]
        graph[a].append(forward)
        graph[b].append(reverse)
        return forward

    for idx,name in enumerate(names):
        edge(0,idx+1,desired[name])
    links={}
    for offset,mask in enumerate(masks):
        node=1+len(names)+offset
        size=len(groups[mask])
        edge(node,sink,size)
        bits=mask
        while bits:
            bit=bits&-bits
            idx=bit.bit_length()-1
            links[idx,mask]=edge(idx+1,node,size)
            bits-=bit
    # Dinic: all augmenting paths alternate through at most 50 sources.
    while True:
        level=[-1]*len(graph)
        level[0]=0
        queue=deque([0])
        while queue:
            a=queue.popleft()
            for b,cap,_ in graph[a]:
                if cap and level[b]<0:
                    level[b]=level[a]+1
                    queue.append(b)
        if level[sink]<0:
            break
        pos=[0]*len(graph)
        def push(a,amount):
            if a==sink:
                return amount
            while pos[a]<len(graph[a]):
                item=graph[a][pos[a]]
                b,cap,rev=item
                if cap and level[b]==level[a]+1:
                    sent=push(b,min(amount,cap))
                    if sent:
                        item[1]-=sent
                        graph[b][rev][1]+=sent
                        return sent
                pos[a]+=1
            return 0
        while push(0,50000):
            pass
    selected=defaultdict(list)
    remaining={key:graph[link[0]][link[2]][1] for key,link in links.items()}
    used=set()
    # Any member of a group is interchangeable for quota feasibility.
    # Traverse each source's original seeded order to preserve its preferences.
    for idx,name in enumerate(names):
        for key,row in pools[name].items():
            link=(idx,membership[key])
            if remaining.get(link,0)>0 and key not in used:
                used.add(key)
                remaining[link]-=1
                selected[name].append(dict(row,prepared_from=name))
    return selected


def prepare(library,data):
    cfg=config(data)
    pool=EligiblePool(cfg)
    desired=cfg["allocation"] if "allocation" in cfg else quotas(cfg["total"],cfg["weights"])
    pools={}
    all_unique={}
    eligible_counts={}
    size=0
    excluded_pairs=0
    for name,rows in source_rows(library,cfg):
        size+=len(rows)
        candidates=[]
        for row in rows:
            if cfg.get("semantic_pairs"):
                row=student_row(row)
                if row is None:
                    excluded_pairs+=1
                    continue
            if pool.accept(row):
                candidates.append(row)
                all_unique.setdefault(normalized(row["prompt"]),row)
        ordered=order_rows(candidates,cfg,name)
        unique={}
        for row in ordered: unique.setdefault(normalized(row["prompt"]),row)
        eligible_counts[name]=len(unique)
        pools[name]=unique
    # Interleave sources proportionally to requested quotas. A global normalized
    # text key prevents the same prompt from entering either split twice.
    selected=defaultdict(list)
    iterators={name:iter(pool.items()) for name,pool in pools.items()}
    seen=set()
    active={k for k,v in desired.items() if v}
    while active:
        name=min(active,key=lambda k:(len(selected[k])/desired[k],k))
        for key,row in iterators[name]:
            if key not in seen:
                seen.add(key)
                selected[name].append(dict(row,prepared_from=name))
                break
        else:
            active.remove(name)
            continue
        if len(selected[name])>=desired[name]: active.remove(name)
    # Only use the overlap solver when exact explicit quotas cannot be met
    # by the usual seeded selection. Legacy weight requests retain old behavior.
    if "allocation" in cfg and len(seen)<sum(desired.values()):
        selected=overlap_assignment(pools,desired)
    actual={name:len(selected[name]) for name in desired}
    count=sum(actual.values())
    # Split by source to approximate the requested composition in validation too.
    val_total=min(cfg["validation"],count//10)
    validation_quota=quotas(val_total,actual) if count else dict.fromkeys(actual,0)
    rng=random.Random(cfg["seed"])
    train,validation=[],[]
    for name in sorted(actual):
        items=list(selected[name])
        rng.shuffle(items)
        cut=validation_quota[name]
        validation.extend(dict(r,prepared_split="validation") for r in items[:cut])
        train.extend(dict(r,prepared_split="train") for r in items[cut:])
    rng.shuffle(validation)
    rng.shuffle(train)
    result=validation+train
    before=summary(list(all_unique.values()))
    after=summary(result)
    report=dict(config=cfg, engine="lexical-prepare-v1", candidate_memberships=size,
                eligible_unique=len(all_unique), word_filter=pool.coverage(), requested=desired, selected=actual,
                eligible_by_set=eligible_counts, count=count, train=len(train),
                validation=len(validation), before=before, after=after,
                vocabulary_retention=round(100*after["vocabulary"]/max(1,before["vocabulary"]),2),
                shortfall=cfg["total"]-count,
                ready=(count==cfg["total"] and len(validation)==cfg["validation"]))
    if cfg.get("semantic_pairs"):
        skills={}
        for row in result:
            skill=row["semantic_pair"].get("skill")
            key=skill["id"]+"@"+skill["instruction_sha256"] if skill else "legacy-unversioned"
            skills[key]=skills.get(key,0)+1
        report["semantic_pairs"]=dict(format=FORMAT,excluded=excluded_pairs,skills=skills,
                                     changed=sum(r["semantic_pair"]["original"]!=r["semantic_pair"]["enhanced"] for r in result),
                                     unchanged=sum(r["semantic_pair"]["original"]==r["semantic_pair"]["enhanced"] for r in result))
    return result,report
