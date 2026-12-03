"""Metadata discovery, filtering and reproducible selection for both processing paths."""
from collections import Counter
import math
import random
import heapq
from .pipeline import words, LIMIT, process
from .datasets import load

MISSING = object()
TOP = ("source","input_set","dataset_kind","base_model","rating_bits","hf_repo","hf_split",
       "rewrite_changed","rewrite_original_source","rewrite_original_rating_bits")
GROUPS = ("stats","hf_metadata","rewrite_original_stats")
OPERATORS = ("equals","not equals","contains","not contains","exists","missing",">=", "<=", ">", "<")
MAX_FIELDS = 100
MAX_VALUES = 100
RATING_FIELDS = {"rating_bits", "rewrite_original_rating_bits"}
RATING_NAMES = ((1,"PG"),(2,"PG-13"),(4,"R"),(8,"X"),(16,"XXX"))

def rating_label(value):
    mask=int(value)
    return " / ".join(name for bit,name in RATING_NAMES if mask & bit)

def scalar(value):
    return type(value) in (str,bool,int,float) and (not isinstance(value,float) or math.isfinite(value))

def fields(row):
    result = {key:row[key] for key in TOP if key in row and scalar(row[key])}
    for key in RATING_FIELDS:
        value=result.get(key)
        if type(value) is not int or not 1<=value<=31:
            result.pop(key,None)
    result["word_count"] = len(words(row["prompt"]))
    result["character_count"] = len(row["prompt"])
    for group in GROUPS:
        items=row.get(group)
        if isinstance(items,dict):
            for key,value in items.items():
                if isinstance(key,str) and 0<len(key)<=100 and "." not in key and scalar(value):
                    result[group+"."+key]=value
    return result

def valid_field(key):
    if not isinstance(key,str): return False
    if key in (*TOP,"word_count","character_count"): return True
    group,sep,name=key.partition(".")
    return bool(sep and group in GROUPS and 0<len(name)<=100 and "." not in name)

def discover(rows):
    counts={}
    total=0
    for row in rows:
        total+=1
        for key,value in fields(row).items():
            if key not in counts:
                if len(counts)>=MAX_FIELDS: continue
                counts[key]={"present":0,"numeric":0,"types":set(),"min":None,"max":None,"values":Counter(),"truncated":False}
            entry=counts[key]; entry["present"]+=1
            kind="boolean" if type(value) is bool else "number" if type(value) in (int,float) else "text"
            entry["types"].add(kind)
            if kind=="number":
                entry["numeric"]+=1
                entry["min"]=value if entry["min"] is None else min(entry["min"],value)
                entry["max"]=value if entry["max"] is None else max(entry["max"],value)
            # Avoid high-cardinality numeric statistics and long source strings in dropdowns.
            if kind=="number" and key!="rating_bits" and key!="rewrite_original_rating_bits": continue
            label=str(value).lower() if kind=="boolean" else str(value)
            if len(label)>256:
                entry["truncated"]=True
            elif label in entry["values"] or len(entry["values"])<MAX_VALUES:
                entry["values"][label]+=1
            else: entry["truncated"]=True
    result=[]
    for key,entry in counts.items():
        result.append(dict(field=key,present=entry["present"],missing=total-entry["present"],
                           type=next(iter(entry["types"])) if len(entry["types"])==1 else "mixed",
                           min=entry["min"],max=entry["max"],truncated=entry["truncated"],
                           values=[dict(value=v,count=n,**({"label":rating_label(v)} if key in RATING_FIELDS else {}))
                                   for v,n in sorted(entry["values"].items(),key=lambda item:int(item[0]) if key in RATING_FIELDS else item[0])]))
    return sorted(result,key=lambda x:(x["field"] not in TOP, x["field"]))

def integer(raw,key,default,lo,hi):
    value=raw.get(key,default)
    if type(value) is not int or not lo<=value<=hi:
        raise ValueError(f"{key} must be between {lo} and {hi}.")
    return value

def configuration(data):
    raw=data.get("scope",{})
    if not isinstance(raw,dict): raise ValueError("Invalid selection scope.")
    mode=raw.get("mode","all")
    if mode not in ("all","random","range"): raise ValueError("Invalid selection mode.")
    cfg={"mode":mode}
    if mode in ("random","range"): cfg["count"]=integer(raw,"count",100,1,LIMIT)
    if mode=="random": cfg["seed"]=integer(raw,"seed",42,0,2147483647)
    if mode=="range": cfg["start"]=integer(raw,"start",1,1,LIMIT)
    rules=data.get("filters",[])
    if not isinstance(rules,list) or len(rules)>30: raise ValueError("Use at most 30 metadata rules.")
    parsed=[]
    for rule in rules:
        if not isinstance(rule,dict): raise ValueError("Invalid metadata rule.")
        key,op,value=rule.get("field"),rule.get("operator"),rule.get("value","")
        if not valid_field(key) or op not in OPERATORS: raise ValueError("Invalid metadata field or operator.")
        if op not in ("exists","missing"):
            if not isinstance(value,str) or len(value)>1024: raise ValueError("Invalid metadata filter value.")
            if op in (">=","<=",">","<"):
                try: n=float(value)
                except (ValueError,OverflowError): raise ValueError("Numeric filter requires a number.") from None
                if not math.isfinite(n): raise ValueError("Numeric filter requires a finite number.")
        parsed.append({"field":key,"operator":op,"value":value if op not in ("exists","missing") else ""})
    return cfg,parsed

def matches(value,op,wanted):
    if op=="exists": return value is not MISSING
    if op=="missing": return value is MISSING
    # Missing values never satisfy comparisons, including negative comparisons.
    if value is MISSING: return False
    if op in (">=","<=",">","<"):
        if type(value) not in (int,float): return False
        target=float(wanted)
        return {">=":value>=target,"<=":value<=target,">":value>target,"<":value<target}[op]
    if type(value) is bool: label=str(value).lower()
    else: label=str(value)
    if op=="equals": return label.casefold()==wanted.casefold()
    if op=="not equals": return label.casefold()!=wanted.casefold()
    found=wanted.casefold() in label.casefold()
    return found if op=="contains" else not found

MAX_TAGS = 50
MAX_TAG_LENGTH = 128
MAX_TAG_SUGGESTIONS = 30


def word_tag_configuration(data):
    raw=data.get("word_tags",[])
    if not isinstance(raw,list) or len(raw)>MAX_TAGS:
        raise ValueError("Use at most 50 word tags.")
    tags=[]
    seen=set()
    for tag in raw:
        if not isinstance(tag,dict):
            raise ValueError("Invalid word tag.")
        word=tag.get("word")
        polarity=tag.get("polarity")
        if not isinstance(word,str) or not 1<=len(word)<=MAX_TAG_LENGTH:
            raise ValueError("Word tags must contain one word of at most 128 characters.")
        word=word.strip().casefold()
        if len(word)>MAX_TAG_LENGTH or not word or words(word)!=[word] or polarity not in ("include","exclude"):
            raise ValueError("Word tags must contain one complete word and a valid include/exclude setting.")
        if word in seen:
            raise ValueError("A word may appear only once in the tag selection.")
        seen.add(word)
        tags.append(dict(word=word,polarity=polarity))
    return tags


def select_scope(rows,data,*,tag_query=None):
    cfg,rules=configuration(data)
    tags=word_tag_configuration(data)
    required={tag["word"] for tag in tags if tag["polarity"]=="include"}
    excluded={tag["word"] for tag in tags if tag["polarity"]=="exclude"}
    chosen=required|excluded
    if tag_query is not None:
        if not isinstance(tag_query,str) or len(tag_query)>MAX_TAG_LENGTH:
            raise ValueError("Invalid word search.")
        tag_query=tag_query.strip().casefold()
    frequency=Counter()
    tag_base=0
    matching=[]
    for row in rows:
        if rules:
            values=fields(row)
            if not all(matches(values.get(r["field"],MISSING),r["operator"],r["value"]) for r in rules): continue
        tag_base+=1
        if tags or tag_query:
            tokens=set(words(row["prompt"]))
            if tag_query is not None:
                if tag_query:
                    frequency.update(word for word in tokens if word in chosen or
                                     (len(word)<=MAX_TAG_LENGTH and tag_query in word))
                else:
                    frequency.update(tokens & chosen)
            if not required.issubset(tokens) or not excluded.isdisjoint(tokens):
                continue
        matching.append(row)
    if cfg["mode"]=="random":
        indices=sorted(random.Random(cfg["seed"]).sample(range(len(matching)),min(cfg["count"],len(matching))))
        selected=[matching[i] for i in indices]
    elif cfg["mode"]=="range":
        i=cfg["start"]-1
        selected=matching[i:i+cfg["count"]]
    else: selected=matching
    report=dict(input=len(rows),matched=len(matching),selected=len(selected),scope=cfg,filters=rules,word_tags=tags,
                order="dataset name then membership ordinal; imported rows last")
    if tag_query is not None:
        candidates=(word for word in frequency if tag_query and tag_query in word and word not in chosen)
        best=heapq.nsmallest(MAX_TAG_SUGGESTIONS,candidates,key=lambda word:(not word.startswith(tag_query),-frequency[word],word))
        report["word_search"]={"query":tag_query,"base":tag_base,
                               "suggestions":[{"word":word,"count":frequency[word]} for word in best],
                               "counts":{word:frequency[word] for word in sorted(chosen)}}
    return selected,report

def scoped_process(data,rows=None):
    if rows is None: rows=load(data)
    selected,stages=select_scope(rows,data)
    result,report=process(selected,data.get("options",{}),preserve_order=stages["scope"]["mode"]!="all")
    stages["after_cpu"]=len(result)
    report["selection"]=stages
    return result,report


def scoped_rewrite(data,rows=None):
    if rows is None: rows=load(data)
    selected,stages=select_scope(rows,data)
    result=[r for r in selected if r["prompt"].strip()]
    stages["eligible_gpu"]=len(result)
    return result,dict(selection=stages,processing_mode="llm_only")
