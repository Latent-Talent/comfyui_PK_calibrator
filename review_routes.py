"""Read-only browsing of saved prompt memberships."""
import asyncio
from aiohttp import web
from server import PromptServer
from .prompt_collector import library
from .processing.scope import discover,select_scope,rating_label,fields
from .processing.pipeline import popularity

routes=PromptServer.instance.routes
lock=asyncio.Lock()

def browse(data):
    if not isinstance(data,dict): raise ValueError("Invalid review request.")
    names=data.get("sets",[])
    if not isinstance(names,list) or not 1<=len(names)<=50 or not all(isinstance(n,str) for n in names):
        raise ValueError("Select 1–50 saved sets.")
    query=data.get("query","")
    if not isinstance(query,str) or len(query)>1000: raise ValueError("Invalid search text.")
    page=data.get("page",1); size=data.get("page_size",20)
    if type(page) is not int or page<1 or type(size) is not int or size not in (10,20,50): raise ValueError("Invalid page.")
    order=data.get("order","stored")
    if order not in ("stored","popular","shortest","longest"): raise ValueError("Invalid sort.")
    lib=library();rows=[]
    for name in sorted(set(names)):
        kind=lib.describe(name)["kind"]
        for row in lib.rows(name,allow_incomplete=True):
            rows.append(dict(row,input_set=name,dataset_kind=kind))
            if len(rows)>50000: raise ValueError("Review at most 50,000 memberships at a time.")
    selected,stages=select_scope(rows,dict(filters=data.get("filters",[])))
    if query.strip(): selected=[r for r in selected if query.strip().casefold() in r["prompt"].casefold()]
    if order=="popular": selected.sort(key=popularity,reverse=True)
    elif order in ("shortest","longest"): selected.sort(key=lambda r:len(r["prompt"]),reverse=order=="longest")
    total=len(selected);pages=max(1,(total+size-1)//size);page=min(page,pages)
    result=[]
    for row in selected[(page-1)*size:page*size]:
        metadata={k:v for k,v in row.items() if k!="prompt"}
        for key in ("rating_bits","rewrite_original_rating_bits"):
            value=metadata.pop(key,None)
            metadata["content_rating" if key=="rating_bits" else "original_content_rating"]=rating_label(value) if type(value) is int and 1<=value<=31 else "Unrated"
        result.append(dict(prompt=row["prompt"],metadata=metadata))
    response=dict(input=len(rows),matched=total,selected=total,page=page,pages=pages,rows=result)
    if data.get("discover") is True:response["fields"]=discover(rows)
    return response

@routes.post("/pk_calibrator/review/browse")
async def review(request):
    async with lock:
        try:return web.json_response(await asyncio.to_thread(browse,await request.json()))
        except (ValueError,TypeError,OSError) as exc:return web.json_response({"error":str(exc)},status=400)
