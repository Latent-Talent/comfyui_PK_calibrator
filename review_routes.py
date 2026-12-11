"""Browse saved prompt memberships and delete confirmed individual memberships."""
import asyncio
import logging
from collections import deque
from aiohttp import web
from server import PromptServer
from .prompt_collector import library
from .update_gate import guarded
from . import civitai_preview
from .processing.scope import discover,configuration,rating_label,fields,matches,MISSING
from .processing.word_tags import WordTags

routes=PromptServer.instance.routes
lock=asyncio.Lock()
log=logging.getLogger(__name__)

def browse(data,lib=None):
    if not isinstance(data,dict):raise ValueError("Invalid review request.")
    names=data.get("sets",[])
    if not isinstance(names,list) or not 1<=len(names)<=50 or not all(isinstance(n,str) for n in names):
        raise ValueError("Select 1–50 saved sets.")
    query=data.get("query","")
    if not isinstance(query,str) or len(query)>1000:raise ValueError("Invalid search text.")
    query=query.strip().casefold()
    page=data.get("page",1);size=data.get("page_size",20)
    if type(page) is not int or page<1 or type(size) is not int or size not in (10,20,50):raise ValueError("Invalid page.")
    order=data.get("order","stored")
    if order not in ("stored","popular","shortest","longest"):raise ValueError("Invalid sort.")
    _,rules=configuration({"filters":data.get("filters",[])})
    tags=WordTags(data,data.get("word_query",""))
    lib=library() if lib is None else lib
    total=matched=0
    window=[];tail=deque(maxlen=size)
    offset=(page-1)*size
    with lib.review_snapshot(names) as (db,selected):
        available=discover(lib.review_rows(db,selected)) if data.get("discover") is True else None
        for row,identity in lib.review_rows(db,selected,order,include_membership=True):
            total+=1
            if query and query not in row["prompt"].casefold():continue
            if rules:
                values=fields(row)
                if not all(matches(values.get(rule["field"],MISSING),rule["operator"],rule["value"]) for rule in rules):continue
            if not tags.accept(row["prompt"]):continue
            if offset<=matched<offset+size:window.append((row,identity))
            tail.append((row,identity))
            matched+=1
    pages=max(1,(matched+size-1)//size)
    if page>pages:
        page=pages
        remaining=matched-(page-1)*size
        window=list(tail)[-remaining:] if remaining else []
    result=[]
    for row,identity in window:
        metadata={k:v for k,v in row.items() if k!="prompt"}
        for key in ("rating_bits","rewrite_original_rating_bits"):
            value=metadata.pop(key,None)
            metadata["content_rating" if key=="rating_bits" else "original_content_rating"]=rating_label(value) if type(value) is int and 1<=value<=31 else "Unrated"
        result.append(dict(prompt=row["prompt"],metadata=metadata,**identity,
                           civitai_image_id=civitai_preview.image_id(row.get("image_id")) if civitai_preview.is_reference(row) else None))
    response=dict(input=total,matched=matched,selected=matched,page=page,pages=pages,rows=result,
                  word_tags=tags.tags,word_search=tags.search_result())
    if available is not None:response["fields"]=available
    return response

@routes.post("/pk_calibrator/review/browse")
async def review(request):
    async with lock:
        try:
            return web.json_response(await asyncio.to_thread(browse,await request.json()))
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)
        except Exception:
            log.exception("Dataset Manager review failed")
            return web.json_response({"error":"Could not review the selected datasets. Check the ComfyUI console for details."},status=500)


@routes.post("/pk_calibrator/review/delete")
@guarded
async def delete_membership(request):
    try:
        data=await request.json()
        if not isinstance(data,dict) or data.get("confirm") is not True:
            raise ValueError("Confirm deletion of the selected prompt.")
        result=await asyncio.to_thread(library().delete_membership,data.get("dataset"),
                                       data.get("ordinal"),data.get("membership_token"))
        return web.json_response(result,headers={"Cache-Control":"no-store"})
    except (ValueError,TypeError,OSError) as exc:
        return web.json_response({"error":str(exc)},status=400)
    except Exception:
        log.exception("Dataset membership deletion failed")
        return web.json_response({"error":"Could not delete the selected prompt."},status=500)


# Independent of the browse lock: slow external lookups must not block paging.
preview_slots=asyncio.Semaphore(3)

@routes.post("/pk_calibrator/review/image")
async def image_preview(request):
    try:
        data=await request.json()
        if not isinstance(data,dict):
            raise ValueError("Invalid image preview request.")
        from .prompt_collector import rating_bits
        from . import civitai_credentials
        ident,host,mask=await asyncio.to_thread(civitai_preview.reference,library(),data.get("dataset"),data.get("image_id"))
        # Reuse the server credential if configured; otherwise use the public API.
        status=await asyncio.to_thread(civitai_credentials.status)
        key=await asyncio.to_thread(civitai_credentials.resolve_key) if status["saved"] or status["environment"] else ""
        async with preview_slots:
            include_workflow=data.get("include_workflow") is True
            if include_workflow:
                result=await civitai_preview.lookup(ident,host,mask,key,rating_bits,include_workflow=True)
                if result.get("workflow_status")!="available":
                    result.update(await civitai_preview.check_workflow(result["url"]))
            else:
                result=await civitai_preview.lookup(ident,host,mask,key,rating_bits)
        return web.json_response(result,headers={"Cache-Control":"no-store"})
    except (ValueError,TypeError) as exc:
        return web.json_response({"error":str(exc)},status=400)
    except RuntimeError as exc:
        return web.json_response({"error":str(exc)},status=502)
    except Exception:
        # Avoid logging request URLs, response bodies or credentials.
        return web.json_response({"error":"Image preview failed. Check the saved Civitai credential and connectivity."},status=500)
