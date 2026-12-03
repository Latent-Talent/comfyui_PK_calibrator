// Navigate the current filtered Review ordering, not the full dataset.
export function hasReviewImage(row){
    return Number.isSafeInteger(row?.civitai_image_id)&&row.civitai_image_id>0;
}
export function canFindImage(data,index,direction){
    if(direction!==-1&&direction!==1)return false;
    for(let i=index+direction;i>=0&&i<data.rows.length;i+=direction){
        if(hasReviewImage(data.rows[i]))return true;
    }
    return direction<0?data.page>1:data.page<data.pages;
}
export async function findAdjacentImage(data,index,direction,loadPage,alive=()=>true){
    if(direction!==-1&&direction!==1)throw Error("Invalid image navigation direction.");
    const pages=data.pages,matched=data.matched;
    while(alive()){
        for(let i=index+direction;i>=0&&i<data.rows.length;i+=direction){
            if(hasReviewImage(data.rows[i]))return {data,index:i};
        }
        const page=data.page+direction;
        if(page<1||page>pages)return null;
        data=await loadPage(page);
        if(!alive())return null;
        if(data.page!==page||data.pages!==pages||data.matched!==matched)
            throw Error("Review results changed. Close the image viewer and refresh Review.");
        index=direction>0?-1:data.rows.length;
    }
    return null;
}
