// The saved library is never mutated by the Prepare source picker.
export function availableDatasets(items,selected,query=""){
    const excluded=new Set(selected);
    const needle=query.trim().toLowerCase();
    return items.filter(item=>!item.incomplete&&!excluded.has(item.name)&&item.name.toLowerCase().includes(needle))
        .sort((a,b)=>a.name.localeCompare(b.name));
}
