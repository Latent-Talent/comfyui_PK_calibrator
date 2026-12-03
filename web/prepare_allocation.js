// Pure integer allocation. UI preferences are relative; quotas are actual counts.
export function allocate(total,capacities,preferences=null,fixed=null,locks={}){
    const names=Object.keys(capacities).sort();
    const caps=Object.fromEntries(names.map(n=>[n,Math.max(0,Math.floor(capacities[n]))]));
    const goal=Math.max(0,Math.min(Math.floor(total),names.reduce((a,n)=>a+caps[n],0)));
    const result=Object.fromEntries(names.map(n=>[n,0]));
    let left=goal;
    let active=names.filter(n=>caps[n]>0);
    // Locked quotas are exact counts, including zero. Never silently reduce them.
    for(const n of names){
        if(!Object.hasOwn(locks,n))continue;
        const count=locks[n];
        if(!Number.isInteger(count)||count<0||count>caps[n])return null;
        result[n]=count;left-=count;
        active=active.filter(k=>k!==n);
    }
    if(left<0)return null;
    if(fixed&&active.includes(fixed.name)){
        const n=fixed.name;
        const others=active.reduce((a,k)=>a+(k===n?0:caps[k]),0);
        result[n]=Math.max(0,left-others,Math.min(caps[n],left,Math.round(fixed.count)));
        left-=result[n];
        active=active.filter(k=>k!==n);
    }
    while(left>0&&active.length){
        let weights=active.map(n=>Math.max(0,preferences?Number(preferences[n])||0:caps[n]));
        let sum=weights.reduce((a,b)=>a+b,0);
        if(!sum){weights=active.map(n=>caps[n]);sum=weights.reduce((a,b)=>a+b,0);}
        const proposed=active.map((n,i)=>({n,v:left*weights[i]/sum}));
        const saturated=proposed.filter(o=>o.v>=caps[o.n]);
        if(saturated.length){
            for(const o of saturated){result[o.n]=caps[o.n];left-=caps[o.n];}
            const removed=new Set(saturated.map(o=>o.n));
            active=active.filter(n=>!removed.has(n));
            continue;
        }
        for(const o of proposed)result[o.n]=Math.floor(o.v);
        let remainder=left-proposed.reduce((a,o)=>a+result[o.n],0);
        proposed.sort((a,b)=>(b.v-Math.floor(b.v))-(a.v-Math.floor(a.v))||(a.n<b.n?-1:a.n>b.n?1:0));
        for(const o of proposed)if(remainder>0&&result[o.n]<caps[o.n]){result[o.n]++;remainder--;}
        break;
    }
    return result;
}
