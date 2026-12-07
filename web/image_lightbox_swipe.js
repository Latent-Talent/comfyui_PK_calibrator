// Shared touch navigation for the reference-image area only.
// Keep taps on the original-image link and vertical prompt scrolling intact.
export function swipeDirection(dx, dy) {
    if (Math.abs(dx) < 48 || Math.abs(dx) < 1.5 * Math.abs(dy)) return 0;
    return dx < 0 ? 1 : -1;
}

export function installImageSwipe(media, navigate) {
    let start = null;
    media.addEventListener("touchstart", event => {
        if (event.touches.length !== 1) { start = null; return; }
        const touch = event.touches[0];
        start = {id:touch.identifier, x:touch.clientX, y:touch.clientY};
    }, {passive:true});
    media.addEventListener("touchmove", event => {
        if (event.touches.length !== 1) start = null;
    }, {passive:true});
    media.addEventListener("touchcancel", () => {start = null;}, {passive:true});
    media.addEventListener("touchend", event => {
        const origin = start;
        start = null;
        if (!origin || event.touches.length) return;
        const touch = Array.from(event.changedTouches).find(t => t.identifier === origin.id);
        if (!touch) return;
        const direction = swipeDirection(touch.clientX - origin.x, touch.clientY - origin.y);
        if (!direction) return;
        // Suppress the synthesized click so a swipe cannot open the image URL.
        if (event.cancelable) event.preventDefault();
        navigate(direction);
    }, {passive:false});
}
