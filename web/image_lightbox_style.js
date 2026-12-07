// Shared layout for the Review and Prompt Set Loader image dialogs.
// The image is removed from grid intrinsic sizing and fitted into the definite
// media cell. Neither its natural dimensions nor aspect ratio can resize the dialog.
export const imageLightboxCSS = `
      .pk-prompt-collector .pk-review-lightbox{box-sizing:border-box;position:fixed;inset:0;margin:auto;width:min(960px,calc(100vw - 28px));height:calc(100vh - 28px);height:calc(100dvh - 28px);max-width:calc(100vw - 28px);max-height:calc(100vh - 28px);max-height:calc(100dvh - 28px);padding:0;overflow:hidden;overscroll-behavior:contain;pointer-events:auto;background:var(--pk-bg);color:var(--pk-text);border:1px solid var(--pk-border);border-radius:10px;color-scheme:inherit}
      .pk-prompt-collector .pk-review-lightbox::backdrop{background:rgba(0,0,0,.78)}
      .pk-prompt-collector .pk-review-lightbox-body{box-sizing:border-box;width:100%;height:100%;min-width:0;min-height:0;padding:10px;display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr) auto minmax(0,26%);gap:8px;overflow:hidden}
      .pk-prompt-collector .pk-review-lightbox-controls,.pk-prompt-collector .pk-review-lightbox-head{grid-area:3/1;display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;background:var(--pk-bg);padding:4px 0}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button:first-child{grid-column:1;justify-self:start}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button:last-child{grid-column:3;justify-self:end}
      .pk-prompt-collector :is(.pk-review-lightbox-controls,.pk-review-lightbox-head) button{font-size:12px;min-height:36px;padding:6px 12px;white-space:normal}
      .pk-prompt-collector .pk-review-lightbox-controls :is(.pk-generate-prompt,.pk-delete-prompt){grid-column:2;justify-self:center}
      .pk-prompt-collector .pk-lightbox-prompt-header{display:flex;justify-content:space-between;align-items:center;gap:8px}
      .pk-prompt-collector button.pk-delete-prompt{color:var(--pk-error,#e88);border:1px solid var(--pk-error,#e88);background:transparent;border-radius:5px;padding:6px 12px;font-size:12px;min-height:36px}
      @media(pointer:coarse){.pk-prompt-collector button.pk-delete-prompt{min-height:44px}}
      @media (pointer:coarse){.pk-prompt-collector .pk-review-lightbox-controls button{min-height:44px;padding:8px 12px}}
      .pk-prompt-collector .pk-review-lightbox-status{color:var(--pk-muted);font-size:12px;margin:0;min-width:0;overflow-wrap:anywhere}
      .pk-prompt-collector .pk-review-lightbox-body>.pk-review-lightbox-status:first-of-type{grid-area:1/1;max-height:3em;overflow:auto}
      .pk-prompt-collector .pk-review-lightbox-body>.pk-review-lightbox-status:nth-of-type(2){grid-area:2/1;align-self:center;justify-self:center;z-index:1;max-width:100%;padding:8px;text-align:center;pointer-events:none}
      .pk-prompt-collector .pk-review-lightbox-media{grid-area:2/1;display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) auto;justify-items:center;gap:6px;min-width:0;min-height:0;overflow:hidden;touch-action:pan-y pinch-zoom}
      .pk-prompt-collector .pk-review-lightbox-image-link{grid-area:1/1;position:relative;display:block;justify-self:stretch;align-self:stretch;width:auto;height:auto;min-width:0;min-height:0;overflow:hidden;cursor:zoom-in}
      .pk-prompt-collector .pk-review-lightbox-image-link[hidden]{display:none}
      .pk-prompt-collector .pk-review-lightbox-image-link img{position:absolute;inset:0;display:block;box-sizing:border-box;width:100%;height:100%;min-width:0;min-height:0;max-width:100%;max-height:100%;margin:0;padding:0;border:0;border-radius:0;object-fit:contain;object-position:center}
      .pk-prompt-collector .pk-review-lightbox-source{grid-area:2/1;font-size:12px;color:var(--pk-focus)}
      .pk-prompt-collector .pk-review-lightbox-prompt{grid-area:4/1;border-top:1px solid var(--pk-border);padding:8px 0 0;min-width:0;min-height:0;overflow:auto;overscroll-behavior:contain}
      .pk-prompt-collector .pk-review-lightbox-prompt .pk-review-text{white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;cursor:text;margin:6px 0;max-height:none;overflow:visible}
      .pk-prompt-collector .pk-review-lightbox-note{font-size:11px;color:var(--pk-muted);margin:0}
`;
