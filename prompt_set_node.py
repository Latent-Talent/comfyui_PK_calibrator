"""Workflow prompt-set loader using native ComfyUI queue-time controls."""
import hashlib
import json

from comfy_api.latest import io
from .prompt_collector import library, set_names
from .prompt_cycle import ORDERS, BOUNDARIES, load_prompt, apply_preview


class LoadPromptSet(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        options = set_names()
        return io.Schema(
            node_id="pk_calibrator.LoadPromptSet",
            display_name="Load Prompt Set (PK Calibrator)",
            category="text/PK Calibrator",
            description="Select a saved Dataset Manager prompt by a reproducible queue position. No server-side cursor.",
            inputs=[
                io.Combo.Input("prompt_set", options=options, default=options[0],
                    remote=io.RemoteOptions(route="/pk_calibrator/set_names", refresh_button=True),
                    tooltip="Saved collected, processed or prepared set. Refresh after saving a new set."),
                io.Int.Input("position", default=0, min=0, max=2147483647, step=1,
                    control_after_generate=io.ControlAfterGenerate.increment,
                    tooltip="Zero-based queue counter. Set to 0 to restart; native fixed/increment/decrement/randomize controls change this value per queued run."),
                io.Combo.Input("order", options=list(ORDERS), default="forward",
                    tooltip="Forward, reverse, seeded shuffle without repeats (stride 1), random draws, or ping-pong."),
                io.Int.Input("start", default=1, min=1, max=50000,
                    tooltip="First stored prompt in the inclusive range (one-based)."),
                io.Int.Input("end", default=0, min=0, max=50000,
                    tooltip="Last stored prompt in the inclusive range; 0 uses the end of the set."),
                io.Combo.Input("boundary", options=list(BOUNDARIES), default="wrap",
                    tooltip="Wrap repeats the sequence; hold stays at its final position."),
                io.Int.Input("stride", default=1, min=1, max=50000, advanced=True,
                    tooltip="Positions advanced per counter increment. Values above 1 may skip prompts."),
                io.Int.Input("seed", default=42, min=0, max=2147483647, advanced=True,
                    tooltip="Stable shuffle order or reproducible random draws."),
                io.String.Input("prompt_preview", default="", multiline=True, dynamic_prompts=False,
                    socketless=True, optional=True, tooltip="Session-only edit for the selected saved prompt. Cycling restores any session edit; Reset prompt restores the original."),
                io.String.Input("edit_token", default="", socketless=True, optional=True, advanced=True,
                    tooltip="Automatically managed selection token. Do not edit manually."),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
                io.Int.Output(display_name="index"),
                io.Int.Output(display_name="total"),
                io.Int.Output(display_name="range_count"),
                io.String.Output(display_name="set_name"),
            ],
        )

    @classmethod
    def validate_inputs(cls, prompt_set):
        # Validate against the current library rather than a startup dropdown snapshot.
        if prompt_set not in set_names()[1:]:
            return "Select an existing, complete saved prompt set."
        return True

    @classmethod
    def fingerprint_inputs(cls, prompt_set, position, order, start, end, boundary, stride, seed, prompt_preview='', edit_token=''):
        try:
            result = load_prompt(library(), prompt_set, position, order, start, end, seed, boundary, stride)
            result = apply_preview(result, prompt_preview, edit_token, position, order, start, end, seed, boundary, stride)
            return hashlib.sha256(json.dumps(result, ensure_ascii=True).encode("utf-8")).hexdigest()
        except (ValueError, OSError):
            # Let execute report the actual error; never reuse stale cached output.
            return float("nan")

    @classmethod
    def execute(cls, prompt_set, position, order, start, end, boundary, stride, seed, prompt_preview='', edit_token=''):
        result = load_prompt(library(), prompt_set, position, order, start, end, seed, boundary, stride)
        return io.NodeOutput(*apply_preview(result, prompt_preview, edit_token, position, order,
                                             start, end, seed, boundary, stride))
