from __future__ import annotations

from collections.abc import Sequence

from .gpu_details import Section
from .report_payload import report_document, value_cell

COPY_ACTION = "copy-gpu-details"


def render_gpu_details_html(
    sections: Sequence[Section], *, is_dark: bool = False, generation: int = 1,
) -> str:
    return report_document(
        title="GPU Details",
        subtitle="What RWKV can use on this computer, and what the latest predictions ran on.",
        sections=[
            {
                "heading": heading,
                "table": {
                    "label": heading,
                    "cssClass": "rwkv-data-table--facts",
                    "headers": [],
                    "rows": [
                        {"cells": [
                            value_cell(label, header=True, css_class=""),
                            value_cell(text, css_class=""),
                        ]}
                        for label, text in rows
                    ],
                },
            }
            for heading, rows in sections
        ],
        notes=(
            "Copy this into a report of a problem with RWKV's predictions. It holds nothing "
            "about your cards or reviews, and RWKV4Anki sends it nowhere.",
        ),
        card_label="GPU details",
        root_classes="rwkv-gpu-details",
        is_dark=is_dark,
        generation=generation,
        footer_buttons=({
            "label": "Copy", "action": COPY_ACTION, "variant": "primary",
            "button_id": "rwkv-gpu-details-copy",
        },),
    )
