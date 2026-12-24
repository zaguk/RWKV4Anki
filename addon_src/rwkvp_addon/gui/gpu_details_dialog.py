from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any

from anki.buildinfo import version as anki_version
from aqt import mw
from aqt.qt import QApplication, Qt
from aqt.utils import tooltip

from ..addon_config import addon_config_for_mw
from ..gpu_details import Section, collect_gpu_details, gpu_details_text
from ..gpu_details_html import COPY_ACTION, render_gpu_details_html
from ..runtime import manager_for_mw
from ..web_dialog_bridge import WebDialogCommand
from ..web_dialog_controller import CloseOnlyReportController
from .common import run_action_with_progress
from .speed_test_dialog import _finish_speed_test, _show_dialog_after_progress_cleanup
from .web_dialog import WebDialogHost, widget_uses_dark_palette
from .web_message import show_web_warning

_TITLE = "GPU Details"


class _GPUDetailsController(CloseOnlyReportController):
    actions: Collection[str] = (COPY_ACTION,)

    def __init__(self, renderer: Callable[[int], str], *, copy: Callable[[], None]) -> None:
        super().__init__(renderer)
        self._copy = copy

    def handle_command(self, command: WebDialogCommand) -> Any:
        if command.action != COPY_ACTION or command.payload:
            return super().handle_command(command)
        self._copy()
        return {"copied": True}


class GPUDetailsDialog(WebDialogHost):
    def __init__(self, parent, sections: Sequence[Section]) -> None:
        self._sections = sections
        is_dark = widget_uses_dark_palette(parent)
        super().__init__(
            parent,
            title=_TITLE,
            controller=_GPUDetailsController(
                lambda generation: render_gpu_details_html(
                    sections, is_dark=is_dark, generation=generation,
                ),
                copy=self._copy,
            ),
            size=(760, 680),
            web_minimum_height=440,
            modality=Qt.WindowModality.WindowModal,
        )

    def _copy(self) -> None:
        QApplication.clipboard().setText(gpu_details_text(self._sections))
        tooltip("GPU details copied", parent=self)


def show_gpu_details(*, parent, button) -> None:
    config = addon_config_for_mw(mw)
    manager = manager_for_mw(mw)

    def collect(_col, _progress):
        return collect_gpu_details(
            config,
            anki_version=anki_version,
            live_session_running=manager.update_live_gpu_use(),
        )

    run_action_with_progress(
        button=button,
        parent=parent,
        title=_TITLE,
        label="Asking RWKV-SRS about the GPU",
        op=collect,
        uses_collection=False,
        on_success=lambda sections: _show_dialog_after_progress_cleanup(
            parent, lambda: GPUDetailsDialog(parent, sections),
        ),
        on_failure=lambda exc: show_web_warning(str(exc), title=_TITLE, parent=parent),
        on_finish=lambda: _finish_speed_test(button),
    )
