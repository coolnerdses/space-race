"""Small building blocks shared by the panels."""
from imgui_bundle import imgui

from .theme import CYAN, DIM

V2 = imgui.ImVec2


def rows(name, pairs):
    """Two-column readout. A pair may carry a colour as its third item."""
    if imgui.begin_table(name, 2, imgui.TableFlags_.sizing_fixed_fit):
        imgui.table_setup_column("label", imgui.TableColumnFlags_.width_fixed, 11.5 * imgui.get_font_size())
        imgui.table_setup_column("value", imgui.TableColumnFlags_.width_stretch)
        for label, value, *color in pairs:
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text_colored(DIM, label)
            imgui.table_next_column()
            imgui.text_colored(color[0], value) if color else imgui.text(value)
        imgui.end_table()


def heading(text):
    imgui.spacing()
    imgui.text_colored(CYAN, text)
    imgui.separator()


def bar(fraction, label):
    imgui.progress_bar(min(max(fraction, 0.0), 1.0), V2(-1, 16), label)
