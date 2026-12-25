"""Dark technical look."""
from pathlib import Path

from imgui_bundle import imgui

ImVec4 = imgui.ImVec4
CYAN, AMBER, GREEN, RED, VIOLET = (ImVec4(0.35, 0.85, 1, 1), ImVec4(1, 0.68, 0.25, 1), ImVec4(0.4, 0.95, 0.55, 1),
                                   ImVec4(1, 0.4, 0.35, 1), ImVec4(0.78, 0.58, 1, 1))
TEXT, DIM = ImVec4(0.84, 0.89, 0.93, 1), ImVec4(0.5, 0.58, 0.65, 1)


def u32(c, alpha=1.0):
    return imgui.color_convert_float4_to_u32(ImVec4(c[0], c[1], c[2], alpha))


def apply(scale):
    font = Path("C:/Windows/Fonts/consola.ttf")
    if font.exists():
        imgui.get_io().fonts.add_font_from_file_ttf(str(font), 14.0 * scale)
    imgui.style_colors_dark()
    s = imgui.get_style()
    s.window_rounding = s.child_rounding = s.frame_rounding = s.tab_rounding = s.grab_rounding = 2.0
    s.window_border_size = s.frame_border_size = 1.0
    s.window_padding, s.item_spacing, s.frame_padding = imgui.ImVec2(10, 8), imgui.ImVec2(8, 5), imgui.ImVec2(7, 3)
    C = imgui.Col_
    for col, v in {
        C.window_bg: (0.035, 0.05, 0.07, 0.93), C.border: (0.16, 0.26, 0.34, 0.9), C.title_bg: (0.05, 0.08, 0.11, 1),
        C.title_bg_active: (0.06, 0.13, 0.18, 1), C.frame_bg: (0.08, 0.12, 0.16, 1), C.frame_bg_hovered: (0.12, 0.2, 0.27, 1),
        C.frame_bg_active: (0.14, 0.27, 0.36, 1), C.button: (0.09, 0.17, 0.23, 1), C.button_hovered: (0.13, 0.3, 0.4, 1),
        C.button_active: (0.16, 0.42, 0.55, 1), C.header: (0.1, 0.24, 0.32, 1), C.header_hovered: (0.12, 0.3, 0.4, 1),
        C.header_active: (0.15, 0.38, 0.5, 1), C.tab: (0.06, 0.11, 0.15, 1), C.tab_hovered: (0.14, 0.34, 0.45, 1),
        C.tab_selected: (0.11, 0.27, 0.36, 1), C.text: TEXT, C.text_disabled: DIM, C.check_mark: CYAN,
        C.slider_grab: (0.3, 0.7, 0.85, 1), C.slider_grab_active: CYAN, C.separator: (0.16, 0.26, 0.34, 0.9),
        C.plot_histogram: (0.13, 0.42, 0.52, 1), C.popup_bg: (0.04, 0.06, 0.085, 0.98),
    }.items():
        s.set_color_(col, v if isinstance(v, ImVec4) else ImVec4(*v))
