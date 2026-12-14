"""Themes for the set-3 posters: typefaces, palette, and the colour mapping applied to the notebook figure cells."""
from pathlib import Path

TEX = Path("/modules/spack/packages/linux-ubuntu24.04-x86_64_v3/gcc-13.2.0/"
           "texlive-20240312-qw2ptvpu7hot7pjz667zpg2dcowfn3sq")
OT = TEX / "texmf-dist/fonts/opentype"
PLEX, PLAYFAIR, FRANKLIN = OT / "ibm/plex", OT / "public/playfair", OT / "impallari/librefranklin"

# family name as draw.io / Google Fonts knows it -> font files by style key
# r regular, b bold, i italic, bi bold italic, k black (weight 900)
FONT_FILES = {
    "IBM Plex Sans": {"r": PLEX / "IBMPlexSans-Regular.otf", "b": PLEX / "IBMPlexSans-Bold.otf",
                      "i": PLEX / "IBMPlexSans-Italic.otf", "bi": PLEX / "IBMPlexSans-BoldItalic.otf"},
    "IBM Plex Sans Condensed": {"r": PLEX / "IBMPlexSansCondensed-Regular.otf",
                                "b": PLEX / "IBMPlexSansCondensed-Bold.otf"},
    "IBM Plex Mono": {"r": PLEX / "IBMPlexMono-Regular.otf", "b": PLEX / "IBMPlexMono-Bold.otf"},
    "Playfair Display": {"r": PLAYFAIR / "PlayfairDisplay-Regular.otf", "b": PLAYFAIR / "PlayfairDisplay-Bold.otf",
                         "i": PLAYFAIR / "PlayfairDisplay-Italic.otf",
                         "bi": PLAYFAIR / "PlayfairDisplay-BoldItalic.otf",
                         "k": PLAYFAIR / "PlayfairDisplay-Black.otf"},
    "Libre Franklin": {"r": FRANKLIN / "LibreFranklin-Regular.otf", "b": FRANKLIN / "LibreFranklin-Bold.otf",
                       "i": FRANKLIN / "LibreFranklin-Italic.otf", "bi": FRANKLIN / "LibreFranklin-BoldItalic.otf"},
}

# old hex in the notebook cells -> role
ROLE = {"#0b0b0b": "ink", "#898781": "muted", "#e1e0d9": "grid", "#fcfcfb": "ground", "#c3c2b7": "edge",
        "#52514e": "label", "#2a78d6": "oneoff", "#eb6834": "second", "#0e3d7e": "primary", "#a35d00": "third",
        "#1baf7a": "fourth", "#6aabf1": "primary_light", "#6250d6": "fifth"}

THEMES = {
    # dark ground, IBM Plex, lime / pink / cyan
    "night": dict(
        ground="#0F1419", ink="#EEF1F4", muted="#8D98A3", grid="#27313B", edge="#46525E", label="#C2CAD2",
        oneoff="#C8F03C", second="#FF6B9D", primary="#C8F03C", third="#AEB9C4", fourth="#3EC6E0",
        primary_light="#6F8A26", fifth="#B39DFF",
        fig_font="IBM Plex Sans", fig_font_dir=PLEX, fig_font_glob="IBMPlexSans-*.otf",
        scale=1.08, scale_fig2=1.15, tex_font=r"\usepackage[sfdefault]{plex-sans}"),
    # white ground, Playfair Display + Libre Franklin, red and petrol spot colours
    "broadsheet": dict(
        ground="#FFFFFF", ink="#111111", muted="#6F6F6F", grid="#E4E4E4", edge="#111111", label="#333333",
        oneoff="#D7263D", second="#111111", primary="#D7263D", third="#7A7A7A", fourth="#1B6B82",
        primary_light="#EDA4AD", fifth="#8E8E8E",
        fig_font="Libre Franklin", fig_font_dir=FRANKLIN, fig_font_glob="LibreFranklin-*.otf",
        scale=1.05, scale_fig2=1.15, tex_font=r"\usepackage[sfdefault]{librefranklin}"),
}
