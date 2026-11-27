# Bundled fallback font

`NotoSansSC-VF.otf.gz` contains the unmodified Simplified Chinese subset variable OTF from the
[Noto CJK project](https://github.com/notofonts/noto-cjk):

- Source: `Sans/Variable/OTF/Subset/NotoSansSC-VF.otf`
- License: SIL Open Font License 1.1; see `OFL.txt` in this directory
- Uncompressed OTF SHA-256: `D13ED01EC8AA45D6178999B648E96FB92150683E9F8E2A581F2ACF208DCBE44B`

The plugin extracts it into its own `font_cache` on the first summary that needs
it, only if no configured or system font can render Chinese. It uses the cache
for both Regular and Bold; extraction requires no download.
