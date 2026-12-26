# OSD test pages

`latin.png` and `arabic.png` are 8-bit grayscale pages rendered at 200 dpi from the opening
articles of the Universal Declaration of Human Rights (public domain text) with Liberation Serif
and Noto Naskh Arabic (both SIL OFL 1.1):

```sh
pango-view --font="Liberation Serif 12" --dpi=200 --margin=40 -q -o l0.png latin.txt
pango-view --font="Noto Naskh Arabic 14" --dpi=200 --margin=40 -q -o a0.png arabic.txt
magick l0.png -alpha remove -alpha off -colorspace Gray -depth 8 \
    -units PixelsPerInch -density 200 -define png:color-type=0 latin.png
```

The expected values in `osd_tests.blood` are what `tesseract 5.5.5 --psm 0` prints for each page
turned clockwise with `magick page.png -rotate 0|90|180|270`.
