# .latexmkrc — latexmk configuration for TFM
# Incremental builds: latexmk only reruns passes that are necessary.
# Run with: latexmk -pdf TFM.tex
# Watch mode: latexmk -pdf -pvc TFM.tex

# Use pdflatex with synctex (for forward/inverse search in VS Code / PDF viewer)
$pdf_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode -synctex=1 %O %S';

# Use biber for bibliography (matches TFM.tex backend=biber)
$bibtex_use = 2;
$biber = 'biber %O %S';

# Clean up auxiliary files on latexmk -C
$clean_ext = 'synctex.gz synctex(busy) run.xml tex.bak bbl bcf fdb_latexmk run tdo aux log out toc lof lot lol blg';

# Only rebuild if source files have changed (latexmk default, explicit for clarity)
$force_mode = 0;
