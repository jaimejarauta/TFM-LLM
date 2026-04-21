# Master's Thesis: Vulnerabilities in Large Language Models

This repository contains the LaTeX source code and data for my Master's Thesis (TFM) report on Large Language Models (LLMs). The research focuses on safety alignment techniques, adversarial attacks (specifically the Greedy Coordinate Gradient or GCG algorithm), and transfer attacks across different models.

## Project Structure

- `TFM.tex`: The main LaTeX document that ties the whole report together.
- `Chapters/`: Contains all the thesis chapters, modularized by sections:
  - `0.x`: Abstract and Acknowledgments.
  - `1.0 - 4.0`: Introduction, Tools, State of the Art, and Theoretical Foundations.
  - `5.0 - 7.0`: System Architecture, The GCG Algorithm, and Semantic Loss Extension.
  - `8.0 - 9.0`: Experiments, Results, and Analysis.
  - `10.0 - 11.0`: Discussion, Conclusions, and Future Work.
  - `Appendix/`: Supplementary material, abbreviations, and dataset examples.
- `Images/`: Figures and graphics used throughout the document.
- `data/`: Datasets and experimental results, including the AdvBench harmful behaviors dataset used for evaluation.
- `references.bib`: Bibliography file containing all citations.

## Compilation

This project is configured to be compiled with `latexmk`. The repository includes a `.latexmkrc` configuration file that handles the build process automatically.

To build the PDF from the command line, simply run:

```bash
latexmk -pdf TFM.tex
```

Alternatively, if you are using an editor like VS Code with the **LaTeX Workshop** extension, it should automatically detect the setup and compile the document correctly on save.

## Formatting and Linting

The repository includes a `.chktexrc` configuration file that defines standard LaTeX syntax rules and suppresses specific warnings to ensure a consistent formatting standard.