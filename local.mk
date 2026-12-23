# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
## Repo-specific targets, included by the rhiza Makefile. Keep template targets out of here.

COMPANION_DIR := docs/companion
COMPANION_OUT := build/companion

.PHONY: companion
companion: ## build the Cookbook companion (Fusion vs moFinOpt) PDF into build/companion
	@command -v pdflatex >/dev/null || { echo "[ERROR] pdflatex not found: install a TeX distribution"; exit 1; }
	@mkdir -p $(COMPANION_OUT)
	@cd $(COMPANION_DIR) && for pass in 1 2; do \
		pdflatex -interaction=nonstopmode -halt-on-error -output-directory $(CURDIR)/$(COMPANION_OUT) companion.tex >/dev/null \
		|| { tail -40 $(CURDIR)/$(COMPANION_OUT)/companion.log; exit 1; }; \
	done
	@echo "[INFO] $(COMPANION_OUT)/companion.pdf"

INTRODUCTION_DIR := docs/introduction
INTRODUCTION_OUT := build/introduction

.PHONY: introduction
introduction: ## build the introduction to moFinOpt and portfolio optimisation PDF into build/introduction
	@command -v pdflatex >/dev/null || { echo "[ERROR] pdflatex not found: install a TeX distribution"; exit 1; }
	@mkdir -p $(INTRODUCTION_OUT)
	@cd $(INTRODUCTION_DIR) && for pass in 1 2; do \
		pdflatex -interaction=nonstopmode -halt-on-error -output-directory $(CURDIR)/$(INTRODUCTION_OUT) introduction.tex >/dev/null \
		|| { tail -40 $(CURDIR)/$(INTRODUCTION_OUT)/introduction.log; exit 1; }; \
	done
	@echo "[INFO] $(INTRODUCTION_OUT)/introduction.pdf"

.PHONY: books
books: ## build both LaTeX books with tectonic beside their sources, where the docs site picks them up
	@command -v tectonic >/dev/null || { echo "[ERROR] tectonic not found: see https://tectonic-typesetting.github.io/en-US/install.html"; exit 1; }
	@for book in introduction companion; do \
		(cd docs/$$book && tectonic $$book.tex >/dev/null) || exit 1; \
		echo "[INFO] docs/$$book/$$book.pdf"; \
	done

NOTEBOOKS_OUT := build/notebooks

.PHONY: notebooks
notebooks: ## run every notebook in the environment its own header declares, as CI does, four at a time
	@mkdir -p $(NOTEBOOKS_OUT)
	@ls docs/notebooks/*.py | xargs -P 4 -I {} sh -c ' \
		name=$$(basename "$$1" .py); log=$(NOTEBOOKS_OUT)/$$name.log; \
		if uv run --script "$$1" >"$$log" 2>&1; then echo "[INFO] ok      $$name"; \
		else echo "[ERROR] failed  $$name, see $$log"; tail -20 "$$log"; exit 1; fi' sh {} \
		|| { echo "[ERROR] at least one notebook failed"; exit 1; }
