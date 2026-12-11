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
