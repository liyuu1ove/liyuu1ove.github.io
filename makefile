.PHONY: all publish preview new setup-hugo install-hugo install-mobile-export-deps export build

all: build

HUGO_MIN_VERSION := 0.146.0
HUGO_VERSION ?= 0.146.0
LOCAL_DIR := $(CURDIR)/.local
export PATH := $(LOCAL_DIR)/bin:$(LOCAL_DIR)/mobile-export-venv/bin:$(PATH)
HUGO := $(if $(wildcard .local/bin/hugo),$(LOCAL_DIR)/bin/hugo,hugo)
MOBILE_PYTHON := $(LOCAL_DIR)/mobile-export-venv/bin/python

MOBILE_SHOT_PORT := 13131
MOBILE_CARD_WIDTH := 430
MOBILE_CARD_HEIGHT := 932
# Use a 3x-class raster for sharper text on modern phone displays.
MOBILE_CARD_RENDER_DPI := 288
# 12.7 mm at 288 DPI, matching the page margin applied below.
MOBILE_CARD_TOP_SAFE_AREA := 144
# Applied to every PDF page before pagination.
MOBILE_CARD_TOP_MARGIN_MM := 12.7
publish:
	@if [ -z "$(MSG)" ]; then echo "usage: make publish MSG="Example MSG" "; exit 1; fi
	git add .
	git commit -m "$(MSG)"
	git push

preview:
	"$(HUGO)" server -D --bind 0.0.0.0

build:
	"$(HUGO)" --gc --minify

setup-hugo:
	@echo "==> Checking Hugo environment"
	@if ! command -v "$(HUGO)" >/dev/null 2>&1; then \
		echo "error: hugo is not installed."; \
		echo "run 'make install-hugo', then retry."; \
		exit 1; \
	fi
	@"$(HUGO)" version
	@if ! "$(HUGO)" version | grep -q '+extended'; then \
		echo "error: this site requires Hugo extended."; \
		exit 1; \
	fi
	@version=$$("$(HUGO)" version | sed -n 's/.*hugo v\([0-9][0-9.]*\).*/\1/p'); \
	if [ -z "$$version" ] || [ "$$(printf '%s\n%s\n' '$(HUGO_MIN_VERSION)' "$$version" | sort -V | head -n 1)" != '$(HUGO_MIN_VERSION)' ]; then \
		echo "error: Hugo >= $(HUGO_MIN_VERSION) is required"; exit 1; \
	fi
	@if [ ! -f ".gitmodules" ]; then \
		echo "warning: no .gitmodules found, skipping theme submodule setup."; \
	elif [ ! -d "themes/PaperMod/.git" ] && [ ! -f "themes/PaperMod/theme.toml" ]; then \
		echo "==> Initializing PaperMod submodule"; \
		git submodule update --init --recursive themes/PaperMod; \
	else \
		echo "==> PaperMod theme already present"; \
	fi
	@if [ ! -f "themes/PaperMod/theme.toml" ]; then \
		echo "error: themes/PaperMod is missing or incomplete."; \
		exit 1; \
	fi
	@echo "==> Hugo environment is ready"

install-hugo:
	@set -eu; \
	case "$$(uname -s)-$$(uname -m)" in \
		Linux-x86_64) platform=linux-amd64 ;; \
		Linux-aarch64|Linux-arm64) platform=linux-arm64 ;; \
		Darwin-x86_64|Darwin-arm64) platform=darwin-universal ;; \
		*) echo 'error: automatic Hugo installation supports macOS and Linux on x86_64 and arm64'; exit 1 ;; \
	esac; \
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	curl -fL --retry 3 "https://github.com/gohugoio/hugo/releases/download/v$(HUGO_VERSION)/hugo_extended_$(HUGO_VERSION)_$${platform}.tar.gz" -o "$$tmp/hugo.tar.gz"; \
	tar -xzf "$$tmp/hugo.tar.gz" -C "$$tmp" hugo; \
	mkdir -p "$(LOCAL_DIR)/bin"; \
	install -m 755 "$$tmp/hugo" "$(LOCAL_DIR)/bin/hugo"; \
	"$(LOCAL_DIR)/bin/hugo" version

install-mobile-export-deps:
	python3 -m venv "$(LOCAL_DIR)/mobile-export-venv"
	"$(MOBILE_PYTHON)" -m pip install -r scripts/mobile-export-requirements.txt
	@command -v wkhtmltopdf >/dev/null 2>&1 || { echo 'error: wkhtmltopdf is required separately; put its executable on PATH'; exit 1; }


export:
	@if ! command -v wkhtmltopdf >/dev/null 2>&1; then echo 'error: wkhtmltopdf is not installed'; echo 'run: make install-mobile-export-deps'; exit 1; fi
	@if ! "$(MOBILE_PYTHON)" -c 'import fitz, PIL' >/dev/null 2>&1; then echo 'error: run make install-mobile-export-deps first'; exit 1; fi
	@if [ -n "$(PAGE)" ]; then \
		pages="$(PAGE)"; \
		batch=0; \
	else \
		pages=$$("$(HUGO)" list all | awk -F, 'NR > 1 && $$9 == "page" && ($$10 == "technical-blog" || $$10 == "essays") { sub(/^https?:\/\/[^/]+/, "", $$8); print $$8 }'); \
		batch=1; \
	fi; \
	if [ -z "$$pages" ]; then echo 'error: no technical blog or essay pages were found'; exit 1; fi; \
	tmp_dir=$$(mktemp -d) || exit 1; \
	tmp_log="$$tmp_dir/hugo.log"; \
	tmp_pdf="$$tmp_dir/article.pdf"; \
	trap 'if [ -n "$$server_pid" ]; then kill $$server_pid >/dev/null 2>&1 || true; wait $$server_pid >/dev/null 2>&1 || true; fi; rm -rf "$$tmp_dir"' EXIT; \
	"$(HUGO)" server -D --bind 127.0.0.1 --port $(MOBILE_SHOT_PORT) >"$$tmp_log" 2>&1 & \
	server_pid=$$!; \
	for i in 1 2 3 4 5 6 7 8 9 10; do \
		if grep -q 'Web Server is available at' "$$tmp_log"; then break; fi; \
		sleep 1; \
	done; \
	if ! grep -q 'Web Server is available at' "$$tmp_log"; then \
		cat "$$tmp_log"; \
		echo 'error: hugo server did not start in time'; \
		exit 1; \
	fi; \
	exported=0; \
	skipped=0; \
	for page in $$pages; do \
		page_slug=$$(printf '%s' "$$page" | sed 's#/*$$##; s#.*/##'); \
		if [ -z "$$page_slug" ]; then echo "error: invalid page path $$page"; exit 1; fi; \
		if [ "$$batch" -eq 1 ]; then \
			out_dir="exports/$$page_slug"; \
			source_file=$$(find content/technical-blog content/essays -type f -iname "$$page_slug.md" -print -quit 2>/dev/null); \
			if [ -z "$$source_file" ]; then \
				echo "error: could not find source content for $$page"; \
				exit 1; \
			fi; \
			source_dir="$${source_file%.md}"; \
			signature=$$(printf 'theme=%s\nwidth=%s\nheight=%s\n' "$${THEME:-dark}" "$${WIDTH:-$(MOBILE_CARD_WIDTH)}" "$${HEIGHT:-$(MOBILE_CARD_HEIGHT)}"; \
				sha256sum "$$source_file"; \
				if [ -d "$$source_dir" ]; then find "$$source_dir" -type f -print | sort | while IFS= read -r resource_file; do sha256sum "$$resource_file"; done; fi) ; \
			signature=$$(printf '%s' "$$signature" | sha256sum | awk '{print $$1}'); \
			set -- "$$out_dir"/page-*.png; \
			if [ -e "$$1" ]; then \
				if [ -f "$$out_dir/.export-signature" ] && [ "$$(cat "$$out_dir/.export-signature")" = "$$signature" ]; then \
					echo "==> Skipping $$page (article unchanged)"; \
					skipped=$$((skipped + 1)); \
					continue; \
				fi; \
				echo "==> Re-exporting $$page (article changed)"; \
			fi; \
			rm -rf "$$out_dir"; \
		else \
			out_dir="$${OUT_DIR:-exports/$$page_slug}"; \
			rm -rf "$$out_dir"; \
		fi; \
		mkdir -p "$$out_dir"; \
		url="http://127.0.0.1:$(MOBILE_SHOT_PORT)$$page"; \
		case "$$url" in *\?*) url="$$url&theme=$${THEME:-dark}&export=mobile" ;; *) url="$$url?theme=$${THEME:-dark}&export=mobile" ;; esac; \
		rm -f "$$tmp_pdf"; \
		wkhtmltopdf --enable-local-file-access --background --javascript-delay 2000 --user-style-sheet "$$(pwd)/static/export-mobile.css" --page-width "$${WIDTH:-$(MOBILE_CARD_WIDTH)}px" --page-height "$${HEIGHT:-$(MOBILE_CARD_HEIGHT)}px" --margin-top $(MOBILE_CARD_TOP_MARGIN_MM)mm --margin-right 0 --margin-bottom 0 --margin-left 0 "$$url" "$$tmp_pdf" >/dev/null 2>&1; \
		if [ ! -s "$$tmp_pdf" ]; then echo "error: failed to render $$page"; exit 1; fi; \
		"$(MOBILE_PYTHON)" scripts/render-mobile-pdf.py "$$tmp_pdf" "$$out_dir" $(MOBILE_CARD_RENDER_DPI) $(MOBILE_CARD_TOP_SAFE_AREA) || exit 1; \
		set -- "$$out_dir"/page-*.png; \
		if [ ! -e "$$1" ]; then echo "error: no PNG pages were generated for $$page"; exit 1; fi; \
		if [ "$$batch" -eq 1 ]; then printf '%s\n' "$$signature" >"$$out_dir/.export-signature"; fi; \
		echo "==> Exported $$page to $$out_dir"; \
		exported=$$((exported + 1)); \
	done; \
	echo "==> Exported $$exported article(s); skipped $$skipped article(s)"

new:
	@if [ -z "$(SECTION)" ] || [ -z "$(TITLE)" ]; then echo 'usage: make new SECTION="technical-blog|essays|publications" TITLE="Your Post Title"'; exit 1; fi
	@if [ ! -d "content/$(SECTION)" ]; then echo 'error: invalid SECTION "$(SECTION)"'; echo 'allowed sections: technical-blog, essays, publications'; exit 1; fi
	@slug=$$(printf '%s' "$(TITLE)" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]/-/g; s/-\{2,\}/-/g; s/^-//; s/-$$//'); \
	if [ -z "$$slug" ]; then echo 'error: TITLE produced an empty slug'; exit 1; fi; \
	if [ -e "content/$(SECTION)/$$slug.md" ]; then echo 'error: content/$(SECTION)/'$$slug'.md already exists'; echo 'tip: choose a different TITLE or rename/remove the existing file first'; exit 1; fi; \
	"$(HUGO)" new "$(SECTION)/$$slug.md"
