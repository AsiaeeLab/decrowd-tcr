DATA_DIR ?= ./data
RESULTS_DIR ?= ./results
THREADS_ENV := OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

.PHONY: all data preprocess analyze figures test eda clean

all: preprocess analyze figures test

data:
	$(THREADS_ENV) python3 scripts/00_download_data.py --data-dir "$(DATA_DIR)"

preprocess:
	$(THREADS_ENV) python3 scripts/01_preprocess.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)"

analyze:
	$(THREADS_ENV) python3 scripts/02_analyze.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)"

figures:
	$(THREADS_ENV) python3 scripts/03_make_figures_tables.py --data-dir "$(DATA_DIR)" --results-dir "$(RESULTS_DIR)"

test:
	$(THREADS_ENV) RESULTS_DIR="$(RESULTS_DIR)" pytest -v tests/

eda:
	DATA_CACHE="$(DATA_DIR)" RESULTS_CACHE="$(RESULTS_DIR)" Rscript -e "rmarkdown::render('notebooks/eda_walkthrough.Rmd', output_file='eda_walkthrough.html', envir=new.env())"

clean:
	rm -rf __pycache__ src/bystander_ceiling/__pycache__ tests/__pycache__ .pytest_cache
