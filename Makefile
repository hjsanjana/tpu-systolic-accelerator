# make lint      Verilator -Wall over every DIM x MAX_OUT combination
# make test      pytest: DIM=8 full regression, DIM=4/16 smoke, MAX_OUT_RD=1 (cocotb + Verilator)
# make regress   the same plus the performance sweep; writes results/
# make mutants   seeded-bug campaign (results/mutations.json)
# make synth     Yosys generic synthesis (results/synthesis.json)
# make report    results/summary.md and figures
PY ?= python3
SRC := rtl/pe.sv rtl/mxu.sv rtl/requant.sv rtl/axi_rd_dma.sv rtl/axi_wr_dma.sv rtl/tpu_top.sv \
       sva/axi4_master_checker.sv tb/tb_top.sv

.PHONY: lint test regress mutants synth report clean
lint:
	@for d in 4 8 16; do for o in 1 2 4 8; do \
	  verilator --lint-only -Wall --top-module tb_top -GDIM=$$d -GMAX_OUT_RD=$$o -GMAX_OUT_WR=$$o $(SRC) \
	    || exit 1; echo "lint DIM=$$d MAX_OUT=$$o clean"; done; done

test: lint
	$(PY) -m pytest -q

regress: lint
	$(PY) scripts/sim.py regress

mutants:
	$(PY) scripts/mutation_test.py

synth:
	$(PY) scripts/synth.py

report:
	$(PY) scripts/report.py

clean:
	rm -rf sim_build .pytest_cache
