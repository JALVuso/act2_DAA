.PHONY: run-exact run-geo run-meta run generate benchmark test clean

INPUT ?= instancia.json
OUTPUT ?=

run-exact:
	@if [ -n "$(OUTPUT)" ]; then \
		python3 -m exact_bb.solver "$(INPUT)" -o "$(OUTPUT)"; \
	else \
		python3 -m exact_bb.solver "$(INPUT)"; \
	fi

run-geo:
	@if [ -n "$(OUTPUT)" ]; then \
		python3 -m geo_heuristic.solver "$(INPUT)" -o "$(OUTPUT)"; \
	else \
		python3 -m geo_heuristic.solver "$(INPUT)"; \
	fi

run-meta:
	@if [ -n "$(OUTPUT)" ]; then \
		python3 -m metaheuristic.solver "$(INPUT)" -o "$(OUTPUT)"; \
	else \
		python3 -m metaheuristic.solver "$(INPUT)"; \
	fi

run: run-exact run-geo run-meta

generate:
	python3 -m experiments.generate_instances

benchmark:
	python3 -m experiments.run_benchmarks --replicas 5

test:
	python3 -m unittest discover -s test -v

clean:
	rm -rf results/ __pycache__ */__pycache__ .pytest_cache