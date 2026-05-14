.PHONY: eval clean-results

eval:
	python -m evals.runner

clean-results:
	rm -rf evals/results/*.json
