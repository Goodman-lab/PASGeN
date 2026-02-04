.PHONY: paper figures manuscript clean
.PHONY: figures-only

paper: figures manuscript

figures:
	./scripts/run_manuscript_pipeline.sh

figures-only:
	FIGURES_ONLY=1 ./scripts/run_manuscript_pipeline.sh

manuscript:
	./scripts/build_manuscript.sh

clean:
	rm -rf manuscript/build
