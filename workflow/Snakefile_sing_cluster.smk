config.setdefault("runtime", {})
config["runtime"].setdefault("mode", "cluster")

include: "NeuroSnake.smk"

rule wrapper_default_cluster:
    input:
        rules.all.input
    default_target: True
