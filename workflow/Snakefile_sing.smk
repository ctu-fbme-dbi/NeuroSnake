config.setdefault("runtime", {})
config["runtime"].setdefault("mode", "local")

include: "NeuroSnake.smk"

rule wrapper_default_local:
    input:
        rules.all.input
    default_target: True
