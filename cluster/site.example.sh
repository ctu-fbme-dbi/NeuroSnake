# NeuroSnake site file: describes one cluster installation.
# Copy to ~/.config/neurosnake/site.sh and edit. Nothing else needs editing.

# Scheduler adapter: pbs (PBS Pro, OpenPBS, Torque) or slurm (experimental).
SITE_SCHEDULER=pbs

# Queue or partition passed to the scheduler. Leave empty to omit.
SITE_QUEUE=default

# Extra submit arguments, one array item per argument (account, group, umask).
SITE_SUBMIT_ARGS=(-W group_list=mygroup)

# Run resources. Placeholders: {cpus} {mem_gb} {scratch_gb} {gpus}.
SITE_RESOURCES='select=1:ncpus={cpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb'
# With GPUs (needed for --gpus above 0):
# SITE_RESOURCES='select=1:ncpus={cpus}:ngpus={gpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb'
# Torque: SITE_RESOURCES='nodes=1:ppn={cpus},mem={mem_gb}gb'
# Slurm:  SITE_RESOURCES='--cpus-per-task={cpus} --mem={mem_gb}G --tmp={scratch_gb}G'

# Resources for --plan jobs, same placeholders as SITE_RESOURCES.
SITE_PLAN_RESOURCES='select=1:ncpus=2:mem=8gb:scratch_local=60gb'

# Defaults for the placeholders above.
SITE_CPUS=4
SITE_MEM_GB=16
SITE_SCRATCH_GB=600
SITE_GPUS=0

# Walltimes for run and plan jobs.
SITE_WALLTIME=24:00:00
SITE_PLAN_WALLTIME=00:20:00
# job.sh stops NeuroSnake this long before the walltime so copy-back can finish
# ([D-]HH:MM:SS; 0 turns it off). Default 02:00:00.
SITE_RUN_DEADLINE_RESERVE=02:00:00

# Scratch directory, evaluated inside the job. Empty uses the scheduler default.
# Expanded in the job as a double-quoted string; single-quote it in the site file so it expands on the compute node.
SITE_SCRATCH='$SCRATCHDIR'

# Container runtime: apptainer or singularity.
SITE_CONTAINER_RUNTIME=apptainer

# Puts the NeuroSnake Python environment on PATH. Runs on login and compute nodes.
site_activate() {
    source /path/to/conda/etc/profile.d/conda.sh
    conda activate neurosnake
}

# Optional. Runs at job end. Omit the function for no cleanup.
site_cleanup() {
    :
}
