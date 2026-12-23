# Third-party software and data

The MIT License covers the NeuroSnake source code only. NeuroSnake distributes no
container images, atlases or participant data. The container recipes in
`profiles/definitions/` download the software below, or for FSL copy it from a
NeuroDesk image. By building an image you accept its terms.

| Component | Used by | Terms |
|---|---|---|
| FSL | `neurosnake-core`, `fsl`, `mrtrix_with_fsl`, `freesurfer`, `freesurfer_fsl_ants` | FSL licence: free for non-commercial use only. <https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html> Copied from the NeuroDesk image `vnmd/fsl_6.0.7.22` on Docker Hub, pinned by digest. |
| FreeSurfer, SynthStrip, SynthMorph | `freesurfer`, `freesurfer_fsl_ants`, `synthstrip` | FreeSurfer Software License; some tools also need a personal licence key. <https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense> |
| MATLAB Runtime R2019b | `freesurfer`, `freesurfer_fsl_ants` | MathWorks licence. The recipes run the installer with `-agreeToLicense yes`, so building the image accepts it on your behalf. |
| MRtrix3 | `neurosnake-core`, `mrtrix_with_fsl`, `mrtrix_with_ants` | Mozilla Public License 2.0 |
| ANTs | `neurosnake-core`, `ants`, `mrtrix_with_ants`, `freesurfer_fsl_ants` | Apache License 2.0 |
| Debian, Ubuntu and Python base images | all | terms of their packages |

Do not redistribute or publish built images without checking these terms. In
particular, an image that contains FSL or the MATLAB Runtime must not be shared
where those terms do not allow it.

Apart from the FSL image, which is pinned by digest, the recipes download upstream
software without pinned checksums; see [SECURITY.md](SECURITY.md).

The FSL images are built by the NeuroDesk project (<https://www.neurodesk.org>; recipes
at <https://github.com/neurodesk/neurocontainers>). NeuroSnake copies only the FSL
folder from them; the FSL licence applies to it.

Parts of the container recipes derive from output of neurodocker (Apache License 2.0,
<https://github.com/ReproNim/neurodocker>), since modified.

The thalamus mask recipe uses label names of the Harvard-Oxford atlas, which FSL
distributes under CC BY-SA 4.0. The atlas is not included.

Human Connectome Project data are used only under the
[HCP data use terms](https://humanconnectome.org/study/hcp-young-adult/data-use-terms);
none are distributed here. The synthetic demo phantom contains no participant data.
