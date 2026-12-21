# Upstream dependencies and model provenance

- RTMLib: https://github.com/Tau-J/rtmlib — Apache-2.0 project; pinned 0.0.16 (https://pypi.org/project/rtmlib/).
- RTMO and RTMPose / OpenMMLab MMPose: https://github.com/open-mmlab/mmpose — Apache-2.0 project. RTMLib obtains model packages from upstream OpenMMLab locations. Verify individual pre-trained weights, model cards and dataset usage terms before client deployment or redistribution; this source ZIP does not include any model artifacts.
- ONNX Runtime: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html — GPU compatibility guidance.
- OpenCV, NumPy, SciPy, tqdm: see each upstream package for license and redistribution terms.

- Pillow (text and RGBA compositing), psutil (local process metrics), nvidia-ml-py (local NVML device telemetry).
- Inter typeface: https://rsms.me/inter/ — bundled character-subset fonts under SIL Open Font License 1.1; see `assets/fonts/OFL.txt`.

The default backend was chosen to avoid direct dependency on Ultralytics code and the distinct AGPL/Enterprise licensing decision associated with it. No project license is assigned in the ZIP; the repository owner should select a release license only after reviewing dependencies and applicable rights.
