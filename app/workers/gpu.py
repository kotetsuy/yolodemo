# SPDX-License-Identifier: AGPL-3.0-only
"""FP32 MIGraphX worker following yolofast's validated 448 inference path."""
import ast
import ctypes
import os
import platform
from pathlib import Path
from app.model_utils import WEIGHTS, YOLOFAST, ROOT, cases, sha256, write_json, compare_detections
from app.preprocess import SIZE


class MIGraphXGPU:
    boundary = 'cached GPU FP32 input -> MIGraphX HIP graph -> synchronized GPU detections; live loop includes input updates and sampled output copies'

    def __init__(self, report_dir):
        os.environ['ORT_MIGRAPHX_HIP_GRAPH_ENABLE'] = '1'
        os.environ.setdefault('ORT_MIGRAPHX_CACHE_DIR', str(ROOT / '.cache/migraphx-rocm102'))
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        import torch
        import onnxruntime as ort
        import ultralytics
        from importlib.metadata import version
        from ultralytics import YOLO
        import onnxruntime_ep_migraphx as ep
        from ultralytics.nn.backends.onnx import _migraphx_cache_dir
        self.torch = torch
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('ROCm GPU is unavailable')
        torch.set_num_threads(4)
        model = YOLOFAST / 'models/migraphx/yolo26n-448-fp32.onnx'
        if not model.is_file():
            raise RuntimeError(f'MIGraphX model missing: {model}; run yolofast scripts/export_migraphx.sh')
        # Register the plugin directly so it resolves MIGraphX through the worker's system library path.
        ort_library = next((Path(ort.__file__).parent / 'capi').glob('libonnxruntime.so.1*'))
        ctypes.CDLL(str(ort_library), mode=ctypes.RTLD_GLOBAL)
        provider = ep.get_ep_name()
        local_provider = ROOT / '.cache/migraphx-ep-rocm102/libmigraphx-ep.so'
        provider_path = str(local_provider) if local_provider.is_file() else ep.get_library_path()
        ort.register_execution_provider_library(provider, provider_path)
        with open('/proc/self/maps', encoding='utf-8') as maps:
            libraries = {line.split()[-1] for line in maps if '/libmigraphx' in line and '/libmigraphx-ep.so' not in line and '/' in line.split()[-1]}
        library_root = Path('/opt/rocm/extras-10/lib').resolve()
        if not libraries or any(not Path(path).resolve().is_relative_to(library_root) for path in libraries):
            raise RuntimeError(f'Expected MIGraphX libraries under {library_root}; loaded: {sorted(libraries)}')
        if not any(Path(path).name.startswith('libmigraphx.so.2019000') for path in libraries):
            raise RuntimeError(f'Expected system MIGraphX 2.19.0; loaded: {sorted(libraries)}')
        devices = [device for device in ort.get_ep_devices() if device.ep_name == provider]
        if not devices:
            raise RuntimeError(f'{provider} found no GPU devices')
        os.environ.setdefault('MIGRAPHX_DISABLE_WINOGRAD', '1')
        cache_dir = str(_migraphx_cache_dir(model))
        os.environ['ORT_MIGRAPHX_CACHE_DIR'] = cache_dir
        options = ort.SessionOptions()
        options.add_provider_for_devices(devices[:1], {'cache_dir': cache_dir})
        self.session = ort.InferenceSession(str(model), options, enable_fallback=False)
        providers = self.session.get_providers()
        if providers[0] != provider:
            raise RuntimeError(f'Expected {provider}; active providers: {providers}')
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape != [1, 3, SIZE, SIZE] or inputs[0].type != 'tensor(float)'
                or len(outputs) != 1 or outputs[0].shape != [1, 300, 6] or outputs[0].type != 'tensor(float)'):
            raise RuntimeError('Expected fixed FP32 448 input and 300x6 end2end detections')
        self.x = torch.zeros((1, 3, SIZE, SIZE), device='cuda', dtype=torch.float32)
        self.host = torch.empty(self.x.shape, dtype=torch.float32, pin_memory=True)
        self.io = self.session.io_binding()
        self.io.bind_ortvalue_input(inputs[0].name, ort.OrtValue.from_dlpack(self.x))
        self.output = torch.empty(outputs[0].shape, device='cuda', dtype=torch.float32)
        self.io.bind_ortvalue_output(outputs[0].name, ort.OrtValue.from_dlpack(self.output))
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.info = dict(backend='gpu', engine='migraphx', device=torch.cuda.get_device_name(0),
                         python=platform.python_version(), torch=torch.__version__, hip=torch.version.hip,
                         ultralytics=ultralytics.__version__, onnxruntime=ort.__version__, providers=providers,
                         migraphx='2.19.0', migraphx_libraries=sorted(libraries),
                         migraphx_ep=version('onnxruntime-ep-migraphx'), migraphx_ep_library=provider_path,
                         shape=list(self.x.shape), precision='fp32', model_sha256=sha256(model),
                         weights_sha256=sha256(WEIGHTS), hip_graph=True, prebind=True,
                         boundary=self.boundary, validation_criteria=dict(confidence=.25, min_iou=.95, max_score_diff=.03),
                         validation=[])
        try:
            with torch.inference_mode():
                reference = YOLO(str(WEIGHTS)).model.eval().cuda().float()
                reference.end2end = True
                reference.fuse(verbose=False)
                for record, x in cases():
                    self.prepare(x)
                    expected = reference(self.x)[0][0].cpu().numpy()
                    self.infer()
                    actual = self.detections()
                    comparison = compare_detections(expected, actual, min_iou=.95, max_score_diff=.03)
                    self.info['validation'].append(dict(input=record, **comparison))
                    if not comparison['passed']:
                        raise RuntimeError('FP32 PyTorch/MIGraphX detection comparison failed')
                del reference
                for _ in range(100):
                    self.infer()
            self.info['validation_passed'] = True
            write_json(report_dir / 'gpu-validation.json', self.info)
        except Exception as exc:
            write_json(report_dir / 'gpu-validation.json', dict(self.info, validation_passed=False, error=str(exc)))
            raise

    def prepare(self, x):
        self.host.copy_(self.torch.from_numpy(x))
        self.x.copy_(self.host, non_blocking=True)
        # ORT and PyTorch can use different HIP streams.
        self.torch.cuda.synchronize()

    def infer(self):
        self.session.run_with_iobinding(self.io)
        self.torch.cuda.synchronize()

    def detections(self):
        return self.output[0].float().cpu().numpy().copy()

    def close(self):
        self.torch.cuda.synchronize()


class TorchGPU:
    boundary = 'GPU FP32 input -> PyTorch HIP graph -> synchronized GPU detections; live loop includes input updates and sampled output copies'

    def __init__(self, report_dir):
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        import torch
        import ultralytics
        from ultralytics import YOLO
        self.torch = torch
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('ROCm GPU is unavailable')
        torch.set_num_threads(4)
        self.model = YOLO(str(WEIGHTS)).model.eval().cuda().float()
        self.model.end2end = True
        self.model.fuse(verbose=False)
        self.names = self.model.names
        self.x = torch.zeros((1, 3, SIZE, SIZE), device='cuda', dtype=torch.float32)
        self.host = torch.empty(self.x.shape, dtype=torch.float32, pin_memory=True)
        self.info = dict(backend='gpu', engine='pytorch', device=torch.cuda.get_device_name(0),
                         python=platform.python_version(), torch=torch.__version__, hip=torch.version.hip,
                         ultralytics=ultralytics.__version__, shape=list(self.x.shape), precision='fp32',
                         weights_sha256=sha256(WEIGHTS), hip_graph=True, boundary=self.boundary, validation=[])
        try:
            with torch.inference_mode():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(100):
                        self.model(self.x)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.model(self.x)
                if tuple(self.output[0].shape) != (1, 300, 6):
                    raise RuntimeError('Expected 300x6 end2end detections')
                for record, x in cases():
                    self.prepare(x)
                    expected = self.model(self.x)[0][0].cpu().numpy()
                    self.infer()
                    comparison = compare_detections(expected, self.detections(), min_iou=.95, max_score_diff=.03)
                    self.info['validation'].append(dict(input=record, **comparison))
                    if not comparison['passed']:
                        raise RuntimeError('PyTorch eager/graph detection comparison failed')
            self.info['validation_passed'] = True
            write_json(report_dir / 'gpu-validation.json', self.info)
        except Exception as exc:
            write_json(report_dir / 'gpu-validation.json', dict(self.info, validation_passed=False, error=str(exc)))
            raise

    def prepare(self, x):
        self.host.copy_(self.torch.from_numpy(x))
        self.x.copy_(self.host, non_blocking=True)
        self.torch.cuda.synchronize()

    def infer(self):
        self.graph.replay()
        self.torch.cuda.synchronize()

    def detections(self):
        return self.output[0][0].float().cpu().numpy().copy()

    def close(self):
        self.torch.cuda.synchronize()


def GPU(report_dir):
    engine = os.environ.get('YOLODEMO_GPU_ENGINE', 'migraphx')
    if engine == 'pytorch':
        return TorchGPU(report_dir)
    if engine == 'migraphx':
        return MIGraphXGPU(report_dir)
    raise ValueError(f'Unknown YOLODEMO_GPU_ENGINE: {engine}')
