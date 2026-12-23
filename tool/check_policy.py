#!/usr/bin/env python3
"""Check an RlBridge YAML block, ONNX contract and CPU inference without ROS."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

PACKAGE = Path(__file__).resolve().parents[1]
SCALE_TOKEN = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')


def load_document(config):
    import yaml
    return yaml.safe_load(Path(config).read_text())


def load_block(document, component):
    return document['rmcs_executor']['ros__parameters']['update_rate'], document[component]['ros__parameters']


def frame_layout(block):
    actions = len(block['actions']['order'])
    layout = []
    for name in block['observations']['order']:
        term = block['observations'][name]
        kind = term.get('type', 'scalar')
        if kind == 'scalar':
            size = 1
        elif kind == 'vector3':
            size = 3
        elif kind == 'array':
            size = term['size']
        elif kind == 'scalars':
            size = len(term['sources'])
        elif kind == 'previous_action':
            size = actions
        else:
            raise ValueError(f'observations.{name}: unsupported type {kind}')
        if type(size) is not int or size <= 0:
            raise ValueError(f'observations.{name}: source width must be positive')
        selection = term.get('select', [])
        if any(type(i) is not int or not 0 <= i < size for i in selection):
            raise ValueError(f'observations.{name}: select index outside source width {size}')
        layout.append(dict(name=name, source_size=size, size=len(selection) if selection else size))
    if not layout or not actions:
        raise ValueError('observations.order and actions.order must be nonempty')
    return layout


def check_rates(update_rate, block):
    policy = block['policy_rate']
    history = block.get('history_rate', policy)
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                for v in (update_rate, policy, history)) or policy < history
            or math.fmod(update_rate, policy) != 0 or math.fmod(policy, history) != 0):
        raise ValueError('update_rate, policy_rate and history_rate must divide evenly')
    return dict(update=float(update_rate), policy=float(policy), history=float(history))


def check_model(model, block, frame, history):
    import onnx
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError('model must have one input and one output')
    source, target = model.graph.input[0].type.tensor_type, model.graph.output[0].type.tensor_type
    if source.elem_type != onnx.TensorProto.FLOAT or target.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError('model input and output must be float32')
    shapes = {1: [history * frame], 2: [1, history * frame], 3: [1, history, frame]}
    expected = shapes.get(len(source.shape.dim))
    if expected is None or any(d.HasField('dim_value') and d.dim_value > 0 and d.dim_value != n
                               for d, n in zip(source.shape.dim, expected)):
        raise ValueError('model shape does not match configuration')
    action_size = len(block['actions']['order'])
    if not target.shape.dim:
        raise ValueError('model output must have at least one dimension')
    if all(d.HasField('dim_value') and d.dim_value > 0 for d in target.shape.dim):
        if math.prod(d.dim_value for d in target.shape.dim) != action_size:
            raise ValueError('model shape does not match configuration')
    return expected


def check_metadata(model, block):
    import numpy as np
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    errors = []
    if 'policy_hz' in metadata:
        try:
            policy_hz = float(metadata['policy_hz'])
            if (SCALE_TOKEN.fullmatch(metadata['policy_hz']) is None
                    or not math.isfinite(policy_hz) or policy_hz <= 0
                    or policy_hz != block['policy_rate']):
                raise ValueError()
        except (ValueError, TypeError):
            errors.append('model policy_hz does not match policy_rate')
    if 'rmcs_observation_scales' in metadata:
        try:
            tokens = metadata['rmcs_observation_scales'].split(',')
            if any(SCALE_TOKEN.fullmatch(token) is None for token in tokens):
                raise ValueError()
            expected_scales = [float(v) for v in tokens]
            configured = [float(block['observations'][term['name']].get('scale', 1.))
                          for term in frame_layout(block) for _ in range(term['size'])]
            if expected_scales != configured or not all(math.isfinite(v) for v in expected_scales):
                errors.append('model observation scales do not match YAML preprocessing')
        except (ValueError, TypeError):
            errors.append('invalid rmcs_observation_scales metadata')
    for key, expected in block.get('expected_metadata', {}).items():
        if not isinstance(expected, str) or metadata.get(key) != expected:
            errors.append(f'model metadata mismatch: {key}')
    size = sum(t['size'] for t in frame_layout(block)) * block['history_length']
    mean, deviation = metadata.get('rmcs_obs_mean'), metadata.get('rmcs_obs_std')
    if mean is not None or deviation is not None:
        try:
            means = [float(x) for x in mean.split(',')]
            stds = [float(x) for x in deviation.split(',')]
            if (len(means) != size or len(stds) != size or not np.isfinite(means).all()
                    or not np.isfinite(stds).all() or any(v <= 0 for v in stds)):
                raise ValueError()
        except (AttributeError, ValueError):
            errors.append('model normalization does not match configuration')
    for key in ('rmcs_obs_clip', 'rmcs_action_clip'):
        if key in metadata:
            try:
                value = float(metadata[key])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError()
            except ValueError:
                errors.append('invalid model clipping metadata: ' + key)
    if errors:
        raise ValueError('\n'.join(errors))
    return metadata


def check_inference(model, block, n=256):
    import numpy as np
    import onnxruntime as ort
    frame = sum(t['size'] for t in frame_layout(block))
    shape = check_model(model, block, frame, block['history_length'])
    metadata = check_metadata(model, block)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider'])
    clip = float(metadata.get('rmcs_obs_clip', '10'))
    mean = np.array([float(x) for x in metadata['rmcs_obs_mean'].split(',')]) if 'rmcs_obs_mean' in metadata else None
    std = np.array([float(x) for x in metadata['rmcs_obs_std'].split(',')]) if mean is not None else None
    rng = np.random.default_rng(107)
    for _ in range(n):
        observation = rng.uniform(-clip, clip, size=math.prod(shape))
        if mean is not None:
            observation = (observation - mean) / std
        if 'rmcs_obs_clip' in metadata:
            observation = np.clip(observation, -clip, clip)
        result = session.run(None, {session.get_inputs()[0].name: observation.astype(np.float32).reshape(shape)})[0]
        if result.size != len(block['actions']['order']):
            raise ValueError('model shape does not match configuration')
        if not np.isfinite(result).all():
            raise ValueError('model inference returned non-finite actions')
    return n


def generic_path(path):
    path = Path(path).resolve()
    root = next((p for p in (PACKAGE, *PACKAGE.parents) if (p / 'rmcs_ws').is_dir()), PACKAGE)
    if not path.is_relative_to(root):
        raise ValueError('Receipt paths must be inside the RMCS repository')
    return 'RMCS:' + path.relative_to(root).as_posix()


def _number_equal(actual, expected):
    return (isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and isinstance(expected, (int, float)) and not isinstance(expected, bool)
            and math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-5))


def check_deployment_receipt(path, model_path, document, block, layout):
    receipt = json.loads(path.read_text())
    if not isinstance(receipt, dict) or receipt.get('schema') != 'rmcs-policy-deployment-v2':
        raise ValueError('unsupported deployment receipt schema')
    try:
        relative_model = model_path.resolve().relative_to(PACKAGE).as_posix()
    except ValueError as error:
        raise ValueError('deployment receipt model must be inside the rmcs_rl package') from error
    errors = []
    if receipt.get('model') != relative_model:
        errors.append(f'deployment receipt model path mismatch: {receipt.get("model")} != {relative_model}')
    contract = receipt.get('deployment_contract')
    if not isinstance(contract, dict):
        raise ValueError('deployment receipt missing deployment_contract')

    def require(label, actual, expected):
        if actual is None:
            errors.append(f'{label} is missing from configuration')
        elif not _number_equal(actual, expected):
            errors.append(f'{label} mismatch: configured {actual!r}, receipt {expected!r}')

    if 'policy_hz' in contract:
        require('policy_rate', block.get('policy_rate'), contract['policy_hz'])
    if 'leg_action_scale' in contract or 'wheel_action_scale' in contract:
        for name in block['actions']['order']:
            term = block['actions'][name]
            scale = term.get('scale', 1.0)
            if 'wheel' in name:
                if 'wheel_action_scale' in contract:
                    require(f'actions.{name}.scale', scale, contract['wheel_action_scale'])
                if 'wheel_target_limit_rad_s' in contract and 'clip' in term:
                    require(f'actions.{name}.clip[0]', term['clip'][0], -contract['wheel_target_limit_rad_s'])
                    require(f'actions.{name}.clip[1]', term['clip'][1], contract['wheel_target_limit_rad_s'])
            elif 'leg_action_scale' in contract:
                require(f'actions.{name}.scale', scale, contract['leg_action_scale'])
    observation = contract.get('observation')
    if isinstance(observation, dict):
        frame_size = sum(t['size'] for t in layout)
        action_size = len(block['actions']['order'])
        history = block['history_length']
        if 'history_frames' in observation:
            require('history_length', history, observation['history_frames'])
        if 'action_size' in observation:
            require('actions.order length', action_size, observation['action_size'])
        if 'frame_size' in observation:
            require('observation frame_size', frame_size, observation['frame_size'])
        if 'size' in observation:
            require('observation size', frame_size * history, observation['size'])
        if 'scales' in observation:
            configured = [float(block['observations'][term['name']].get('scale', 1.0))
                          for term in layout for _ in range(term['size'])]
            if len(configured) != len(observation['scales']):
                errors.append('observation scales length mismatch')
            else:
                for index, (actual, expected) in enumerate(zip(configured, observation['scales'])):
                    if not _number_equal(actual, expected):
                        errors.append(f'observation scale[{index}] mismatch: configured {actual!r}, receipt {expected!r}')
        expected_normalization = block.get('expected_metadata', {}).get('rmcs_obs_normalization')
        if ('normalization' in observation and expected_normalization is not None
                and expected_normalization != observation['normalization']):
            errors.append('observation normalization mismatch')

    controller = document.get('wheel_leg_controller', {}).get('ros__parameters', {})
    leg_kp, leg_kd = contract.get('leg_kp_Nm_per_rad'), contract.get('leg_kd_Nm_per_rad_s')
    if isinstance(leg_kp, list) and len(leg_kp) == 2:
        require('hip_kp', controller.get('hip_kp'), leg_kp[0])
        require('knee_kp', controller.get('knee_kp'), leg_kp[1])
    if isinstance(leg_kd, list) and len(leg_kd) == 2:
        require('hip_kd', controller.get('hip_kd'), leg_kd[0])
        require('knee_kd', controller.get('knee_kd'), leg_kd[1])
    schedule = contract.get('jump_pd_schedule')
    if isinstance(schedule, dict):
        for key, fields in (('jump_kp', ('jump_hip_kp', 'jump_knee_kp')),
                            ('jump_kd', ('jump_hip_kd', 'jump_knee_kd'))):
            if key in schedule and isinstance(schedule[key], list) and len(schedule[key]) == 2:
                for field, expected in zip(fields, schedule[key]):
                    require(field, controller.get(field), expected)
        for key, field in (('ramp_up_s', 'jump_pd_ramp_up_s'), ('ramp_down_s', 'jump_pd_ramp_down_s')):
            if key in schedule:
                require(field, controller.get(field), schedule[key])
    if errors:
        raise ValueError('\n'.join(errors))
    return receipt


def write_receipt(path, model_path, model_sha256, config, component, block, rates, layout, metadata, samples):
    receipt = dict(schema='rmcs-policy-check-v1',
        model=dict(path=generic_path(model_path), sha256=model_sha256),
        config=dict(path=generic_path(config), component=component,
                    block_sha256=hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()),
        rates=rates, shape=dict(history_length=block['history_length'], frame_size=sum(t['size'] for t in layout),
                                action_size=len(block['actions']['order'])), metadata=metadata, inference_samples=samples)
    with Path(path).open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--component', default='rl_bridge')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--deployment-receipt', type=Path, help='existing deployment receipt to verify parameters against')
    parser.add_argument('--receipt', type=Path, help='new policy check receipt output path')
    args = parser.parse_args()
    try:
        import onnx
        document = load_document(args.config)
        update_rate, block = load_block(document, args.component)
        errors = []
        rates = layout = None
        for check in ('rates', 'layout'):
            try:
                if check == 'rates':
                    rates = check_rates(update_rate, block)
                else:
                    layout = frame_layout(block)
                    if type(block['history_length']) is not int or block['history_length'] <= 0:
                        raise ValueError('history_length must be a positive integer')
            except (KeyError, ValueError, TypeError) as error:
                errors.extend(str(error).splitlines())
        path = args.model or Path(block['rl_model_path'])
        model_path = path if path.is_absolute() else PACKAGE / path
        model = None
        if not model_path.is_file():
            errors.append('model file is missing: ' + str(model_path))
        else:
            model_bytes = model_path.read_bytes()
            model_sha256 = hashlib.sha256(model_bytes).hexdigest()
            model = onnx.load_model_from_string(model_bytes)
            onnx.external_data_helper.load_external_data_for_model(model, str(model_path.parent))
        if model is not None and layout is not None:
            for check in (lambda: check_model(model, block, sum(t['size'] for t in layout), block['history_length']),
                          lambda: check_metadata(model, block)):
                try:
                    check()
                except (KeyError, ValueError, TypeError) as error:
                    errors.extend(str(error).splitlines())
        if errors:
            raise ValueError('\n'.join(errors))
        if args.deployment_receipt is not None:
            check_deployment_receipt(args.deployment_receipt, model_path, document, block, layout)
        samples = check_inference(model, block)
        if args.receipt:
            write_receipt(args.receipt, model_path, model_sha256, args.config, args.component, block, rates, layout,
                          check_metadata(model, block), samples)
        print(f'Policy check passed: obs={block["history_length"]}x{sum(t["size"] for t in layout)} '
              f'action={len(block["actions"]["order"])} policy={rates["policy"]:g} Hz history={rates["history"]:g} Hz; {samples} samples')
        return 0
    except Exception as error:
        for reason in str(error).splitlines():
            print('FAIL: ' + reason, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
