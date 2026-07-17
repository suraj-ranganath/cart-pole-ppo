from flask import Flask, jsonify
import numpy as np
import logging as flask_logging
from copy import deepcopy
import re
import threading


RUNTIME_CONTRACT = 'cart-pole.runtime.v1'
RUNTIME_MODES = {'training', 'example'}
RUNTIME_LIFECYCLES = {
    'initializing', 'ready', 'running', 'degraded', 'failed', 'stopped'
}
MODEL_FORMATS = {'pth', 'pt', 'onnx'}
HEALTH_STATES = {'pending', 'healthy', 'degraded', 'failed', 'stopped'}
SAFE_TOKEN = re.compile(r'^[a-z0-9][a-z0-9._-]*$')


def _default_runtime():
    """Return a safe initial contract for callers that have no runtime state yet."""
    return {
        'contract': RUNTIME_CONTRACT,
        'sequence': 0,
        'mode': 'training',
        'lifecycle': 'initializing',
        'model': {
            'identifier': None,
            'format': None,
            'backend': None,
            'provider': None,
            'backendFallback': False,
        },
        'health': {'load': 'pending', 'inference': 'pending'},
    }


def _safe_optional_token(value):
    return value is None or (
        isinstance(value, str) and SAFE_TOKEN.fullmatch(value) is not None
    )


def _valid_runtime(runtime):
    """Validate the complete browser contract without exposing invalid values."""
    if not isinstance(runtime, dict) or set(runtime) != {
        'contract', 'sequence', 'mode', 'lifecycle', 'model', 'health'
    }:
        return False
    if runtime['contract'] != RUNTIME_CONTRACT:
        return False
    if not isinstance(runtime['sequence'], int) or isinstance(runtime['sequence'], bool) or runtime['sequence'] < 0:
        return False
    if runtime['mode'] not in RUNTIME_MODES or runtime['lifecycle'] not in RUNTIME_LIFECYCLES:
        return False

    model = runtime['model']
    if not isinstance(model, dict) or set(model) != {
        'identifier', 'format', 'backend', 'provider', 'backendFallback'
    }:
        return False
    identifier = model['identifier']
    if identifier is not None and (
        not isinstance(identifier, str)
        or not identifier
        or identifier in {'.', '..'}
        or '/' in identifier
        or '\\' in identifier
        or any(ord(character) < 32 for character in identifier)
    ):
        return False
    if model['format'] is not None and model['format'] not in MODEL_FORMATS:
        return False
    if not _safe_optional_token(model['backend']) or not _safe_optional_token(model['provider']):
        return False
    if not isinstance(model['backendFallback'], bool):
        return False

    health = runtime['health']
    if not isinstance(health, dict) or set(health) != {'load', 'inference'}:
        return False
    return health['load'] in HEALTH_STATES and health['inference'] in HEALTH_STATES


def create_app(current_state, reward_history, episode_rewards):
    """Create and configure Flask application."""
    app = Flask(__name__)
    served_runtime_sequence = {'value': -1}
    runtime_sequence_lock = threading.Lock()
    
    # Configure Flask to suppress access logs for cleaner training logs
    flask_log = flask_logging.getLogger('werkzeug')
    flask_log.setLevel(flask_logging.ERROR)  # Only show errors, not access logs
    
    @app.route('/')
    def index():
        with open('src/visualization/index.html', 'r') as f:
            return f.read()

    @app.route('/styles.css')
    def styles():
        with open('src/visualization/styles.css', 'r') as f:
            return f.read(), 200, {'Content-Type': 'text/css'}

    @app.route('/visualization.js')
    def visualization():
        with open('src/visualization/visualization.js', 'r') as f:
            return f.read(), 200, {'Content-Type': 'application/javascript'}

    @app.route('/state')
    def get_state():
        runtime = current_state.get('runtime', _default_runtime())
        if not _valid_runtime(runtime):
            return jsonify({'error': 'invalid runtime state'}), 500
        runtime_snapshot = deepcopy(runtime)
        with runtime_sequence_lock:
            runtime_snapshot['sequence'] = max(
                runtime_snapshot['sequence'], served_runtime_sequence['value'] + 1
            )
            served_runtime_sequence['value'] = runtime_snapshot['sequence']
        return jsonify({**current_state, 'runtime': runtime_snapshot})

    @app.route('/history')
    def get_history():
        return jsonify({
            'rewards': list(reward_history),
            'avg_reward': float(np.mean(list(episode_rewards)) if episode_rewards else 0)
        })
    
    return app
