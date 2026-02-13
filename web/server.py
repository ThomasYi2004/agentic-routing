from flask import Flask, jsonify, abort, render_template, send_from_directory
from flask_cors import CORS
import os
import json
from collections import defaultdict, deque
import re

HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..'))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'agent_checkpoints')

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)


def list_checkpoints():
    if not os.path.isdir(CHECKPOINT_DIR):
        return []
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.json')]
    files.sort()
    return files


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/checkpoints')
def api_checkpoints():
    return jsonify(list_checkpoints())


@app.route('/api/checkpoint/<path:name>')
def api_checkpoint(name: str):
    path = os.path.join(CHECKPOINT_DIR, name)
    if not os.path.isfile(path):
        return abort(404)
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return jsonify(data)


def build_graph_from_checkpoint(data):
    history = data.get('history') or []
    nodes = {}
    for item in history:
        if not isinstance(item, dict):
            continue
        node_id = item.get('step')
        if node_id is None:
            continue

        role = item.get('role')
        if role is None:
            s = str(node_id)
            m = re.search(r"<[^.<>]+\.([A-Za-z0-9_]+)\b", s)
            if m:
                role = m.group(1)
            else:
                parts = re.split(r"[\.\s]+", s)
                role = parts[-2] if len(parts) >= 2 else parts[-1]

        # attempt to pull model/cost/time from common keys if present
        model_val = item.get('model') or item.get('client') or item.get('model_name')
        cost_val = item.get('cost')
        time_val = item.get('time') or item.get('duration')
        # some entries may contain a nested detailed_cost
        det = item.get('detailed_cost') or {}
        if cost_val is None and isinstance(det, dict):
            cost_val = det.get('cost')
        if time_val is None and isinstance(det, dict):
            time_val = det.get('time')

        ok_val = item.get('ok')

        nodes[node_id] = {
            'id': node_id,
            'messages': item.get('messages'),
            'timestep': item.get('timestep'),
            'role': role,
            'model': model_val,
            'cost': cost_val,
            'time': time_val,
            'ok': ok_val
        }

    links = []
    in_deg = defaultdict(int)
    out_adj = defaultdict(list)
    for item in history:
        if not isinstance(item, dict):
            continue
        u = item.get('step')
        if u is None:
            continue
        for v in item.get('adj', []) or []:
            if v not in nodes:
                nodes[v] = {'id': v, 'messages': None, 'timestep': None, 'role': None}
            links.append({'source': u, 'target': v})
            out_adj[u].append(v)
            in_deg[v] += 1
            in_deg.setdefault(u, in_deg.get(u, 0))

    q = deque()
    for nid in nodes:
        if in_deg.get(nid, 0) == 0:
            q.append(nid)

    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in out_adj.get(u, []):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    remaining = [n for n in nodes if n not in topo]
    topo.extend(remaining)

    depth = {n: 0 for n in nodes}
    for u in topo:
        for v in out_adj.get(u, []):
            depth[v] = max(depth[v], depth[u] + 1)

    nodes_out = []
    for order_idx, nid in enumerate(topo):
        node = nodes[nid]
        nodes_out.append({
            'id': nid,
            'label': str(nid),
            'messages': node.get('messages'),
            'timestep': node.get('timestep'),
            'order': order_idx,
            'depth': depth.get(nid, 0),
            'role': node.get('role'),
            'model': node.get('model'),
            'cost': node.get('cost'),
            'time': node.get('time'),
            'ok': node.get('ok')
        })

    return {'nodes': nodes_out, 'links': links}


@app.route('/api/graph/<path:name>')
def api_graph(name: str):
    path = os.path.join(CHECKPOINT_DIR, name)
    if not os.path.isfile(path):
        return abort(404)
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    graph = build_graph_from_checkpoint(data)
    return jsonify(graph)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    print(f"Serving app on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port)
