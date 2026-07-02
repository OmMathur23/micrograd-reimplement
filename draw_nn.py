"""
draw_nn.py  –  visualise the architecture of a micrograd MLP,
               optionally showing weights on edges and neuron activations.

Usage:

    from draw_nn import draw_nn

    mlp = MLP(3, [4, 4, 1])
    out = mlp(x)                    # forward pass first
    net = draw_nn(mlp, out)         # pass both
    net.render("graph", view=True)

    # architecture only (no values):
    net = draw_nn(mlp)

The function accepts:
  • an MLP instance   → full network
  • a Layer instance  → single layer
  • a Neuron instance → single neuron
"""

from graphviz import Digraph


# ── colour palette ────────────────────────────────────────────────────────────
_BG        = "#1a1a2e"
_LAYER_BG  = "#16213e"
_EDGE_COL  = "#e94560"
_NODE_FILL = "#0f3460"
_NODE_EDGE = "#e94560"
_BIAS_FILL = "#533483"
_BIAS_EDGE = "#a855f7"
_IN_FILL   = "#065a60"
_IN_EDGE   = "#2ec4b6"
_OUT_FILL  = "#7b2d00"
_OUT_EDGE  = "#f4a261"
_FONT      = "Helvetica Neue"
_FONT_COL  = "#ffffff"

# weight-edge colour ramp: strong negative → zero → strong positive
_W_NEG     = "#e94560"   # red   – negative weight
_W_POS     = "#2ec4b6"   # teal  – positive weight
_W_ZERO    = "#444466"   # muted – near-zero weight


def _neuron_id(layer_idx, neuron_idx):
    return f"n_{layer_idx}_{neuron_idx}"

def _bias_id(layer_idx, neuron_idx):
    return f"b_{layer_idx}_{neuron_idx}"

def _input_id(i):
    return f"x_{i}"

_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
def _subscript(n):
    return str(n).translate(_SUB)

def _fmt(v):
    """Format a Value or plain float to 2 decimal places."""
    data = v.data if hasattr(v, "data") else float(v)
    return f"{data:+.2f}"

def _weight_colour(v):
    """Red for negative weights, teal for positive, muted for near-zero."""
    data = v.data if hasattr(v, "data") else float(v)
    if abs(data) < 0.1:
        return _W_ZERO
    return _W_POS if data > 0 else _W_NEG

def _weight_width(v):
    """Thicker edge = larger |weight|. Clamped to [0.4, 2.5]."""
    data = v.data if hasattr(v, "data") else float(v)
    return str(round(min(2.5, max(0.4, abs(data) * 2.0)), 2))


def _collect_activations(output, n_layers, layers):
    """
    Walk the computation graph backwards from `output` to collect
    the tanh activation Value for every neuron.

    Returns a dict  (layer_idx, neuron_idx) → Value   or empty dict.
    """
    acts = {}
    if output is None:
        return acts

    # BFS over the _prev graph
    visited = set()
    queue   = [output] if not isinstance(output, list) else list(output)

    # Flatten list outputs (shouldn't happen for MLP(…,[…,1]) but be safe)
    flat = []
    def _flatten(o):
        if isinstance(o, list):
            for item in o: _flatten(item)
        else:
            flat.append(o)
    _flatten(output)
    queue = list(flat)

    all_nodes = []
    while queue:
        node = queue.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        all_nodes.append(node)
        if hasattr(node, "_prev"):
            queue.extend(node._prev)

    # Each neuron's tanh output is the Value whose ._op == 'tanh'
    # and whose single _prev is the pre-activation sum.
    # We match them to neurons by their position in the weight graph.
    # Strategy: for each layer+neuron, the tanh node's _prev[0] is
    # the pre-activation which is the sum of w*x + b terms.
    # We identify tanh nodes in topological order (output first).
    tanh_nodes = [n for n in all_nodes if getattr(n, "_op", "") == "tanh"]

    # tanh_nodes come out in reverse-topological order (we did BFS from output).
    # Reverse so they go input→output layer order.
    tanh_nodes = tanh_nodes[::-1]

    # Assign in order: layer 0 neuron 0,1,…  then layer 1 neuron 0,1,… etc.
    idx = 0
    for li, layer in enumerate(layers):
        for ni in range(len(layer.neurons)):
            if idx < len(tanh_nodes):
                acts[(li, ni)] = tanh_nodes[idx]
                idx += 1

    return acts


def draw_nn(obj, output=None, rankdir="LR"):
    """
    Return a graphviz.Digraph visualising the neural-net.

    Parameters
    ----------
    obj      : MLP | Layer | Neuron
    output   : Value returned by mlp(x)  – enables weight + activation display
    rankdir  : "LR" (default) or "TB"
    """
    show_values = output is not None

    # ── normalise to list of layers ───────────────────────────────────────────
    class_name = type(obj).__name__
    if class_name == "MLP":
        layers = obj.layers
    elif class_name == "Layer":
        layers = [obj]
    elif class_name == "Neuron":
        class _FL:
            def __init__(self, n): self.neurons = [n]
        layers = [_FL(obj)]
    else:
        raise TypeError(f"draw_nn expects MLP | Layer | Neuron; got {class_name!r}")

    # ── collect activations if we have an output ──────────────────────────────
    acts = _collect_activations(output, len(layers), layers)

    # ── graph ─────────────────────────────────────────────────────────────────
    dot = Digraph(
        name="neural_net",
        graph_attr={
            "rankdir":   rankdir,
            "bgcolor":   _BG,
            "splines":   "line",
            "nodesep":   "0.6",
            "ranksep":   "1.4",
            "pad":       "0.4",
            "fontname":  _FONT,
            "fontcolor": _FONT_COL,
            "fontsize":  "13",
        },
        node_attr={
            "shape":     "circle",
            "style":     "filled",
            "width":     "0.65",
            "height":    "0.65",
            "fixedsize": "true",
            "fontname":  _FONT,
            "fontsize":  "10",
        },
        edge_attr={
            "color":     _EDGE_COL,
            "penwidth":  "0.8",
            "arrowsize": "0.5",
            "fontname":  _FONT,
            "fontsize":  "8",
            "fontcolor": _FONT_COL,
        },
    )

    # ── helper ────────────────────────────────────────────────────────────────
    def _add_node(nid, label, fill, border, font_col=_FONT_COL, pw="1.5",
                  shape="circle", w="0.65", h="0.65"):
        dot.node(
            nid, label=label,
            fillcolor=fill, color=border, fontcolor=font_col,
            penwidth=pw, shape=shape, width=w, height=h, fixedsize="true",
        )

    # ── inputs ────────────────────────────────────────────────────────────────
    n_inputs = len(layers[0].neurons[0].w)
    with dot.subgraph(name="cluster_input") as inp:
        inp.attr(label="input", style="filled,rounded",
                 fillcolor=_LAYER_BG, color=_IN_EDGE,
                 fontcolor=_IN_EDGE, fontsize="11", fontname=_FONT, penwidth="1.0")
        for i in range(n_inputs):
            _add_node(_input_id(i), label=f"x{_subscript(i)}",
                      fill=_IN_FILL, border=_IN_EDGE)
        inp.attr(rank="same")

    # ── layers ────────────────────────────────────────────────────────────────
    n_layers = len(layers)
    for li, layer in enumerate(layers):
        is_out   = li == n_layers - 1
        lbl      = "output" if is_out else f"layer {li + 1}"
        bcol     = _OUT_EDGE if is_out else _EDGE_COL
        with dot.subgraph(name=f"cluster_layer_{li}") as cl:
            cl.attr(label=lbl, style="filled,rounded",
                    fillcolor=_LAYER_BG, color=bcol,
                    fontcolor=bcol, fontsize="11", fontname=_FONT, penwidth="1.0")

            for ni, neuron in enumerate(layer.neurons):
                nid  = _neuron_id(li, ni)
                fill = _OUT_FILL if is_out else _NODE_FILL
                bord = _OUT_EDGE if is_out else _NODE_EDGE

                # neuron label: σ + activation value if available
                act_val = acts.get((li, ni))
                if show_values and act_val is not None:
                    nlabel = f"σ\n{_fmt(act_val)}"
                else:
                    nlabel = "σ"

                _add_node(nid, label=nlabel, fill=fill, border=bord)

                # bias node
                bid = _bias_id(li, ni)
                bias_lbl = _fmt(neuron.b) if show_values else "b"
                bsz = "0.55" if show_values else "0.38"
                _add_node(bid, label=bias_lbl,
                          fill=_BIAS_FILL, border=_BIAS_EDGE,
                          pw="1.0", w=bsz, h=bsz)
                dot.edge(bid, nid, color=_BIAS_EDGE,
                         style="dashed", penwidth="0.6", arrowsize="0.3")

            cl.attr(rank="same")

    # ── edges: input → layer 0 ────────────────────────────────────────────────
    for ni, neuron in enumerate(layers[0].neurons):
        dst = _neuron_id(0, ni)
        for xi in range(n_inputs):
            w   = neuron.w[xi]
            col = _weight_colour(w) if show_values else _EDGE_COL
            pw  = _weight_width(w)  if show_values else "0.8"
            lbl = _fmt(w)           if show_values else ""
            dot.edge(_input_id(xi), dst,
                     color=col, penwidth=pw, label=lbl)

    # ── edges: layer i → layer i+1 ────────────────────────────────────────────
    for i in range(n_layers - 1):
        for src_ni, src_neuron in enumerate(layers[i].neurons):
            src = _neuron_id(i, src_ni)
            for dst_ni, dst_neuron in enumerate(layers[i + 1].neurons):
                dst = _neuron_id(i + 1, dst_ni)
                w   = dst_neuron.w[src_ni]
                col = _weight_colour(w) if show_values else _EDGE_COL
                pw  = _weight_width(w)  if show_values else "0.8"
                lbl = _fmt(w)           if show_values else ""
                dot.edge(src, dst,
                         color=col, penwidth=pw, label=lbl)

    return dot