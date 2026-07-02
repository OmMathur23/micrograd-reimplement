from engine import Value
import random
from draw_dot import draw_dot
from draw_nn import draw_nn

class Neuron:

    def __init__(self, nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        act = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b
        out = act.tanh()
        return out
    
    def __repr__(self):
        return f"Neuron(w={self.w}, b={self.b})"
    
    def parameters(self):
        return self.w + [self.b]
    
class Layer:

    def __init__(self, nin , nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def __repr__(self):
        return f"Layer of [{', '.join(map(str, self.neurons))}]"
    
    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

    
class MLP:

    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i] , sz[i+1]) for i in range(len(nouts))]

    def __call__(self,x):
        for layer in self.layers:
            x = layer(x)

        return x
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

xs = [
    [2.0,3.0,-1.0],
    [3.0,-1.0,0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys = [1.0,-1.0,-1.0,1.0]
mlp = MLP(3, [4, 4, 1])

for k in range(67):
    ypred = [mlp(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt,yout in zip(ys, ypred))/len(ys)

    for p in mlp.parameters():
        p.grad = 0.0

    loss.backward()

    for p in mlp.parameters():
        p.data += -0.05*p.grad

    print(k,loss.data)

print(ypred)

#out = mlp(xs)              
#net = draw_nn(mlp, out)  
#net.render("graph", view=True)

# still works without values too:
#net = draw_nn(mlp)

#compgraph = draw_dot(mlp(x))
#compgraph.render("grap", view = True)
