# Crystal Graph Convolutional Neural Network (CGCNN)

## Introduction

The Crystal Graph Convolutional Neural Network (CGCNN) is a deep learning framework designed for predicting material properties based on their crystal structures. It was introduced in the paper ["Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties"](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301).

## Graph Representation

The main idea in CGCNN is to represent the crystal structure by a crystal graph that encodes both atomic information and bonding interactions between atoms. A crystal graph $\mathcal{G}$ is an undirected multigraph which is defined by nodes representing atoms and edges representing connections between atoms in a crystal.

Each node $i$ is represented by a feature vector $v_i$, encoding the property of the atom corresponding to node $i$. Similarly, each edge $(i,j)_k$ is represented by a feature vector $u_{(i,j)_k}$ corresponding to the $k$th bond connecting atom $i$ and atom $j$.

Different periodic images of a site can contribute multiple edges. For each central atom, the bundled models take the closest 12 neighbors within 8 Å, keeping pymatgen's order for equal distances. Missing slots use atom index 0 and a distance of 9 Å. Changing this convention changes the inputs to the learned convolution.

<div class="grid" markdown>
<div id="nacl-viewer" role="img" aria-label="NaCl crystal structure" style="width: 100%; height: 300px;"></div>

```mermaid
graph LR
    A[Na1] --- B[Cl1]
    A --- B
    A --- C[Cl2]
    A --- C
    A --- E[Cl3]
    A --- E
    B --- D[Na2]
    B --- D
    B --- F[Na3]
    B --- F
    C --- D
    C --- D
    C --- G[Na4]
    C --- G
    D --- H[Cl4]
    D --- H
    E --- F
    E --- F
    E --- G
    E --- G
    F --- H
    F --- H
    G --- H
    G --- H
```

</div>

<script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.186.1/build/three.module.min.js",
      "bravais": "https://cdn.jsdelivr.net/npm/bravais@0.3.1/dist/bravais.js"
    }
  }
</script>

<script type="module">
  import { buildScene, createViewer, expandStructure, readCif } from "bravais";

  const response = await fetch("../assets/nacl.cif");
  const scene = buildScene(expandStructure(await readCif(await response.text())));
  createViewer(document.getElementById("nacl-viewer")).setLayers([{ scene }]);
</script>

## Model Architecture

### Graph Neural Network

The convolutional neural networks built on top of the crystal graph consist of two major components: convolutional layers and pooling layers. The convolutional layers iteratively update the atom feature vector $v_i$ by "convolution" with surrounding atoms and bonds with a nonlinear graph convolution function,

$$
v_i^{(t+1)} = \text{Conv}\left(v_i^{(t)}, v_j^{(t)}, \mathbf{u}_{(i,j)_k}\right), \quad (i,j)_k \in \mathcal{G}. \tag{1}
$$

After $R$ convolutions, mean pooling averages the final features of the $N$ atoms in each crystal. The resulting vector $v_c$ is the descriptor returned by `cgcnn_pred`.

$$
v_c = \frac{1}{N} \sum_{i=1}^N v_i^{(R)} \tag{2}
$$

The regression head applies Softplus to the descriptor and passes it through one or more fully connected hidden layers with Softplus activations. A linear output layer predicts a single property $\hat{y}$. The default model has three convolutions and one hidden layer after pooling.

```mermaid
graph LR
    A[Embed] --> B[Graph convolutions] --> C[Mean pooling] --> D[Softplus]
    D --> E[Linear and Softplus] --> F[Linear output]
```

### Convolutional layer

Each bond contributes a gated message. The first batch normalization acts on the projected features of all bonds. Its output splits into the gate and core inputs $a$ and $b$.

$$
z_{(i,j)_k}^{(t)} = v_i^{(t)} \oplus v_j^{(t)} \oplus u_{(i,j)_k} \tag{3}
$$

$$
[a_{ijk}, b_{ijk}] = \operatorname{BN}_1\left(z_{(i,j)_k}^{(t)} W^{(t)} + c^{(t)}\right) \tag{4}
$$

The second batch normalization acts on the sum of messages for each atom. The residual connection adds the original atom features before the final Softplus.

$$
v_i^{(t+1)} = g\left(v_i^{(t)} + \operatorname{BN}_2\left(\sum_{j,k} \sigma(a_{ijk}) \odot g(b_{ijk})\right)\right) \tag{5}
$$

Here $\sigma$ is sigmoid, $g$ is Softplus, $\odot$ denotes element-wise multiplication and $\oplus$ denotes concatenation. The implementation partitions the weight matrix $W$ into three blocks. This lets it project each atom once per role and gather neighbor features without materializing the concatenated tensor for every bond.

## References

1. [Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301)
1. [CGCNN GitHub Repository](https://github.com/txie-93/cgcnn)
