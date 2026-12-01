# Deep Dive 03 — Neural Mathematics for LLMs

## Learning goals

Follow the same concepts and calculation order as the uploaded **The Mathematics You Actually Need to Build an LLM** lesson:

1. Embedding lookup maps integer token IDs `[B, T]` to continuous features `[B, T, D]`.
2. Matrix multiplication performs a linear projection, with its input and output dimensions made explicit.
3. Nonlinear activations such as ReLU cannot be collapsed into a single linear transform.
4. PyTorch autograd differentiates a scalar loss; a separate optimizer step updates the parameter.
5. Verify analytic gradients with two-sided finite differences and catch axis mistakes.

## 1. Shapes and embedding lookup

A toy embedding table has `vocab_size=5` rows and `embed_dim=4` columns. Input token IDs `[[1,3,2]]` have shape `[1,3]`; `nn.Embedding(5,4)` returns `[1,3,4]`. Here `B=1`, `T=3`, `D=4`.

Embedding values are randomly initialized; the numbers are not learned semantic representations. Token IDs are lookup indices, not embedding vectors.

## 2. Exact matrix multiplication

Using row-vector notation:

```text
x: [1×2]     [2, 1]
W: [2×3]     [[1, 0, 2],
              [0, 3, 1]]
x @ W: [1×3] [2, 3, 5]
```

Calculate one output per column: `2*1+1*0=2`, `2*0+1*3=3`, `2*2+1*1=5`. In PyTorch, `nn.Linear(2, 3, bias=False)` stores its internal weight as `[3,2]`, and uses the transposed weight in its forward pass.

## 3. Nonlinearity

Two linear mappings with no activation between them can be combined: `(x W1) W2 = x (W1 W2)`. With ReLU between operations, `f(x)=3*max(0,2x)` becomes piecewise:

- `x <= 0`: output `0`.
- `x > 0`: output `6x`.

For input `[-2,0,1.5]`, output is `[0,0,9]`; simple linear scaling `6x` would give `[-12,0,9]`.

## 4. Backpropagation and an optimizer step

```text
y = 2w
L = (y - 4)^2
w_initial = 1.0
L_initial = (2*1-4)^2 = 4.0
dL/dw = 2*(y-4)*2 = -8.0
learning_rate = 0.1
w_new = 1.0 - 0.1*(-8.0) = 1.8
L_new = (2*1.8 - 4)^2 = 0.16
```

`loss.backward()` calculates the gradient; gradient descent uses it to change the parameter. A centered finite-difference check approximates the derivative: `(f(w+ε)-f(w-ε))/(2ε)`. The example uses `float64` with `ε = 1e-6`.

## 5. Troubleshooting exercise

Given a tensor with shape `[1,3,4]` representing `[batch,sequence,features]`, a `Linear(4,2)` layer expects four features. Accidentally transposing the last two dimensions produces `[1,4,3]`; its last dimension is now three and the linear layer raises a shape error. **Do not replace a transpose with a reshape:** reshaping can reorder logical interpretation without moving the relevant elements to the intended axes.

## Try it yourself

1. Implement the four TODO functions in `exercises/neural_math_for_llms_exercise.py`.
2. Explain why the embedding output has three axes.
3. Work through the three matrix output columns by hand.
4. Draw the ReLU curve and show the result at `x=-2`.
5. Verify the scalar derivative analytically and with finite differences.
6. Bonus: implement an `nn.Linear(2,3,bias=False)` layer whose output matches the explicit `W` matrix (remember its stored weight orientation).
7. Bonus: modify the learning rate and report whether loss decreases; do not assume all learning rates improve loss.

## Scope and accuracy

The uploaded code only demonstrates mathematical foundations, not a trained LLM, backprop through a full transformer, actual checkpoint embeddings, or a real multi-GPU benchmark. The original source's planned **XOR training comparison** is an optional experiment specification; it is not executed by the extracted source example. The supplied tests show deterministic tensor shape/math assertions and deliberately trigger a shape error, not XOR convergence.

## Supporting links

- Source code: https://github.com/smmv1974/llm-academy-inside-llms/tree/main/deep-dives/03-neural-math-for-llms (after upload)
- Repository: https://github.com/smmv1974/llm-academy-inside-llms
- Course playlist (verify before publishing): https://www.youtube.com/playlist?list=PLFWwy9xrhjUg
- Masterclass 01: https://youtu.be/vCJgrX0-vyg
- **Masterclass 03 video:** add the exact URL when published.

Keep the video at one concept per code section: code on the left, inputs/equations/outputs on the right. Use zoom/scroll rather than forcing all lines onto the screen.
