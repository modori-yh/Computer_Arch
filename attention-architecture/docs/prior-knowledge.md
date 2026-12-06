# Notes on the Math Behind the Attention Mechanism (the Core of the Transformer)

Reference: <https://resources.criodo.com/resources/attention-mechanism-math/>

## Step 1: Tokenization

Split the sentence into tokens.

![Step 1](images/step-image-1.png)

## Step 2: Token Embedding

Each token is converted into a numeric vector (an embedding).

![Step 2](images/step-image-2.png)

## Step 3: Why Do We Need Q, K, and V?

An embedding like the one above is created for every word. Our goal is to let each embedding gather information from the other words, so that we end up with a better embedding.

For example, to understand the word "you" better, what additional information would we need?

![Step 3](images/step-image-3.png)

Q and K find what to match with, and V provides the content.

## Step 4: Computing Q, K, and V

Each embedding is converted into Q, K, and V vectors using learned weight matrices.

![Step 4, part 1](images/step-image-4.png)

![Step 4, part 2](images/step-image-5.png)

## Step 5: Same Operation, Different Weights

The same operation (matrix multiplication) is applied each time. The only difference is the weight matrix.

Through backpropagation, Q and K learn to match well, and V learns to provide useful content.

## Step 6: Computing Attention Scores

For each word, compute how similar its Q is to the K of every other word.

Similarity is measured with the dot product. When Q and K point in the same direction, the attention is high.

![Step 6](images/step-image-6.png)

Scores are divided by √d to keep gradients stable during training.

## Step 7: Softmax Normalization

Convert the scores into a probability distribution that sums to 100%.

This answers: "How should I distribute my attention across all words?"

## Step 8: Full Attention Matrix

Doing this for every token gives the full attention matrix.

## Step 9: Computing the Output (Weighted Sum of V)

Use the attention weights to compute the output.

![Step 9](images/step-image-7.png)

This produces a new, contextualized embedding.

## Step 10: The Complete Attention Flow

![Step 10](images/step-image-8.png)

## Step 11: From Attention to LLM

Attention transforms the embedding E into a contextualized embedding E'.

```
Attention(Q, K, V) = softmax(QKᵀ / √d) × V
```
