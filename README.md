# Home Assignment 5 — Neural Networks and Deep Learning (CS5720)

**Student Name:** Palash Palit
**Course:** CS5720 Neural Network and Deep Learning — Fall 2026
**University:** University of Central Missouri, Department of Computer Science & Cybersecurity

## Overview

Home Assignment 5 is a short-answer assignment covering the final chapters of the course:

| # | Topic |
|---|---|
| 1 | GPT (Generative Pre-Trained Transformer) |
| 2 | BERT (Bidirectional Encoder Representations from Transformers) |
| 3 | Vision Transformer (ViT) |
| 4 | Transfer learning fundamentals |
| 5 | Self-supervised learning and autoencoders |
| 6 | Generative Adversarial Networks (GANs) |
| 7 | Few-shot and zero-shot learning (CLIP) |
| 8 | Bias and discrimination in AI |
| 9 | Fairness, accountability and transparency (FAT) |

This assignment has no programming part, so this repository contains the written answers: this README and the same answers as a Word document (`HomeAssignment5_Completed.docx`).

# I. Short Answer

## 1. GPT (Generative Pre-Trained Transformer)

**(a) What is the primary purpose of the GPT model, and how does it generate text?**

GPT's main purpose is to **generate text**: to continue a prompt, answer questions, summarize or write new content. It is a **decoder-only Transformer** trained as a language model, which means it learns to predict the **next token** from all the tokens before it.

It generates text **autoregressively**, one token at a time:

1. The prompt is split into tokens and turned into embeddings plus positional encodings.
2. The tokens pass through stacked Transformer decoder blocks with **masked (causal) self-attention**, so each position can only look at earlier tokens, never future ones.
3. The last layer outputs a probability (softmax) over the whole vocabulary for the next token.
4. One token is chosen (greedy decoding, or sampling with temperature, top-k or top-p), added to the input, and the process repeats until an end token or the length limit.

**(b) Explain how pretraining and fine-tuning are used in GPT.**

- **Pretraining** (unsupervised / self-supervised): GPT is trained on a very large collection of unlabeled text (books, web pages) with one simple objective, predicting the next token. The labels come from the text itself. In this stage the model learns grammar, word meanings, facts and general reasoning patterns. This is the expensive part.
- **Fine-tuning** (supervised): the pretrained model is then trained further on a smaller, labeled, task-specific dataset, such as sentiment classification, question answering or instruction following, usually with a small learning rate. In the original GPT, a linear output layer was added and the whole model was updated; later GPT models are fine-tuned on instruction–response examples (and with human feedback) so they follow instructions.

Because the model already knows the language from pretraining, fine-tuning needs much less labeled data and time than training from scratch. Large GPT models (GPT-3 and later) can even do new tasks with no fine-tuning, using only a few examples written in the prompt (in-context, few-shot learning).

## 2. BERT (Bidirectional Encoder Representations from Transformers)

**(a) What is the primary purpose of the BERT model, and how is it different from GPT?**

BERT's purpose is to **understand text**: it produces deep, context-aware representations of words and sentences that are then fine-tuned for language-understanding tasks such as classification, sentiment analysis, named entity recognition, question answering and natural language inference.

| | BERT | GPT |
|---|---|---|
| Architecture | Transformer **encoder** stack | Transformer **decoder** stack |
| Attention | **Bidirectional**: each word sees the words on its left *and* right | **Unidirectional (masked)**: each word sees only earlier words |
| Pretraining task | Masked Language Model + Next Sentence Prediction | Next-token prediction |
| Main strength | Understanding (classification, tagging, QA) | Generation (writing, continuing text) |

For example, in "I went to the **bank** to fish," BERT can use "fish" (which comes *after* "bank") to understand that "bank" means a river bank. GPT reading left to right cannot see "fish" when it processes "bank."

**(b) Describe two tasks used during BERT pretraining and explain their purposes.**

1. **Masked Language Modeling (MLM).** About 15% of the input tokens are selected; most of them are replaced with `[MASK]` (some with a random word or left unchanged), and BERT must predict the original words from the context on both sides. *Purpose:* it forces the model to learn deep **bidirectional** context, which plain left-to-right language modeling cannot do.
2. **Next Sentence Prediction (NSP).** BERT receives two sentences, A and B, separated by `[SEP]`. Half the time B really follows A in the text, and half the time it is a random sentence. Using the `[CLS]` token's output, BERT predicts "IsNext" or "NotNext." *Purpose:* it teaches the model the **relationship between sentences**, which helps tasks such as question answering and natural language inference.

## 3. Vision Transformer (ViT)

**(a) What is the Vision Transformer (ViT), and how is it used for image classification?**

The Vision Transformer applies the standard Transformer **encoder** to images instead of words, without convolutions. It treats an image like a sentence of patches:

1. The image is cut into fixed-size, non-overlapping **patches** (for example 16 × 16 pixels; a 224 × 224 image gives 14 × 14 = 196 patches).
2. Each patch is flattened (16 × 16 × 3 = 768 values) and passed through a learnable linear layer to get a **patch embedding**.
3. A learnable **[CLS] token** is added at the start, and learnable **positional embeddings** are added so the model knows where each patch came from (196 + 1 = 197 tokens).
4. The sequence goes through Transformer encoder layers (multi-head self-attention + MLP), so every patch can attend to every other patch, capturing global relationships in the image.
5. For classification, the final output of the **[CLS] token** goes to an MLP head with softmax, which predicts the class.

**(b) Explain how a pretrained ViT model can be adapted to a new image classification task.**

This is done with transfer learning:

1. **Load a ViT pretrained** on a large dataset (for example ImageNet-21k).
2. **Replace the classification head**: remove the original output layer and add a new linear layer with one output per class of the new task (for example 5 flower classes).
3. **Train:** either freeze the encoder and train only the new head (feature extraction, good for very small datasets), or **fine-tune** the whole model, or the top layers, with a small learning rate so the pretrained features adapt without being destroyed.
4. **Preprocess the images the same way** as in pretraining: same input size (for example 224 × 224) and normalization. If a higher resolution is used, the positional embeddings are interpolated to the new number of patches.

Because ViTs have weak built-in image assumptions, they need a lot of data to learn from scratch, so starting from a pretrained model is the normal way to use them on small datasets.

## 4. Transfer Learning Fundamentals

**(a) Define transfer learning and explain why it is useful when labeled training data is limited.**

**Transfer learning** means reusing the knowledge a model learned on one task or domain (the *source*, usually with lots of data) to improve learning on a different but related task (the *target*). For example, a CNN trained on ImageNet's 1.2 million photos is reused to classify medical images.

It is useful when labeled data is limited because:

- The pretrained model has already learned **general features**: edges, textures and shapes for images, grammar and word meaning for text. Only the task-specific part has to be learned from the small dataset.
- Training a large network from scratch on a few hundred examples would badly **overfit**; starting from good weights acts as a strong prior and generalizes better.
- It needs **less data, less time and less computation**, and usually reaches higher accuracy than training from scratch.

**(b) Identify two key challenges of transfer learning and briefly explain them.**

1. **Negative transfer / domain mismatch.** If the source and target are too different (for example natural photos versus X-ray images, or news text versus tweets), the transferred features may not fit and can make performance *worse* than training from scratch. Choosing a related source model, or domain adaptation, is needed.
2. **Overfitting and catastrophic forgetting during fine-tuning.** With a small target dataset, fine-tuning too many layers or using a high learning rate can overfit the small data and destroy (forget) the useful pretrained knowledge. Developers must decide which layers to freeze, use a small learning rate, and use regularization and validation.

Other challenges include the high computation and memory cost of large pretrained models, and biases in the source data being passed on to the new task.

## 5. Self-Supervised Learning and Autoencoders

**(a) What is self-supervised learning, and how does it differ from supervised learning?**

**Self-supervised learning** trains a model on **unlabeled data** by creating the training targets automatically from the data itself, with a *pretext task*. Examples: predicting a masked word (BERT), predicting the next word (GPT), colorizing a grayscale image, filling in a missing part of an image (inpainting), or reconstructing the input (autoencoder). The model learns useful representations that are later used for real tasks.

**Difference from supervised learning:** supervised learning needs **human-provided labels** for every example (for example "cat" or "dog"), which are expensive and slow to collect. Self-supervised learning needs **no manual labels**, so it can use huge amounts of raw data. It is usually used for pretraining, followed by supervised fine-tuning on a small labeled set.

**(b) Describe the roles of the encoder and decoder in an autoencoder.**

An autoencoder is trained to reproduce its input at its output, through a narrow middle layer (the bottleneck).

- **Encoder:** compresses the input (for example an image) into a small **latent representation** (code) by keeping only the most important information and discarding noise and redundancy.
- **Decoder:** takes the latent code and **reconstructs** the original input from it as closely as possible.

Both are trained together by minimizing the **reconstruction loss** (for example mean squared error between the input and its reconstruction). Because the bottleneck is small, the encoder must learn meaningful features. Uses include dimensionality reduction, denoising, anomaly detection and pretraining.

## 6. Generative Adversarial Networks (GANs)

**(a) What are the two main components of a GAN, and what does each component do?**

1. **Generator (G):** takes random noise as input and **creates fake data**, for example a synthetic image. Its goal is to produce samples realistic enough to fool the discriminator.
2. **Discriminator (D):** a classifier that takes an image and **decides whether it is real** (from the training data) **or fake** (from the generator), outputting a probability of being real.

**(b) Explain how adversarial training helps the generator produce more realistic images.**

The two networks are trained against each other in a minimax game:

- The **discriminator** is trained to correctly label real images as real and generated images as fake.
- The **generator** is trained to make the discriminator label its images as real. The gradient of the discriminator's decision flows back into the generator and tells it **how to change its images to look more real**.

This repeats in turns. Each time the discriminator gets better at spotting fakes, the generator must produce more realistic details to fool it. The competition pushes the generated images closer and closer to the real data distribution. Ideally they reach a balance where the generated images are so realistic that the discriminator can only guess (50%). Unlike a pure L2 reconstruction loss, which averages possibilities and gives blurry results, the adversarial loss rewards sharp, realistic images.

## 7. Few-Shot and Zero-Shot Learning

**(a) What is the difference between few-shot learning and zero-shot learning?**

- **Few-shot learning:** the model must recognize new categories from only **a few labeled examples** per category (for example 1–5, the "support set"). In "N-way K-shot," N is the number of classes and K the examples per class.
- **Zero-shot learning:** the model must recognize categories it has **no labeled examples** of at all. It relies on side information such as text descriptions, class names or attributes that connect the new classes to what it already knows.

In short, few-shot gets a few examples of the new classes; zero-shot gets none.

**(b) Explain how CLIP uses image and text representations to perform zero-shot image classification.**

**CLIP** has two encoders: an **image encoder** (a ResNet or ViT) and a **text encoder** (a Transformer). It was pretrained with **contrastive learning** on about 400 million image–caption pairs from the internet, so that each image's embedding is close to the embedding of its own caption and far from the other captions in the shared embedding space.

For zero-shot classification:

1. Write a text prompt for each candidate class, for example "a photo of a dog," "a photo of a cat," "a photo of a car."
2. Encode all prompts with the text encoder and the image with the image encoder.
3. Compute the **cosine similarity** between the image embedding and each text embedding, and apply softmax.
4. The class whose text is **most similar** to the image is the prediction.

No task-specific training is needed: to classify new categories you only change the text prompts.

## 8. Bias and Discrimination in AI

**(a) Describe one example of AI discrimination discussed in Chapter 12.**

**Amazon's experimental AI recruiting tool.** Amazon built a system to score job applicants' résumés automatically. It was trained on résumés submitted to the company over about ten years, most of them from men, reflecting the male-dominated tech industry. The model learned to prefer male candidates: it gave lower scores to résumés containing the word "women's" (for example "women's chess club captain") and downgraded graduates of all-women's colleges. Amazon found it could not guarantee that the tool would not discriminate in other ways, and abandoned the project.

(Other examples from the chapter: Google Photos labeling Black people as "gorillas," and Google Translate translating gender-neutral Turkish sentences as "he is a doctor" and "she is a nurse.")

**(b) Explain how biased training data can lead to unfair predictions.**

A machine learning model learns whatever patterns are in its training data, and it cannot tell which patterns are fair. Bias enters in several ways:

- **Historical bias:** past human decisions were unfair (for example, mostly men were hired), so the labels themselves teach the model to repeat that discrimination.
- **Representation (sampling) bias:** some groups are under-represented, so the model learns less about them and makes more errors for them (for example, face recognition trained mostly on light-skinned faces).
- **Proxy features:** even if a protected attribute such as gender or race is removed, other features (college name, zip code, word choice) are correlated with it, so the model can still discriminate indirectly.

The model then applies these patterns automatically and at scale to every new person, and can even **amplify** them, producing systematically unfair predictions for some groups.

## 9. Fairness, Accountability, and Transparency (FAT)

**(a) Define fairness, accountability, and transparency in responsible deep learning.**

- **Fairness:** the model's decisions should not unjustly discriminate against individuals or groups, especially based on protected attributes such as gender, race or age. This can mean similar treatment of similar individuals (individual fairness) or similar outcomes or error rates across groups (group fairness, for example demographic parity or equalized odds).
- **Accountability:** people and organizations remain responsible for what their AI systems do. There must be clear ownership, oversight, auditing, documentation and procedures to detect, report and correct harmful errors, and to give affected people a way to appeal.
- **Transparency:** the system's workings and decisions should be understandable to the people affected and to those overseeing it: documenting the data and model (for example datasheets and model cards), disclosing when AI is used, and explaining predictions (Explainable AI, for example saliency maps or feature importance).

**(b) Describe two approaches to reducing bias or improving fairness in machine learning models.**

1. **Pre-processing (fixing the data):** before training, reduce bias in the dataset by **reweighting** or **resampling** examples so under-represented groups are fairly represented, collecting more data from those groups, and removing or transforming proxy features. Example: giving higher weight to qualified women's résumés in a hiring dataset.
2. **In-processing (fixing the training):** add a **fairness constraint or penalty** to the loss function, Loss = prediction loss + λ × fairness penalty, which grows when outcomes or error rates differ between groups; or use adversarial debiasing, where a second network tries to predict the protected attribute and the main model learns to prevent it.

A third option is **post-processing**: adjusting decision thresholds per group after training (for example to equalize true positive rates). In all cases, models should be **audited** with per-group metrics before and after deployment.
