# Hugginface LLM 课程

> https://huggingface.co/learn/llm-course/chapter1/1

## 01 TRANSFORMER MODELS

### Transformers 能做什么？

深入底层原理之前，先看 transformer 库的使用，用它解决一些 NLP 的问题。

Transformers 库中最基本的对象是 pipeline() 函数。它将模型与所需的预处理和后续处理步骤连接起来，使我们能够通过直接输入任何文本并获得最终的结果。

pipeline 做的事情：

1. 文本被预处理为模型可以理解的格式。
2. 将预处理后的输入传递给模型。
3. 对模型的预测进行后续处理并输出最终人类可以理解的结果。

尝试一些 pipeline 的例子：

情感分析：

`sentiment-analysis`  pipeline 加载默认的预训练模型，该模型针对英语情感分析进行了微调。

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
classifier(["I've been waiting for a HuggingFace course my whole life.", "I want to have a trip this weekend."])
```

```text
[{'label': 'POSITIVE', 'score': 0.9598046541213989},
 {'label': 'POSITIVE', 'score': 0.9983152151107788}]
```

零样本分类：

`zero-shot-classification` 对没有标签的文本进行分类，允许直接指定用于分类的标签，不依赖预训练模型的标签。

```python
from transformers import pipeline

classifier = pipeline("zero-shot-classification")
classifier(
    "This is a course about the Transformers library",
    candidate_labels=["education", "politics", "business", "technology", "resnet", "gpt-3"],
)
```

```text
{'sequence': 'This is a course about the Transformers library',
 'labels': ['technology', 'education', 'gpt-3', 'resnet', 'business', 'politics'],
 'scores': [0.32745683193206787, 0.2500183582305908, 0.20926256477832794, 0.167259082198143, 0.03314758837223053, 0.012855582870543003]}
```

完形填空：

```python
from transformers import pipeline

unmasker = pipeline("fill-mask")
unmasker("I fall in love with <mask>.", top_k=3)
```

```text
[{'score': 0.027316562831401825,
  'token': 69,
  'token_str': ' her',
  'sequence': 'I fall in love with her.'},
 {'score': 0.025174414739012718,
  'token': 123,
  'token_str': ' him',
  'sequence': 'I fall in love with him.'},
 {'score': 0.01500543113797903,
  'token': 2185,
  'token_str': ' myself',
  'sequence': 'I fall in love with myself.'}]
```

### Transformers 是如何工作的？

Transformers 模型的训练输入是文本预料，训练包含预训练和微调两个阶段，模型能力随着模型规模和预料增加而提升。

Transformers 模型的一个关键特性是注意力层，这一层将告诉模型在处理每个单词的表示时，对不同单词的重视程度。

![Transformers](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers.svg)

### 编码器模型

编码器模型仅使用 Transformer 模型 编码器部分。在每次计算过程中，注意力层能访问整个句子的所有单词，这些模型通常具有双向（前向/后向）注意力，被称为自编码模型。

这些模型的预训练通常使用某种方式破坏给定的句子（例如：随机遮盖其中的单词），并让模型寻找或重建给定的句子。

“编码器”模型适用于需要理解完整句子的任务，例如：句子分类、命名实体识别（以及更普遍的单词分类）和阅读理解后回答问题。

该系列模型的典型代表有：

- [ALBERT](https://huggingface.co/transformers/model_doc/albert)
- [BERT](https://huggingface.co/transformers/model_doc/bert)
- [DistilBERT](https://huggingface.co/transformers/model_doc/distilbert)
- [ELECTRA](https://huggingface.co/transformers/model_doc/electra)
- [RoBERTa](https://huggingface.co/transformers/model_doc/roberta)

### 解码器模型

“解码器”模型仅使用 Transformer 模型的解码器部分。在每个阶段，对于给定的单词，注意力层只能获取到句子中位于将要预测单词前面的单词。这些模型通常被称为自回归模型。

“解码器”模型的预训练通常围绕预测句子中的下一个单词进行。

这些模型最适合处理文本生成的任务。

该系列模型的典型代表有：

- [CTRL](https://huggingface.co/transformers/model_doc/ctrl)
- [GPT](https://huggingface.co/docs/transformers/model_doc/openai-gpt)
- [GPT-2](https://huggingface.co/transformers/model_doc/gpt2)
- [Transformer XL](https://huggingface.co/transformers/model_doc/transfor-xl)

### 编码器-解码器模型

编码器-解码器模型（也称为序列到序列模型）同时使用 Transformer 架构的编码器和解码器两个部分。在每个阶段，编码器的注意力层可以访问输入句子中的所有单词，而解码器的注意力层只能访问位于输入中将要预测单词前面的单词。

序列到序列模型最适合于围绕根据给定输入生成新句子的任务，如摘要、翻译或生成性问答。

该系列模型的典型代表有：

- [BART](https://huggingface.co/transformers/model_doc/bart)
- [mBART](https://huggingface.co/transformers/model_doc/mbart)
- [Marian](https://huggingface.co/transformers/model_doc/marian)
- [T5](https://huggingface.co/transformers/model_doc/t5)

### 偏见和局限性

模型训练的大量语料中，可能夹带一些意识形态或者价值观的刻板印象。

一个使用 BERT 模型的 pipeline 的例子：

```python
from transformers import pipeline

unmasker = pipeline("fill-mask", model="bert-base-uncased")
result = unmasker("This man works as a [MASK].")
print([r["token_str"] for r in result])

result = unmasker("This woman works as a [MASK].")
print([r["token_str"] for r in result])
```

```text
['lawyer', 'carpenter', 'doctor', 'waiter', 'mechanic']
['nurse', 'waitress', 'teacher', 'maid', 'prostitute']
```

当要求模型填写这两句话中缺少的单词时，模型给出的答案中，妓女最终进入了模型中与“女人”和“工作”相关的前五位。

## 02 Using TRANSFORMERS

### pipeline内部

 pipeline 集成了三个步骤：预处理、模型计算和后处理：

![](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter2/full_nlp_pipeline.svg)

使用 tokenizer 进行预处理

- 将输入拆分为单词、子单词或符号（如标点符号），称为 **token**（标记）
- 将每个标记（token）映射到一个数字，称为 **input ID**（inputs ID）
- 添加模型需要的其他输入，例如特殊标记

对输出进行后序处理

模型最后一层输出的原始的、未标准化的分数，要转换为概率，它们需要经过 SoftMax 层，并映射到相应的标签。