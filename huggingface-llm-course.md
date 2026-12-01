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

