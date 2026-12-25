# 如果你在国内连不上 huggingface.co，先在终端加这一句：
# export HF_ENDPOINT=https://hf-mirror.com

#pip install datasets
#python -c "
import datasets
import os
from datasets import load_dataset
os.makedirs('data/raw', exist_ok=True)
load_dataset('openai/gsm8k', 'main', split='test').to_json('data/raw/gsm8k_test.jsonl')
load_dataset('HuggingFaceH4/MATH-500', split='test').to_json('data/raw/math500_test.jsonl')
load_dataset('AI-MO/aimo-validation-aime', split='train').to_json('data/raw/aime.jsonl')
print('全部下载完成！')
#"