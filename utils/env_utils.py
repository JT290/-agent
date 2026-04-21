import os

from dotenv import load_dotenv

# override=False 让系统环境变量优先于 .env 文件
load_dotenv(override=False)

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY')
DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY')

# 默认连接本机 Docker 启动的 Milvus Standalone。
# 如果后面你想切到别的地址，可以通过环境变量 MILVUS_URI 覆盖。
MILVUS_URI = os.getenv('MILVUS_URI', 'http://127.0.0.1:19530')

COLLECTION_NAME = 't_collection01'
