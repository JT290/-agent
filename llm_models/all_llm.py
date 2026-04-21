# from langchain_community.tools import TavilySearchResults  # 暂时不用，需要 TAVILY_API_KEY
from langchain_openai import ChatOpenAI

from utils.env_utils import OPENAI_API_KEY, DEEPSEEK_API_KEY, DASHSCOPE_API_KEY

# 使用阿里百炼的千问模型
llm = ChatOpenAI(
    temperature=0,
    model='qwen3.5-122b-a10b',  # 可选: qwen-plus, qwen-max, qwen-turbo, qwen3.5-122b-a10b
    
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# OpenAI 配置（备用）
# llm = ChatOpenAI(
#     temperature=0,
#     model='gpt-4o-mini',
#     api_key=OPENAI_API_KEY,
#     base_url="https://xiaoai.plus/v1")

# DeepSeek 配置（备用）
# llm = ChatOpenAI(
#     temperature=0.5,
#     model='deepseek-chat',
#     api_key=DEEPSEEK_API_KEY,
#     base_url="https://api.deepseek.com")

# web_search_tool = TavilySearchResults(max_results=2)  # 暂时不用，需要 TAVILY_API_KEY