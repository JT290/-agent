"""
将 Milvus 向量库包装成 LangChain 可调用的检索工具。

这个模块做了两件事：
1. 先基于 `MilvusVectorSave` 创建一个 retriever，用于从 Milvus 中召回文档；
2. 再把 retriever 包装成 tool，供 Agent / LangGraph 在需要时自动调用。

底层上，这里连接的是一个混合检索向量库：
- `dense` 字段走 embedding 语义检索；
- `sparse` 字段走 BM25 稀疏检索；
- 检索结果再通过 RRF 做融合排序。
"""

from langchain_core.tools import create_retriever_tool

from documents.milvus_db import MilvusVectorSave

# 创建 Milvus 封装对象，并建立和现有 collection 的连接。
# 注意：这里只是连库，不会重新建表；建表动作在写库脚本中完成。
mv = MilvusVectorSave()
mv.create_connection()

# 把 LangChain 的 Milvus vector store 转成统一的 retriever 接口。
# 后续无论是 Agent、ToolNode，还是普通链式调用，都可以复用这个 retriever。
retriever = mv.vector_store_saved.as_retriever(
    # 使用相似度检索。
    # 在当前项目里，Milvus 底层会同时利用 dense/sparse 两路召回，而不是只查单一路径。
    search_type="similarity",
    search_kwargs={
        # 最多返回 4 条候选文档块，控制传给下游 LLM 的上下文长度。
        "k": 4,
        # 过滤过低分的结果，避免把明显不相关的片段也传给模型。
        # 阈值越高，结果越“准”但可能漏召回；阈值越低，召回更全但噪声更大。
        "score_threshold": 0.1,
        # ranker_type="rrf" 表示使用 Reciprocal Rank Fusion 做结果融合。
        # 它会把 dense 检索结果和 sparse 检索结果按排名做综合，而不是简单只看单路分数。
        "ranker_type": "rrf",
        # RRF 的 k 是排名平滑参数，不是返回条数。
        # 值越大，不同名次之间的分差越平缓；100 是比较常见的稳妥配置。
        "ranker_params": {"k": 100},
        # 只召回 metadata 中 category == "content" 的文档块。
        # 这样可以排除标题、目录等非正文片段，让返回内容更适合问答。
        "filter": {"category": "content"},
    },
)


# 将 retriever 包装成一个标准工具，供 Agent 自动决定“何时检索知识库”。
# 工具描述非常重要，因为大模型会根据这段描述判断要不要调用它。
retriever_tool = create_retriever_tool(
    retriever,
    "rag_retriever",
    "搜索并返回关于“半导体和芯片”的信息，内容涵盖：半导体和芯片的封装、测试、光刻胶等。",
)
