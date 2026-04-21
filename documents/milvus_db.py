from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_milvus import BM25BuiltInFunction, Milvus
from pymilvus import Function, IndexType, MilvusClient
from pymilvus.client.types import DataType, FunctionType, MetricType

from documents.markdown_parser import MarkdownParser
from llm_models.embeddings_model import bge_embedding
from utils.env_utils import COLLECTION_NAME, MILVUS_URI


class MilvusVectorSave:
    """
    负责创建 Milvus Collection、建立连接，并把解析后的 Document 写入向量库。
    """

    def __init__(self) -> object:
        # 保存 LangChain 的 Milvus 向量库实例，后续写入文档时会用到。
        self.vector_store_saved: Milvus = None

    def create_collection(self):
        """
        创建 Milvus Collection 及其索引结构。

        这里会定义：
        1. 文本和元数据字段；
        2. 稠密向量字段 dense；
        3. 稀疏向量字段 sparse；
        4. 稠密检索与 BM25 检索所需的索引。
        """
        client = MilvusClient(uri=MILVUS_URI)
        schema = client.create_schema()

        # 主键字段，Milvus 自动生成 id。
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)

        # 原始文本字段，开启分词分析器，便于 BM25 稀疏检索。
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=6000,
            enable_analyzer=True,
            analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]},
        )

        # 业务元数据字段，用于过滤、展示和追溯来源。
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="filename", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="filetype", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name="category_depth", datatype=DataType.INT64)

        # 稀疏向量字段给 BM25 用，稠密向量字段给 embedding 检索用。
        schema.add_field(field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="dense", datatype=DataType.FLOAT_VECTOR, dim=512)

        # 定义 BM25 内置函数：基于 text 字段自动生成 sparse 稀疏向量。
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )
        schema.add_function(bm25_function)

        index_params = client.prepare_index_params()

        # 为稀疏向量建立倒排索引，支持 BM25 检索。
        index_params.add_index(
            field_name="sparse",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                "bm25_k1": 1.2,
                "bm25_b": 0.75,
            },
        )

        # 为稠密向量建立 HNSW 索引，支持向量近邻搜索。
        index_params.add_index(
            field_name="dense",
            index_name="dense_inverted_index",
            index_type=IndexType.HNSW,
            metric_type=MetricType.IP,
            params={"M": 16, "efConstruction": 64},
        )

        # 如果集合已存在，先释放并删除旧集合，再重新创建。
        if COLLECTION_NAME in client.list_collections():
            client.release_collection(collection_name=COLLECTION_NAME)
            client.drop_index(collection_name=COLLECTION_NAME, index_name="sparse_inverted_index")
            client.drop_index(collection_name=COLLECTION_NAME, index_name="dense_inverted_index")
            client.drop_collection(collection_name=COLLECTION_NAME)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
            index_params=index_params,
        )

    def create_connection(self):
        """
        创建 LangChain 与 Milvus 的连接对象。

        这里同时配置：
        1. 稠密向量的 embedding 模型；
        2. BM25 内置函数；
        3. 需要写入的向量字段名称。
        """
        self.vector_store_saved = Milvus(
            embedding_function=bge_embedding,
            collection_name=COLLECTION_NAME,
            builtin_function=BM25BuiltInFunction(),
            vector_field=["dense", "sparse"],
            consistency_level="Strong",
            auto_id=True,
            connection_args={"uri": MILVUS_URI},
        )

    def add_documents(self, datas: List[Document]):
        """
        将解析并切分后的 Document 列表写入 Milvus。
        """
        self.vector_store_saved.add_documents(datas)


if __name__ == "__main__":
    # 取当前项目下 md/md 目录中的第一个 Markdown 文件做本地测试。
    project_root = Path(__file__).resolve().parents[3]
    md_dir = project_root / "md" / "md"
    md_files = sorted(md_dir.glob("*.md"))

    if not md_files:
        raise FileNotFoundError(f"未在目录中找到 Markdown 文件: {md_dir}")

    file_path = str(md_files[0])

    # 先解析 Markdown，得到可写入向量库的文档块。
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)

    # 再创建 Collection、建立连接并写入数据。
    mv = MilvusVectorSave()
    mv.create_collection()
    mv.create_connection()
    mv.add_documents(docs)

    client = mv.vector_store_saved.client

    # 查看 Collection 的结构定义。
    desc_collection = client.describe_collection(collection_name=COLLECTION_NAME)
    print("表结构是: ", desc_collection)

    # 查看当前 Collection 中已有的索引。
    res = client.list_indexes(collection_name=COLLECTION_NAME)
    print("表中的所有索引: ", res)

    if res:
        for i in res:
            # 查看单个索引的详细配置。
            desc_index = client.describe_index(
                collection_name=COLLECTION_NAME,
                index_name=i,
            )
            print(desc_index)

    # 做一次简单过滤查询，检查数据是否成功写入。
    result = client.query(
        collection_name=COLLECTION_NAME,
        filter="category == 'Title'",
        output_fields=["text", "category", "filename"],
    )

    print("测试过滤查询的结果是: ", result)
