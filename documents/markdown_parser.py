from pathlib import Path
from typing import List

from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker

from llm_models.embeddings_model import openai_embedding
from utils.log_utils import log


class MarkdownParser:
    """
    负责 Markdown 文件的解析、标题归并和语义切块。
    """

    def __init__(self):
        # 初始化语义切分器，后面遇到超长文本时会用它继续拆分。
        self.text_splitter = SemanticChunker(
            openai_embedding, breakpoint_threshold_type="percentile"
        )

    def text_chunker(self, datas: List[Document]) -> List[Document]:
        """
        对文档列表做二次切块。

        长度较短的文档直接保留；
        长度超过阈值的文档使用 SemanticChunker 按语义断点继续拆分。
        """
        new_docs = []
        for d in datas:
            # 超过 5000 字符的内容继续做语义切分，避免单块文本过大。
            if len(d.page_content) > 5000:
                new_docs.extend(self.text_splitter.split_documents([d]))
                continue
            new_docs.append(d)
        return new_docs

    def parse_markdown_to_documents(
        self, md_file: str, encoding: str = "utf-8"
    ) -> List[Document]:
        """
        解析单个 Markdown 文件，并返回最终可用于后续入库的 Document 列表。

        执行顺序：
        1. 先按元素解析 Markdown；
        2. 再按标题层级合并正文；
        3. 最后对超长内容做语义切块。
        """
        documents = self.parse_markdown(md_file)
        log.info(f"文件解析后的docs长度: {len(documents)}")

        merged_documents = self.merge_title_content(documents)
        log.info(f"文件合并后的长度: {len(merged_documents)}")

        chunk_documents = self.text_chunker(merged_documents)
        log.info(f"语义切割后的长度: {len(chunk_documents)}")
        return chunk_documents

    def parse_markdown(self, md_file: str) -> List[Document]:
        """
        使用 UnstructuredMarkdownLoader 将 Markdown 文件解析成元素级的 Document 列表。

        `mode='elements'` 会尽量把标题、正文等拆成独立元素，
        方便后面根据标题和 parent_id 重新归并。
        """
        loader = UnstructuredMarkdownLoader(
            file_path=md_file,
            mode="elements",
            strategy="fast",
        )
        docs = []
        for doc in loader.lazy_load():
            docs.append(doc)

        return docs

    def merge_title_content(self, datas: List[Document]) -> List[Document]:
        """
        合并标题节点与其下属正文节点，构造成更完整的文档块。

        这样做的目的是让每段正文尽量带上标题上下文，
        便于后续向量检索和结果展示。
        """
        merged_data = []
        # 保存标题节点，key 是标题元素自己的 element_id。
        parent_dict = {}
        for document in datas:
            metadata = document.metadata
            if "languages" in metadata:
                metadata.pop("languages")

            parent_id = metadata.get("parent_id", None)
            category = metadata.get("category", None)
            element_id = metadata.get("element_id", None)

            # 没有父标题的普通正文，直接保留。
            if category == "NarrativeText" and parent_id is None:
                merged_data.append(document)
            if category == "Title":
                # 额外保存标题信息，便于后续展示。
                document.metadata["title"] = document.page_content
                if parent_id in parent_dict:
                    # 如果当前标题还有上级标题，就把标题路径拼接起来。
                    document.page_content = (
                        parent_dict[parent_id].page_content + " -> " + document.page_content
                    )
                parent_dict[element_id] = document
            if category != "Title" and parent_id:
                # 普通正文挂到对应标题下面，并把该块标记成 content。
                parent_dict[parent_id].page_content = (
                    parent_dict[parent_id].page_content + " " + document.page_content
                )
                parent_dict[parent_id].metadata["category"] = "content"

        # 把归并后的标题块也加入最终结果。
        if parent_dict is not None:
            merged_data.extend(parent_dict.values())

        return merged_data


if __name__ == "__main__":
    # 取当前项目下 md/md 目录中的第一个 Markdown 文件做本地测试。
    project_root = Path(__file__).resolve().parents[3]
    md_dir = project_root / "md" / "md"
    md_files = sorted(md_dir.glob("*.md"))

    if not md_files:
        raise FileNotFoundError(f"未在目录中找到 Markdown 文件: {md_dir}")

    file_path = str(md_files[0])
    print(f"测试文件: {file_path}")
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)
    for item in docs:
        print(f"元数据: {item.metadata}")
        print(f"标题: {item.metadata.get('title', None)}")
        print(f"doc的内容: {item.page_content}\n")
        print("------" * 10)
